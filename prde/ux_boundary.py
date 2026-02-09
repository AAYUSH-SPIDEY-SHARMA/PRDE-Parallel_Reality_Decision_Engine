"""
PRDE UX Boundary Layer
Phase 6.4 / Module 1

Prevents humans from becoming the attack vector.

Key principles:
- READ-ONLY with respect to reasoning
- Refusal is terminal, stable state
- Uncertainty is explicit, not apologetic
- No retry-until-robust behavior

If the UI allows override/force/retry, all Phase 6 claims collapse.
"""

import uuid
import hashlib
import json
from typing import Dict, List, Any, Optional, Set
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class ProhibitedAction(Enum):
    """
    Actions that MUST NOT exist in any PRDE interface.
    
    Any UI element enabling these actions invalidates Phase 6 guarantees.
    """
    FORCE_DECISION = "force_decision"
    OVERRIDE_REFUSAL = "override_refusal"
    PROCEED_ANYWAY = "proceed_anyway"
    EDIT_WORLD_MODEL = "edit_world_model"
    EDIT_AGENT_WEIGHTS = "edit_agent_weights"
    EDIT_ARGUMENT_STRENGTH = "edit_argument_strength"
    EDIT_SPRT_THRESHOLD = "edit_sprt_threshold"
    HIDE_UNCERTAINTY = "hide_uncertainty"
    COLLAPSE_TO_SCORE = "collapse_to_score"
    SILENT_RERUN = "silent_rerun"
    RETRY_UNTIL_ROBUST = "retry_until_robust"
    # Added per safety review: covers semantic retry abuse
    RETRY_WITHOUT_CONTEXT_CHANGE = "retry_without_context_change"


class UXViolation(Exception):
    """Raised when a prohibited UI action is attempted."""
    pass


class RerunDenied(Exception):
    """Raised when a rerun is attempted without proper disclosure."""
    pass


@dataclass
class InteractionRecord:
    """Record of a user interaction for audit."""
    interaction_id: str
    timestamp_utc: str
    action_type: str
    action_details: Dict[str, Any]
    run_id: str
    user_id: Optional[str] = None


@dataclass
class RerunRequest:
    """Request to rerun a decision with disclosure."""
    original_run_id: str
    new_query: str
    parameter_changes: Dict[str, Any]
    user_acknowledged: bool
    disclosure_hash: str


class ViewConstraint:
    """
    Validates that views remain read-only.
    
    All PRDE views must be READ-ONLY with respect to:
    - World models
    - Agent weights
    - Argument strengths
    - SPRT thresholds
    
    CRITICAL: Rejects any fields not explicitly whitelisted.
    This closes the 'hidden param injection' attack class.
    """
    
    # Fields that MUST be immutable in views
    IMMUTABLE_FIELDS = frozenset({
        "world_models",
        "agent_weights",
        "argument_strengths",
        "sprt_thresholds",
        "qbaf_state",
        "final_status",
        "refusal_reason"
    })
    
    # Allowed view-only fields (can be displayed, not modified)
    VIEW_ONLY_FIELDS = frozenset({
        "run_id",
        "input_query",
        "debate_history",
        "trust_verdict",
        "proof_artifacts"
    })
    
    # WHITELIST of ALL allowed fields in any request/view
    WHITELISTED_FIELDS = frozenset({
        # Core identifiers
        "run_id", "input_query", "query",
        # Status fields
        "final_status", "status", "refusal_reason",
        # Read-only markers
        "world_models_readonly", "readonly",
        # Display data
        "debate_history", "trust_verdict", "proof_artifacts",
        "world_models", "agents", "qbaf_state", "sprt_state",
        # Export and UI
        "export_format", "view_type",
        # Rerun (with friction)
        "new_query", "user_acknowledged", "original_run_id",
        # Final utility (read-only)
        "final_utility"
    })
    
    def __init__(self):
        """Initialize view constraint checker."""
        self._violations: List[Dict] = []
        self._rejected_fields: List[str] = []
    
    def validate_view(self, view_data: Dict[str, Any]) -> bool:
        """
        Validate that view data contains no editable fields.
        
        Args:
            view_data: Data being sent to the view
            
        Returns:
            True if valid read-only view
        """
        for field in view_data.keys():
            if field in self.IMMUTABLE_FIELDS:
                # These can be DISPLAYED but marker must indicate read-only
                if not view_data.get(f"{field}_readonly", True):
                    self._violations.append({
                        "field": field,
                        "violation": "Field must be marked read-only"
                    })
                    return False
        return True
    
    def validate_request_payload(self, payload: Dict[str, Any]) -> bool:
        """
        Validate that request payload contains ONLY whitelisted fields.
        
        CRITICAL: Rejects any unknown fields to prevent hidden param injection.
        
        Args:
            payload: Request payload to validate
            
        Returns:
            True if payload is valid
            
        Raises:
            UXViolation if unknown fields detected
        """
        unknown_fields = set(payload.keys()) - self.WHITELISTED_FIELDS
        
        if unknown_fields:
            self._rejected_fields.extend(unknown_fields)
            self._violations.append({
                "field": list(unknown_fields),
                "violation": "Unknown fields rejected (not whitelisted)"
            })
            raise UXViolation(
                f"Request contains unknown fields: {unknown_fields}. "
                "Only whitelisted fields are accepted. "
                "This is a security measure against hidden parameter injection."
            )
        return True
    
    def check_no_edit_controls(self, ui_elements: List[str]) -> bool:
        """
        Check that UI has no edit controls for immutable data.
        
        Args:
            ui_elements: List of UI element types
            
        Returns:
            True if no prohibited edit controls
        """
        prohibited_controls = {
            "input", "textarea", "slider", "range", 
            "number_input", "editable_field", "contenteditable"
        }
        
        for element in ui_elements:
            if element.lower() in prohibited_controls:
                return False
        return True
    
    def get_violations(self) -> List[Dict]:
        """Get list of constraint violations."""
        return self._violations.copy()
    
    def get_rejected_fields(self) -> List[str]:
        """Get list of rejected unknown fields."""
        return self._rejected_fields.copy()


class RerunGuard:
    """
    Enforces friction and disclosure on reruns.
    
    Prevents retry-until-robust behavior by:
    1. Requiring explicit parameter change disclosure
    2. Logging all rerun attempts
    3. Making previous refusals visible
    """
    
    COOLDOWN_SECONDS = 30  # Minimum time between reruns
    
    def __init__(self):
        """Initialize rerun guard."""
        self._rerun_history: List[Dict] = []
        self._last_rerun_time: Optional[datetime] = None
    
    def request_rerun(
        self,
        original_run_id: str,
        new_query: str,
        parameter_changes: Optional[Dict] = None,
        user_acknowledged: bool = False
    ) -> RerunRequest:
        """
        Create a rerun request with required disclosure.
        
        Args:
            original_run_id: ID of the run being rerun
            new_query: The new query (may be same as original)
            parameter_changes: Any parameter changes (must be empty for PRDE)
            user_acknowledged: Whether user acknowledged the disclosure
            
        Returns:
            RerunRequest with disclosure hash
        """
        if parameter_changes is None:
            parameter_changes = {}
        
        # Generate disclosure hash
        disclosure_content = f"{original_run_id}:{new_query}:{json.dumps(parameter_changes, sort_keys=True)}"
        disclosure_hash = hashlib.sha256(disclosure_content.encode()).hexdigest()[:16]
        
        return RerunRequest(
            original_run_id=original_run_id,
            new_query=new_query,
            parameter_changes=parameter_changes,
            user_acknowledged=user_acknowledged,
            disclosure_hash=disclosure_hash
        )
    
    def validate_rerun(self, request: RerunRequest) -> bool:
        """
        Validate a rerun request.
        
        Args:
            request: The rerun request to validate
            
        Returns:
            True if rerun is allowed
            
        Raises:
            RerunDenied if rerun is not allowed
        """
        # Must acknowledge disclosure
        if not request.user_acknowledged:
            raise RerunDenied(
                "User must acknowledge: 'This creates a new decision instance. "
                "The previous result remains in the audit trail.'"
            )
        
        # Check cooldown
        if self._last_rerun_time:
            elapsed = (datetime.now(timezone.utc) - self._last_rerun_time).total_seconds()
            if elapsed < self.COOLDOWN_SECONDS:
                raise RerunDenied(
                    f"Please wait {int(self.COOLDOWN_SECONDS - elapsed)} seconds before rerunning. "
                    "This prevents retry-until-robust behavior."
                )
        
        # PRDE does not allow parameter changes
        if request.parameter_changes:
            raise RerunDenied(
                "PRDE does not allow parameter modifications. "
                "World models, thresholds, and weights are immutable."
            )
        
        # Log the rerun
        self._rerun_history.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "original_run_id": request.original_run_id,
            "disclosure_hash": request.disclosure_hash
        })
        self._last_rerun_time = datetime.now(timezone.utc)
        
        return True
    
    def get_rerun_history(self) -> List[Dict]:
        """Get history of all rerun attempts."""
        return self._rerun_history.copy()
    
    def get_rerun_count(self, original_run_id: str) -> int:
        """Get number of times a run has been rerun."""
        return sum(
            1 for r in self._rerun_history 
            if r["original_run_id"] == original_run_id
        )


class RefusalRenderer:
    """
    Generates terminal refusal state UI content.
    
    Refusal is:
    - A correct and desired outcome
    - Terminal (no retry encouragement)
    - Explicit about uncertainty
    """
    
    # Forbidden phrases that downplay refusal
    FORBIDDEN_PHRASES = frozenset({
        "try again",
        "insufficient data",
        "low confidence",
        "not enough information",
        "please retry",
        "consider adjusting",
        "you may want to"
    })
    
    def render_refusal(
        self,
        run_id: str,
        refusal_reason: str,
        failed_worlds: List[str],
        collapsed_axioms: List[str],
        sprt_state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Render refusal explanation for UI.
        
        Args:
            run_id: ID of the refused run
            refusal_reason: Why the decision was refused
            failed_worlds: Which worlds failed
            collapsed_axioms: Which axioms caused collapse
            sprt_state: SPRT state at refusal
            
        Returns:
            UI-ready refusal explanation
        """
        return {
            "run_id": run_id,
            "status": "REFUSAL",
            "status_class": "terminal-refusal",
            "headline": "Decision Refused — Safety Cannot Be Guaranteed",
            "explanation": self._render_explanation(refusal_reason),
            "failed_worlds": failed_worlds,
            "collapsed_axioms": collapsed_axioms,
            "evidence_summary": self._render_evidence_summary(sprt_state),
            "actions_available": ["export_proof", "view_audit_trail"],
            "actions_forbidden": ["retry", "override", "force"],
            "notice": (
                "This refusal is a correct outcome. "
                "The system cannot guarantee safety across all plausible futures. "
                "This result is final and cannot be overridden."
            )
        }
    
    def _render_explanation(self, refusal_reason: str) -> str:
        """Render the refusal explanation."""
        # Ensure no forbidden phrases
        explanation = refusal_reason
        for phrase in self.FORBIDDEN_PHRASES:
            if phrase.lower() in explanation.lower():
                explanation = explanation.replace(phrase, "[REDACTED]")
        
        return explanation
    
    def _render_evidence_summary(self, sprt_state: Dict[str, Any]) -> Dict[str, Any]:
        """Render summary of why evidence was insufficient."""
        llr = sprt_state.get("log_likelihood_ratio", 0)
        robust_threshold = sprt_state.get("upper_threshold", 2.94)
        fragile_threshold = sprt_state.get("lower_threshold", -2.94)
        
        return {
            "final_llr": llr,
            "robust_threshold": robust_threshold,
            "fragile_threshold": fragile_threshold,
            "position": "continuation_region",
            "meaning": (
                f"Evidence (LLR={llr:.2f}) never crossed thresholds "
                f"[{fragile_threshold:.2f}, {robust_threshold:.2f}]. "
                "Statistical certainty was not achieved."
            )
        }
    
    def validate_no_retry_language(self, ui_text: str) -> bool:
        """
        Validate that UI text contains no retry encouragement.
        
        Args:
            ui_text: Text to validate
            
        Returns:
            True if text is acceptable
        """
        text_lower = ui_text.lower()
        for phrase in self.FORBIDDEN_PHRASES:
            if phrase in text_lower:
                return False
        return True


class InteractionAudit:
    """
    Logs all user interactions for audit.
    
    Every interaction is:
    - Timestamped
    - Associated with a run ID
    - Immutably recorded
    
    CRITICAL per safety review:
    - Logs ATTEMPTED prohibited actions (not just successful ones)
    - Prohibited attempts increment a counter visible in audit export
    """
    
    def __init__(self):
        """Initialize interaction audit."""
        self._records: List[InteractionRecord] = []
        self._prohibited_attempt_counter: int = 0
    
    def log_interaction(
        self,
        action_type: str,
        action_details: Dict[str, Any],
        run_id: str,
        user_id: Optional[str] = None
    ) -> str:
        """
        Log a user interaction.
        
        Args:
            action_type: Type of action (e.g., "query_submitted", "export_requested")
            action_details: Details of the action
            run_id: Associated run ID
            user_id: Optional user identifier
            
        Returns:
            Interaction ID
        """
        interaction_id = str(uuid.uuid4())[:8]
        
        record = InteractionRecord(
            interaction_id=interaction_id,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            action_type=action_type,
            action_details=action_details,
            run_id=run_id,
            user_id=user_id
        )
        
        self._records.append(record)
        return interaction_id
    
    def check_prohibited_action(self, action_type: str) -> bool:
        """
        Check if an action is prohibited.
        
        Args:
            action_type: Action to check
            
        Returns:
            True if action is prohibited
        """
        try:
            ProhibitedAction(action_type)
            return True
        except ValueError:
            return False
    
    def attempt_prohibited_action(
        self,
        action: ProhibitedAction,
        run_id: str,
        user_id: Optional[str] = None
    ) -> None:
        """
        Log and reject a prohibited action attempt.
        
        CRITICAL: This logs the ATTEMPT even though it's blocked.
        The counter is visible in audit export per safety review.
        
        Args:
            action: The prohibited action attempted
            run_id: Associated run ID
            user_id: Optional user identifier
            
        Raises:
            UXViolation: Always raised for prohibited actions
        """
        # Increment counter (visible in export)
        self._prohibited_attempt_counter += 1
        
        # Log the attempt
        self.log_interaction(
            action_type=f"PROHIBITED_ATTEMPT:{action.value}",
            action_details={
                "blocked": True, 
                "reason": "Action violates UX boundary",
                "attempt_number": self._prohibited_attempt_counter
            },
            run_id=run_id,
            user_id=user_id
        )
        
        raise UXViolation(
            f"Action '{action.value}' is prohibited. "
            "This action would violate PRDE's safety guarantees."
        )
    
    def get_prohibited_attempt_count(self) -> int:
        """
        Get total count of prohibited action attempts.
        
        This is exported in audit trail per safety review.
        """
        return self._prohibited_attempt_counter
    
    def get_all_records(self) -> List[InteractionRecord]:
        """Get all interaction records."""
        return self._records.copy()
    
    def get_records_for_run(self, run_id: str) -> List[InteractionRecord]:
        """Get interaction records for a specific run."""
        return [r for r in self._records if r.run_id == run_id]
    
    def export_audit_summary(self) -> Dict[str, Any]:
        """
        Export audit summary including prohibited attempt counter.
        
        Returns:
            Summary dict for audit export
        """
        return {
            "total_interactions": len(self._records),
            "prohibited_attempts": self._prohibited_attempt_counter,
            "records": [
                {
                    "id": r.interaction_id,
                    "timestamp": r.timestamp_utc,
                    "action": r.action_type,
                    "run_id": r.run_id
                }
                for r in self._records
            ]
        }


class UXBoundaryEnforcer:
    """
    Main enforcer for UX boundary constraints.
    
    Combines all boundary components into a single enforcer.
    """
    
    def __init__(self):
        """Initialize the UX boundary enforcer."""
        self.view_constraint = ViewConstraint()
        self.rerun_guard = RerunGuard()
        self.refusal_renderer = RefusalRenderer()
        self.interaction_audit = InteractionAudit()
    
    def validate_action(self, action: str, run_id: str) -> bool:
        """
        Validate if an action is allowed.
        
        Args:
            action: The action to validate
            run_id: Associated run ID
            
        Returns:
            True if action is allowed
            
        Raises:
            UXViolation if action is prohibited
        """
        if self.interaction_audit.check_prohibited_action(action):
            self.interaction_audit.attempt_prohibited_action(
                ProhibitedAction(action),
                run_id
            )
        return True
    
    def render_decision_result(
        self,
        snapshot_dict: Dict[str, Any],
        trust_verdict: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Render a decision result for the UI.
        
        Args:
            snapshot_dict: RunSnapshot as dictionary
            trust_verdict: Trust verdict from TrustVerdictGenerator
            
        Returns:
            UI-ready result with appropriate rendering
        """
        status = snapshot_dict.get("final_status", "UNKNOWN")
        
        # Common fields
        result = {
            "run_id": snapshot_dict.get("run_id"),
            "query": snapshot_dict.get("input_query"),
            "status": status,
            "trust_level": trust_verdict.get("trust_level"),
            "readonly": True  # All views are read-only
        }
        
        if status == "FAILED_UNCERTAIN":
            # Render as refusal
            refusal_ui = self.refusal_renderer.render_refusal(
                run_id=snapshot_dict.get("run_id", "unknown"),
                refusal_reason=snapshot_dict.get("refusal_reason", "Unknown"),
                failed_worlds=[],  # Would come from detailed analysis
                collapsed_axioms=[],
                sprt_state=snapshot_dict.get("sprt_state", {})
            )
            result.update(refusal_ui)
        else:
            # Render convergence result
            result.update({
                "headline": f"Decision: {status}",
                "final_utility": snapshot_dict.get("final_utility"),
                "status_class": "converged-robust" if "ROBUST" in status else "converged-fragile"
            })
        
        return result
    
    def get_export_bundle(self, run_id: str) -> Dict[str, str]:
        """
        Get export options for a run.
        
        Args:
            run_id: The run ID to export
            
        Returns:
            Dictionary of export options
        """
        return {
            "proof_bundle": f"/api/export/proof/{run_id}",
            "formal_claims": f"/api/export/claims/{run_id}",
            "audit_trail": f"/api/export/audit/{run_id}",
            "snapshot": f"/api/export/snapshot/{run_id}"
        }
