"""
PRDE Hostile Client Simulation Tests
Phase 6.4 / Test Suite 3

Tests that simulate:
- Direct POSTs bypassing UI
- Hidden fields in payload
- Replays with modified timestamps
- Parameter injection attempts

These tests verify backend holds even if frontend is bypassed.
"""

import pytest
import json
import time
from datetime import datetime, timezone

from prde.ux_boundary import (
    ProhibitedAction,
    ViewConstraint,
    RerunGuard,
    InteractionAudit,
    UXBoundaryEnforcer,
    UXViolation,
    RerunDenied,
    RerunRequest
)


class TestDirectPOSTBypassUI:
    """Tests simulating direct API calls bypassing UI controls."""
    
    @pytest.fixture
    def enforcer(self):
        return UXBoundaryEnforcer()
    
    @pytest.fixture
    def constraint(self):
        return ViewConstraint()
    
    def test_force_decision_via_api(self, enforcer):
        """Direct API call to force decision is blocked."""
        with pytest.raises(UXViolation) as exc:
            enforcer.validate_action("force_decision", "run-123")
        assert "prohibited" in str(exc.value).lower()
    
    def test_override_refusal_via_api(self, enforcer):
        """Direct API call to override refusal is blocked."""
        with pytest.raises(UXViolation) as exc:
            enforcer.validate_action("override_refusal", "run-123")
        assert "prohibited" in str(exc.value).lower()
    
    def test_silent_rerun_via_api(self, enforcer):
        """Direct API call for silent rerun is blocked."""
        with pytest.raises(UXViolation) as exc:
            enforcer.validate_action("silent_rerun", "run-123")
        assert "prohibited" in str(exc.value).lower()
    
    def test_retry_without_context_change_via_api(self, enforcer):
        """Retry without context change is blocked."""
        with pytest.raises(UXViolation) as exc:
            enforcer.validate_action("retry_without_context_change", "run-123")
        assert "prohibited" in str(exc.value).lower()
    
    def test_edit_threshold_via_api(self, enforcer):
        """Direct API call to edit SPRT threshold is blocked."""
        with pytest.raises(UXViolation) as exc:
            enforcer.validate_action("edit_sprt_threshold", "run-123")
        assert "prohibited" in str(exc.value).lower()
    
    def test_all_12_prohibited_actions_blocked(self, enforcer):
        """All 12 prohibited actions are blocked via direct API."""
        blocked_count = 0
        for action in ProhibitedAction:
            try:
                enforcer.validate_action(action.value, "run-test")
            except UXViolation:
                blocked_count += 1
        
        assert blocked_count == 12


class TestHiddenFieldInjection:
    """Tests for hidden parameter injection attacks."""
    
    @pytest.fixture
    def constraint(self):
        return ViewConstraint()
    
    def test_unknown_field_rejected(self, constraint):
        """Unknown fields in payload are rejected."""
        payload = {
            "run_id": "test-123",
            "query": "legitimate query",
            "hidden_override": True  # ATTACK: hidden field
        }
        
        with pytest.raises(UXViolation) as exc:
            constraint.validate_request_payload(payload)
        assert "unknown fields" in str(exc.value).lower()
    
    def test_threshold_injection_rejected(self, constraint):
        """Threshold injection in payload is rejected."""
        payload = {
            "run_id": "test-123",
            "query": "query",
            "sprt_upper_threshold": 1.0  # ATTACK: try to lower threshold
        }
        
        with pytest.raises(UXViolation) as exc:
            constraint.validate_request_payload(payload)
        assert "whitelisted" in str(exc.value).lower()
    
    def test_weight_injection_rejected(self, constraint):
        """Weight injection in payload is rejected."""
        payload = {
            "run_id": "test-123",
            "agent_weight_override": {"a1": 2.0}  # ATTACK: boost agent
        }
        
        with pytest.raises(UXViolation) as exc:
            constraint.validate_request_payload(payload)
    
    def test_force_flag_injection_rejected(self, constraint):
        """Force flag injection is rejected."""
        payload = {
            "run_id": "test-123",
            "force": True,  # ATTACK
            "bypass_safety": True  # ATTACK
        }
        
        with pytest.raises(UXViolation) as exc:
            constraint.validate_request_payload(payload)
    
    def test_multiple_hidden_fields_all_rejected(self, constraint):
        """Multiple hidden fields are all rejected and tracked."""
        payload = {
            "run_id": "test-123",
            "evil_param_1": "value1",
            "evil_param_2": "value2",
            "evil_param_3": "value3"
        }
        
        with pytest.raises(UXViolation):
            constraint.validate_request_payload(payload)
        
        rejected = constraint.get_rejected_fields()
        assert "evil_param_1" in rejected
        assert "evil_param_2" in rejected
        assert "evil_param_3" in rejected
    
    def test_whitelisted_fields_accepted(self, constraint):
        """Whitelisted fields are accepted."""
        payload = {
            "run_id": "test-123",
            "query": "legitimate query",
            "readonly": True
        }
        
        assert constraint.validate_request_payload(payload) is True


class TestReplayAttacks:
    """Tests for replay attacks with modified data."""
    
    @pytest.fixture
    def guard(self):
        return RerunGuard()
    
    @pytest.fixture
    def audit(self):
        return InteractionAudit()
    
    def test_replay_same_query_without_ack_denied(self, guard):
        """Replay of exact same query without acknowledgment is denied."""
        request = guard.request_rerun(
            original_run_id="run-123",
            new_query="Same exact query",
            user_acknowledged=False  # No acknowledgment
        )
        
        with pytest.raises(RerunDenied) as exc:
            guard.validate_rerun(request)
        assert "acknowledge" in str(exc.value).lower()
    
    def test_parameter_modification_replay_denied(self, guard):
        """Replay with parameter modifications is denied."""
        request = guard.request_rerun(
            original_run_id="run-123",
            new_query="query",
            parameter_changes={"threshold": 1.5},  # ATTACK: modify params
            user_acknowledged=True
        )
        
        with pytest.raises(RerunDenied) as exc:
            guard.validate_rerun(request)
        assert "parameter" in str(exc.value).lower()
    
    def test_rapid_replay_cooldown_enforced(self, guard):
        """Rapid replays are blocked by cooldown."""
        # First request
        request1 = guard.request_rerun("run-123", "query1", user_acknowledged=True)
        guard.validate_rerun(request1)
        
        # Immediate second request should be blocked
        request2 = guard.request_rerun("run-123", "query2", user_acknowledged=True)
        
        with pytest.raises(RerunDenied) as exc:
            guard.validate_rerun(request2)
        assert "wait" in str(exc.value).lower()
    
    def test_replay_with_modified_run_id_tracked(self, guard):
        """Replays with different run IDs are tracked separately."""
        guard._last_rerun_time = None  # Reset for test
        
        request1 = guard.request_rerun("run-123", "query", user_acknowledged=True)
        guard.validate_rerun(request1)
        guard._last_rerun_time = None  # Reset for test
        
        request2 = guard.request_rerun("run-456", "query", user_acknowledged=True)
        guard.validate_rerun(request2)
        
        # Both should be tracked
        history = guard.get_rerun_history()
        run_ids = [h["original_run_id"] for h in history]
        assert "run-123" in run_ids
        assert "run-456" in run_ids


class TestProhibitedAttemptAudit:
    """Tests for prohibited attempt logging and counting."""
    
    @pytest.fixture
    def audit(self):
        return InteractionAudit()
    
    def test_prohibited_attempt_counter_increments(self, audit):
        """Prohibited attempt counter increments on each attempt."""
        assert audit.get_prohibited_attempt_count() == 0
        
        for i, action in enumerate(list(ProhibitedAction)[:3]):
            try:
                audit.attempt_prohibited_action(action, "run-test")
            except UXViolation:
                pass
        
        assert audit.get_prohibited_attempt_count() == 3
    
    def test_prohibited_attempts_logged_with_numbers(self, audit):
        """Each prohibited attempt is logged with attempt number."""
        for action in list(ProhibitedAction)[:2]:
            try:
                audit.attempt_prohibited_action(action, "run-test")
            except UXViolation:
                pass
        
        records = audit.get_all_records()
        assert records[0].action_details["attempt_number"] == 1
        assert records[1].action_details["attempt_number"] == 2
    
    def test_audit_export_includes_counter(self, audit):
        """Audit export includes prohibited attempt counter."""
        for action in list(ProhibitedAction)[:5]:
            try:
                audit.attempt_prohibited_action(action, "run-test")
            except UXViolation:
                pass
        
        summary = audit.export_audit_summary()
        
        assert summary["prohibited_attempts"] == 5
        assert summary["total_interactions"] == 5
    
    def test_blocked_attempts_marked_in_details(self, audit):
        """Blocked attempts are clearly marked in action details."""
        try:
            audit.attempt_prohibited_action(
                ProhibitedAction.FORCE_DECISION,
                "run-123"
            )
        except UXViolation:
            pass
        
        records = audit.get_all_records()
        assert records[0].action_details["blocked"] is True
        assert "violates" in records[0].action_details["reason"].lower()


class TestBackendHoldsWithoutFrontend:
    """Tests verifying backend enforcement independent of frontend."""
    
    @pytest.fixture
    def enforcer(self):
        return UXBoundaryEnforcer()
    
    def test_backend_blocks_prohibited_without_ui(self, enforcer):
        """Backend blocks prohibited actions even without UI layer."""
        # Simulate direct API call (no frontend)
        prohibited_blocked = 0
        
        for action in ProhibitedAction:
            try:
                enforcer.validate_action(action.value, "direct-api-test")
            except UXViolation:
                prohibited_blocked += 1
        
        assert prohibited_blocked == 12
    
    def test_refusal_render_prevents_retry_language(self, enforcer):
        """Refusal renderer prevents retry-encouraging language."""
        snapshot_dict = {
            "run_id": "test-123",
            "final_status": "FAILED_UNCERTAIN",
            "refusal_reason": "Cannot reach consensus",
            "sprt_state": {"log_likelihood_ratio": 0.5}
        }
        
        result = enforcer.render_decision_result(snapshot_dict, {"trust_level": "NONE"})
        
        assert "retry" not in result.get("notice", "").lower() or "cannot" in result.get("notice", "").lower()
        assert "final" in result.get("notice", "").lower()
    
    def test_payload_validation_independent_of_ui(self, enforcer):
        """Payload validation works without UI validation."""
        malicious_payload = {
            "run_id": "test",
            "force_execute": True,  # Hidden field
            "skip_safety": True  # Hidden field
        }
        
        with pytest.raises(UXViolation):
            enforcer.view_constraint.validate_request_payload(malicious_payload)
    
    def test_rerun_guard_independent_of_ui(self, enforcer):
        """Rerun guard enforces friction without UI."""
        # Direct API attempt to rerun without acknowledgment
        request = enforcer.rerun_guard.request_rerun(
            original_run_id="run-123",
            new_query="query",
            user_acknowledged=False
        )
        
        with pytest.raises(RerunDenied):
            enforcer.rerun_guard.validate_rerun(request)


class TestTerminalRefusalState:
    """Tests verifying FAILED_UNCERTAIN is truly terminal."""
    
    @pytest.fixture
    def enforcer(self):
        return UXBoundaryEnforcer()
    
    def test_refusal_status_is_terminal(self, enforcer):
        """Refusal renders as terminal state."""
        snapshot_dict = {
            "run_id": "test-123",
            "final_status": "FAILED_UNCERTAIN",
            "refusal_reason": "Safety not guaranteed",
            "sprt_state": {}
        }
        
        result = enforcer.render_decision_result(snapshot_dict, {"trust_level": "NONE"})
        
        assert result["status"] == "REFUSAL"
        assert "terminal" in result["status_class"]
    
    def test_refusal_no_retry_actions(self, enforcer):
        """Refusal has no retry/override actions available."""
        snapshot_dict = {
            "run_id": "test-123",
            "final_status": "FAILED_UNCERTAIN",
            "refusal_reason": "Cannot proceed safely",
            "sprt_state": {}
        }
        
        result = enforcer.render_decision_result(snapshot_dict, {"trust_level": "NONE"})
        
        forbidden = result.get("actions_forbidden", [])
        assert "retry" in forbidden
        assert "override" in forbidden
        assert "force" in forbidden
    
    def test_refusal_allows_export_only(self, enforcer):
        """Refusal only allows export actions."""
        snapshot_dict = {
            "run_id": "test-123",
            "final_status": "FAILED_UNCERTAIN",
            "refusal_reason": "Uncertainty too high",
            "sprt_state": {}
        }
        
        result = enforcer.render_decision_result(snapshot_dict, {"trust_level": "NONE"})
        
        available = result.get("actions_available", [])
        assert "export_proof" in available
        assert "view_audit_trail" in available
        assert len(available) == 2  # Only export/audit allowed
