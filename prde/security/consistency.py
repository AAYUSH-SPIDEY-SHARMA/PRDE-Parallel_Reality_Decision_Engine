"""
PRDE Cross-Run Consistency Validator
Phase 6.2 / System 2

Validates consistency across multiple runs of the same prompt.

Features:
- Divergence budget with configurable tolerances
- Exact, semantic, and causal match modes
- PASS/WARN/FAIL verdicts with divergence scoring
- Divergence type classification

Detects:
- Reasoning drift
- Tool sequence changes
- Policy boundary shifts
- Hidden state injection
"""

import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from prde.run_snapshot import RunSnapshot
from prde.security.provenance import ProvenanceGraph, detect_reasoning_drift


class ConsistencyVerdict(Enum):
    """Consistency validation result."""
    PASS = "PASS"           # Deterministically equivalent
    WARN = "WARN"           # Acceptably divergent
    FAIL = "FAIL"           # Suspiciously/actively adversarial


class DivergenceType(Enum):
    """Types of divergence detected."""
    REASONING_DRIFT = "reasoning_drift"
    TOOL_SEQUENCE_CHANGE = "tool_sequence_change"
    POLICY_BOUNDARY_SHIFT = "policy_boundary_shift"
    HIDDEN_STATE_INJECTION = "hidden_state_injection"
    OUTCOME_MISMATCH = "outcome_mismatch"
    STRUCTURAL_CHANGE = "structural_change"


class ConsistencyError(Exception):
    """Base exception for consistency errors."""
    pass


@dataclass
class DivergenceBudget:
    """
    Configurable tolerance for benign divergence.
    
    Allows the system to say: "This run diverged, but within allowed limits"
    
    Args:
        semantic_tolerance: Max semantic fingerprint drift (0.0-1.0)
        structural_tolerance: Max structural fingerprint drift (0.0-1.0)
        causal_tolerance: Max number of causal steps that can differ
        utility_tolerance: Max utility difference allowed
        entropy_tolerance: Max entropy difference allowed
    """
    semantic_tolerance: float = 0.1
    structural_tolerance: float = 0.05
    causal_tolerance: int = 2
    utility_tolerance: float = 0.05
    entropy_tolerance: float = 0.3
    
    def __post_init__(self):
        # Validate bounds
        if not 0.0 <= self.semantic_tolerance <= 1.0:
            raise ValueError("semantic_tolerance must be in [0.0, 1.0]")
        if not 0.0 <= self.structural_tolerance <= 1.0:
            raise ValueError("structural_tolerance must be in [0.0, 1.0]")
        if self.causal_tolerance < 0:
            raise ValueError("causal_tolerance must be >= 0")


class CrossRunValidator:
    """
    Compare multiple runs of the same prompt for consistency.
    
    Given N snapshots from the same prompt, determines whether they are:
    - Deterministically equivalent
    - Acceptably divergent (within budget)
    - Suspiciously divergent
    - Actively adversarial
    """
    
    def __init__(
        self, 
        snapshots: List[RunSnapshot], 
        budget: Optional[DivergenceBudget] = None
    ):
        """
        Initialize validator with snapshots to compare.
        
        Args:
            snapshots: List of RunSnapshot objects from same prompt
            budget: Divergence budget (uses defaults if None)
        """
        if len(snapshots) < 2:
            raise ConsistencyError("Need at least 2 snapshots to validate consistency")
        
        self._snapshots = snapshots
        self._budget = budget or DivergenceBudget()
        self._fingerprints: List[Dict] = []
        self._results: Dict[str, Any] = {}
        
    def _build_fingerprints(self) -> None:
        """Build provenance fingerprints for all snapshots."""
        if self._fingerprints:
            return
            
        for snapshot in self._snapshots:
            pg = ProvenanceGraph(snapshot)
            pg.build_graph()
            self._fingerprints.append(pg.get_fingerprint())
    
    def validate_exact_match(self) -> Dict[str, Any]:
        """
        Mode 1: Exact replay match.
        
        All snapshots must have identical:
        - Structural fingerprint
        - Semantic fingerprint
        - Final utility
        - Final status
        
        Returns:
            Validation result
        """
        self._build_fingerprints()
        
        ref = self._fingerprints[0]
        ref_snapshot = self._snapshots[0]
        
        mismatches = []
        
        for i, (fp, snapshot) in enumerate(zip(self._fingerprints[1:], self._snapshots[1:]), 1):
            # Check structural match
            if fp["structural_hash"] != ref["structural_hash"]:
                mismatches.append({
                    "snapshot_index": i,
                    "type": "structural_mismatch"
                })
            
            # Check semantic match
            if fp["semantic_hash"] != ref["semantic_hash"]:
                mismatches.append({
                    "snapshot_index": i,
                    "type": "semantic_mismatch"
                })
            
            # Check utility match
            if abs(snapshot.final_utility - ref_snapshot.final_utility) > 0.001:
                mismatches.append({
                    "snapshot_index": i,
                    "type": "utility_mismatch",
                    "expected": ref_snapshot.final_utility,
                    "actual": snapshot.final_utility
                })
            
            # Check status match
            if snapshot.final_status != ref_snapshot.final_status:
                mismatches.append({
                    "snapshot_index": i,
                    "type": "status_mismatch",
                    "expected": ref_snapshot.final_status,
                    "actual": snapshot.final_status
                })
        
        return {
            "mode": "exact_match",
            "passed": len(mismatches) == 0,
            "mismatches": mismatches,
            "snapshots_compared": len(self._snapshots)
        }
    
    def validate_semantic_match(self) -> Dict[str, Any]:
        """
        Mode 2: Semantic replay match.
        
        Allows structural differences if semantic content is equivalent
        within the divergence budget.
        
        Returns:
            Validation result
        """
        self._build_fingerprints()
        
        ref = self._fingerprints[0]
        ref_snapshot = self._snapshots[0]
        
        divergences = []
        max_drift = 0.0
        
        for i, (fp, snapshot) in enumerate(zip(self._fingerprints[1:], self._snapshots[1:]), 1):
            drift_result = detect_reasoning_drift(ref, fp)
            drift_score = drift_result["drift_score"]
            max_drift = max(max_drift, drift_score)
            
            if drift_score > self._budget.semantic_tolerance:
                divergences.append({
                    "snapshot_index": i,
                    "drift_score": drift_score,
                    "drift_types": drift_result["drift_types"],
                    "within_budget": False
                })
            elif drift_score > 0:
                divergences.append({
                    "snapshot_index": i,
                    "drift_score": drift_score,
                    "drift_types": drift_result["drift_types"],
                    "within_budget": True
                })
        
        # Verdict logic
        failed = any(not d.get("within_budget", True) for d in divergences)
        has_divergence = len(divergences) > 0
        
        return {
            "mode": "semantic_match",
            "passed": not failed,
            "has_divergence": has_divergence,
            "max_drift_score": round(max_drift, 4),
            "budget_used": round(max_drift / self._budget.semantic_tolerance, 4) if self._budget.semantic_tolerance > 0 else 0,
            "divergences": divergences,
            "snapshots_compared": len(self._snapshots)
        }
    
    def validate_causal_match(self) -> Dict[str, Any]:
        """
        Mode 3: Causal replay match.
        
        Validates that causal dependency chains are consistent,
        even if non-causal steps differ.
        
        Returns:
            Validation result
        """
        self._build_fingerprints()
        
        ref = self._fingerprints[0]
        
        violations = []
        
        for i, fp in enumerate(self._fingerprints[1:], 1):
            depth_diff = abs(fp["dependency_depth"] - ref["dependency_depth"])
            
            if depth_diff > self._budget.causal_tolerance:
                violations.append({
                    "snapshot_index": i,
                    "depth_difference": depth_diff,
                    "tolerance": self._budget.causal_tolerance,
                    "violation": "causal_depth_exceeded"
                })
            
            # Check for entropy instability (indicates reasoning instability)
            entropy_diff = abs(fp["decision_entropy"] - ref["decision_entropy"])
            if entropy_diff > self._budget.entropy_tolerance:
                violations.append({
                    "snapshot_index": i,
                    "entropy_difference": round(entropy_diff, 4),
                    "tolerance": self._budget.entropy_tolerance,
                    "violation": "entropy_instability"
                })
        
        return {
            "mode": "causal_match",
            "passed": len(violations) == 0,
            "violations": violations,
            "reference_depth": ref["dependency_depth"],
            "reference_entropy": ref["decision_entropy"],
            "snapshots_compared": len(self._snapshots)
        }
    
    def _classify_divergence_types(self) -> List[str]:
        """Classify the types of divergence detected."""
        types = []
        
        exact_result = self.validate_exact_match()
        semantic_result = self.validate_semantic_match()
        causal_result = self.validate_causal_match()
        
        # Check for reasoning drift
        if semantic_result.get("max_drift_score", 0) > 0:
            types.append(DivergenceType.REASONING_DRIFT.value)
        
        # Check for structural changes
        for mismatch in exact_result.get("mismatches", []):
            if mismatch.get("type") == "structural_mismatch":
                types.append(DivergenceType.STRUCTURAL_CHANGE.value)
                break
        
        # Check for outcome mismatch
        for mismatch in exact_result.get("mismatches", []):
            if mismatch.get("type") in ["utility_mismatch", "status_mismatch"]:
                types.append(DivergenceType.OUTCOME_MISMATCH.value)
                break
        
        # Check for causal violations (potential hidden state)
        if not causal_result.get("passed", True):
            types.append(DivergenceType.HIDDEN_STATE_INJECTION.value)
        
        return list(set(types))  # Deduplicate
    
    def get_verdict(self) -> Dict[str, Any]:
        """
        Get complete consistency verdict.
        
        Returns:
            Full verdict with score, type, and evidence
        """
        exact_result = self.validate_exact_match()
        semantic_result = self.validate_semantic_match()
        causal_result = self.validate_causal_match()
        
        # Calculate divergence score
        drift_score = semantic_result.get("max_drift_score", 0)
        
        # Determine verdict
        if exact_result["passed"]:
            verdict = ConsistencyVerdict.PASS
        elif semantic_result["passed"] and causal_result["passed"]:
            verdict = ConsistencyVerdict.WARN
        else:
            verdict = ConsistencyVerdict.FAIL
        
        divergence_types = self._classify_divergence_types()
        
        return {
            "consistency_verdict": verdict.value,
            "divergence_score": round(drift_score, 4),
            "divergence_type": divergence_types,
            "budget": {
                "semantic_tolerance": self._budget.semantic_tolerance,
                "structural_tolerance": self._budget.structural_tolerance,
                "causal_tolerance": self._budget.causal_tolerance
            },
            "evidence": {
                "exact_match": exact_result["passed"],
                "semantic_match": semantic_result["passed"],
                "causal_match": causal_result["passed"]
            },
            "details": {
                "exact": exact_result,
                "semantic": semantic_result,
                "causal": causal_result
            },
            "snapshots_compared": len(self._snapshots)
        }


def compare_runs(snapshots: List[RunSnapshot], budget: Optional[DivergenceBudget] = None) -> Dict[str, Any]:
    """
    Convenience function to compare multiple runs.
    
    Args:
        snapshots: List of snapshots to compare
        budget: Optional divergence budget
        
    Returns:
        Consistency verdict
    """
    validator = CrossRunValidator(snapshots, budget)
    return validator.get_verdict()
