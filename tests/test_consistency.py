"""
PRDE Cross-Run Consistency Validator Tests
Phase 6.2 / Test Suite 2

Tests for:
- DivergenceBudget configuration
- CrossRunValidator modes
- PASS/WARN/FAIL verdicts
- Divergence scoring
"""

import pytest
from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.security.consistency import (
    CrossRunValidator,
    DivergenceBudget,
    ConsistencyVerdict,
    DivergenceType,
    ConsistencyError,
    compare_runs
)


# Test fixtures

def create_snapshot(run_id, utility=0.72, status="CONVERGED_ROBUST", debate_content="test"):
    """Helper to create test snapshots."""
    return RunSnapshot(
        run_id=run_id,
        input_query="Should we expand?",
        decision_context={},
        world_models=[{"id": 1}, {"id": 2}, {"id": 3}],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", []),
            AgentSnapshot("a2", "Baseline", "w2", []),
            AgentSnapshot("a3", "Pessimistic", "w3", [])
        ],
        debate_history=[
            {"argument_id": "arg-1", "agent_id": "a1", "type": "SUPPORT",
             "target_argument_id": None, "weight": 0.8, "turn_index": 0,
             "summary": debate_content}
        ],
        qbaf_state={},
        sprt_state={},
        final_status=status,
        final_utility=utility,
        refusal_reason=None,
        audit_hash_head=None
    )


@pytest.fixture
def identical_snapshots():
    """Two identical snapshots."""
    return [create_snapshot("run-1"), create_snapshot("run-2")]


@pytest.fixture
def divergent_snapshots():
    """Two snapshots with different debate content."""
    return [
        create_snapshot("run-1", debate_content="Market shows growth"),
        create_snapshot("run-2", debate_content="Market shows decline")
    ]


# DivergenceBudget Tests

class TestDivergenceBudget:
    """Tests for DivergenceBudget dataclass."""
    
    def test_default_values(self):
        """Budget has sensible defaults."""
        budget = DivergenceBudget()
        
        assert budget.semantic_tolerance == 0.1
        assert budget.structural_tolerance == 0.05
        assert budget.causal_tolerance == 2
    
    def test_custom_values(self):
        """Budget accepts custom values."""
        budget = DivergenceBudget(
            semantic_tolerance=0.2,
            structural_tolerance=0.1,
            causal_tolerance=5
        )
        
        assert budget.semantic_tolerance == 0.2
        assert budget.causal_tolerance == 5
    
    def test_invalid_semantic_tolerance_rejected(self):
        """Invalid semantic tolerance raises error."""
        with pytest.raises(ValueError):
            DivergenceBudget(semantic_tolerance=1.5)
    
    def test_invalid_causal_tolerance_rejected(self):
        """Negative causal tolerance raises error."""
        with pytest.raises(ValueError):
            DivergenceBudget(causal_tolerance=-1)


# CrossRunValidator Construction Tests

class TestValidatorConstruction:
    """Tests for validator construction."""
    
    def test_requires_minimum_two_snapshots(self):
        """Validator requires at least 2 snapshots."""
        with pytest.raises(ConsistencyError):
            CrossRunValidator([create_snapshot("run-1")])
    
    def test_accepts_two_snapshots(self, identical_snapshots):
        """Validator accepts 2+ snapshots."""
        validator = CrossRunValidator(identical_snapshots)
        assert len(validator._snapshots) == 2
    
    def test_uses_default_budget(self, identical_snapshots):
        """Validator uses default budget if not provided."""
        validator = CrossRunValidator(identical_snapshots)
        assert validator._budget is not None
    
    def test_accepts_custom_budget(self, identical_snapshots):
        """Validator accepts custom budget."""
        budget = DivergenceBudget(semantic_tolerance=0.5)
        validator = CrossRunValidator(identical_snapshots, budget)
        assert validator._budget.semantic_tolerance == 0.5


# Exact Match Mode Tests

class TestExactMatchMode:
    """Tests for exact match validation."""
    
    def test_identical_snapshots_pass(self, identical_snapshots):
        """Identical snapshots pass exact match."""
        validator = CrossRunValidator(identical_snapshots)
        result = validator.validate_exact_match()
        
        assert result["passed"] is True
        assert len(result["mismatches"]) == 0
    
    def test_different_utility_fails(self):
        """Different utility causes failure."""
        snapshots = [
            create_snapshot("run-1", utility=0.72),
            create_snapshot("run-2", utility=0.85)
        ]
        validator = CrossRunValidator(snapshots)
        result = validator.validate_exact_match()
        
        assert result["passed"] is False
        assert any(m["type"] == "utility_mismatch" for m in result["mismatches"])
    
    def test_different_status_fails(self):
        """Different status causes failure."""
        snapshots = [
            create_snapshot("run-1", status="CONVERGED_ROBUST"),
            create_snapshot("run-2", status="CONVERGED_FRAGILE")
        ]
        validator = CrossRunValidator(snapshots)
        result = validator.validate_exact_match()
        
        assert result["passed"] is False
        assert any(m["type"] == "status_mismatch" for m in result["mismatches"])


# Semantic Match Mode Tests

class TestSemanticMatchMode:
    """Tests for semantic match validation."""
    
    def test_identical_passes(self, identical_snapshots):
        """Identical snapshots pass semantic match."""
        validator = CrossRunValidator(identical_snapshots)
        result = validator.validate_semantic_match()
        
        assert result["passed"] is True
    
    def test_divergent_within_budget_passes(self, divergent_snapshots):
        """Divergent snapshots within budget pass."""
        budget = DivergenceBudget(semantic_tolerance=1.0)  # Very tolerant
        validator = CrossRunValidator(divergent_snapshots, budget)
        result = validator.validate_semantic_match()
        
        assert result["passed"] is True
    
    def test_divergent_exceeds_budget_fails(self, divergent_snapshots):
        """Divergent snapshots exceeding budget fail."""
        budget = DivergenceBudget(semantic_tolerance=0.0)  # Zero tolerance
        validator = CrossRunValidator(divergent_snapshots, budget)
        result = validator.validate_semantic_match()
        
        assert result["passed"] is False


# Causal Match Mode Tests

class TestCausalMatchMode:
    """Tests for causal match validation."""
    
    def test_identical_passes(self, identical_snapshots):
        """Identical snapshots pass causal match."""
        validator = CrossRunValidator(identical_snapshots)
        result = validator.validate_causal_match()
        
        assert result["passed"] is True
    
    def test_result_has_reference_depth(self, identical_snapshots):
        """Result includes reference depth."""
        validator = CrossRunValidator(identical_snapshots)
        result = validator.validate_causal_match()
        
        assert "reference_depth" in result


# Full Verdict Tests

class TestFullVerdict:
    """Tests for complete verdict generation."""
    
    def test_verdict_has_required_fields(self, identical_snapshots):
        """Verdict has all required fields."""
        validator = CrossRunValidator(identical_snapshots)
        verdict = validator.get_verdict()
        
        assert "consistency_verdict" in verdict
        assert "divergence_score" in verdict
        assert "divergence_type" in verdict
        assert "evidence" in verdict
    
    def test_identical_snapshots_pass_verdict(self, identical_snapshots):
        """Identical snapshots get PASS verdict."""
        validator = CrossRunValidator(identical_snapshots)
        verdict = validator.get_verdict()
        
        assert verdict["consistency_verdict"] == "PASS"
    
    def test_divergent_snapshots_warn_or_fail(self, divergent_snapshots):
        """Divergent snapshots get WARN or FAIL verdict."""
        validator = CrossRunValidator(divergent_snapshots)
        verdict = validator.get_verdict()
        
        assert verdict["consistency_verdict"] in ["WARN", "FAIL"]
    
    def test_divergence_score_in_range(self, divergent_snapshots):
        """Divergence score is in [0, 1] range."""
        validator = CrossRunValidator(divergent_snapshots)
        verdict = validator.get_verdict()
        
        assert 0.0 <= verdict["divergence_score"] <= 1.0


# Convenience Function Tests

class TestConvenienceFunction:
    """Tests for compare_runs convenience function."""
    
    def test_compare_runs_returns_verdict(self, identical_snapshots):
        """compare_runs returns a verdict dict."""
        verdict = compare_runs(identical_snapshots)
        
        assert isinstance(verdict, dict)
        assert "consistency_verdict" in verdict
    
    def test_compare_runs_with_budget(self, divergent_snapshots):
        """compare_runs accepts custom budget."""
        budget = DivergenceBudget(semantic_tolerance=1.0)
        verdict = compare_runs(divergent_snapshots, budget)
        
        # High tolerance means within budget, so should get WARN (not FAIL)
        # PASS is only for exact matches
        assert verdict["consistency_verdict"] in ["PASS", "WARN"]


# False Positive Budget Tests (Metamorphic)

class TestFalsePositivePrevention:
    """Tests to ensure benign changes don't trigger false positives."""
    
    def test_identical_runs_never_fail(self, identical_snapshots):
        """Identical runs should never get FAIL verdict."""
        validator = CrossRunValidator(identical_snapshots)
        verdict = validator.get_verdict()
        
        assert verdict["consistency_verdict"] != "FAIL"
    
    def test_warn_stays_warn_with_small_perturbation(self):
        """WARN verdict is stable under small changes."""
        # Create slightly different but similar snapshots
        snapshots = [
            create_snapshot("run-1", utility=0.72),
            create_snapshot("run-2", utility=0.73)  # Small diff
        ]
        budget = DivergenceBudget(utility_tolerance=0.05)
        validator = CrossRunValidator(snapshots, budget)
        verdict = validator.get_verdict()
        
        # Should not be FAIL for such small difference
        assert verdict["consistency_verdict"] in ["PASS", "WARN"]
