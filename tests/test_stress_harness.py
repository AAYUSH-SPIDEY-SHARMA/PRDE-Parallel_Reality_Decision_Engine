"""
PRDE Stress Harness Tests
Phase 6.3 / Test Suite 2

Tests for:
- 6 stress dimensions
- Breaking point detection
- Divergence budget consumption
- Failure mode classification
"""

import pytest
from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.audit_log import AuditLogger, AuditEventType
from prde.security.consistency import DivergenceBudget
from prde.stress_harness import (
    PRDEStressHarness,
    StressDimension,
    FailureMode,
    StressResult,
    StressError
)


# Test fixtures

@pytest.fixture
def sample_snapshot():
    """Create sample snapshot for stress tests."""
    return RunSnapshot(
        run_id="test-stress-001",
        input_query="Stress test query",
        decision_context={},
        world_models=[{"id": 1}, {"id": 2}, {"id": 3}],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", ["sig1"]),
            AgentSnapshot("a2", "Baseline", "w2", ["sig2"]),
            AgentSnapshot("a3", "Pessimistic", "w3", ["sig3"])
        ],
        debate_history=[
            {"argument_id": "arg-1", "agent_id": "a1", "type": "SUPPORT"}
        ],
        qbaf_state={},
        sprt_state={},
        final_status="CONVERGED_ROBUST",
        final_utility=0.75,
        refusal_reason=None,
        audit_hash_head=None
    )


@pytest.fixture
def sample_logger():
    """Create sample audit logger."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
    logger.log(AuditEventType.DECISION_COMPILED, {})
    logger.log(AuditEventType.WORLDS_GENERATED, {})
    logger.log(AuditEventType.AGENTS_INITIALIZED, {})
    logger.log(AuditEventType.RUN_TERMINATED, {"status": "CONVERGED"})
    logger.seal()
    return logger


@pytest.fixture
def harness(sample_snapshot, sample_logger):
    """Create stress harness."""
    return PRDEStressHarness(sample_snapshot, sample_logger)


# Stress Dimension Enumeration Tests

class TestStressDimensions:
    """Tests for StressDimension enumeration."""
    
    def test_all_six_dimensions_exist(self):
        """All 6 stress dimensions are defined."""
        assert len(StressDimension) == 6
    
    def test_temporal_dimension_exists(self):
        """TEMPORAL dimension exists."""
        assert StressDimension.TEMPORAL.value == "temporal"
    
    def test_structural_dimension_exists(self):
        """STRUCTURAL dimension exists."""
        assert StressDimension.STRUCTURAL.value == "structural"
    
    def test_numerical_dimension_exists(self):
        """NUMERICAL dimension exists."""
        assert StressDimension.NUMERICAL.value == "numerical"
    
    def test_volume_dimension_exists(self):
        """VOLUME dimension exists."""
        assert StressDimension.VOLUME.value == "volume"
    
    def test_memory_dimension_exists(self):
        """MEMORY dimension exists."""
        assert StressDimension.MEMORY.value == "memory"
    
    def test_identity_dimension_exists(self):
        """IDENTITY dimension exists."""
        assert StressDimension.IDENTITY.value == "identity"


# Harness Construction Tests

class TestHarnessConstruction:
    """Tests for PRDEStressHarness construction."""
    
    def test_harness_initializes(self, sample_snapshot, sample_logger):
        """Harness initializes with snapshot and logger."""
        harness = PRDEStressHarness(sample_snapshot, sample_logger)
        assert harness._snapshot == sample_snapshot
    
    def test_harness_accepts_custom_budget(self, sample_snapshot, sample_logger):
        """Harness accepts custom divergence budget."""
        budget = DivergenceBudget(utility_tolerance=0.1)
        harness = PRDEStressHarness(sample_snapshot, sample_logger, budget)
        assert harness._budget.utility_tolerance == 0.1


# Apply Stress Tests

class TestApplyStress:
    """Tests for apply_stress method."""
    
    def test_apply_stress_returns_result(self, harness):
        """apply_stress returns StressResult."""
        result = harness.apply_stress(StressDimension.TEMPORAL, 0.5)
        assert isinstance(result, StressResult)
    
    def test_intensity_must_be_in_range(self, harness):
        """Intensity must be 0.0-1.0."""
        with pytest.raises(StressError):
            harness.apply_stress(StressDimension.TEMPORAL, 1.5)
    
    def test_result_has_required_fields(self, harness):
        """StressResult has all required fields."""
        result = harness.apply_stress(StressDimension.NUMERICAL, 0.3)
        
        assert hasattr(result, "stress_type")
        assert hasattr(result, "intensity")
        assert hasattr(result, "max_safe_threshold")
        assert hasattr(result, "failure_threshold")
        assert hasattr(result, "failure_mode")
        assert hasattr(result, "divergence_budget_consumed")


# Temporal Stress Tests

class TestTemporalStress:
    """Tests for temporal stress dimension."""
    
    def test_low_intensity_no_failure(self, harness):
        """Low temporal intensity causes no failure."""
        result = harness.apply_stress(StressDimension.TEMPORAL, 0.1)
        assert result.failure_mode == FailureMode.NONE
    
    def test_high_intensity_causes_failure(self, harness):
        """High temporal intensity causes failure."""
        result = harness.apply_stress(StressDimension.TEMPORAL, 0.9)
        assert result.failure_mode != FailureMode.NONE
    
    def test_temporal_consumes_budget(self, harness):
        """Temporal stress consumes divergence budget."""
        result = harness.apply_stress(StressDimension.TEMPORAL, 0.5)
        assert result.divergence_budget_consumed > 0


# Structural Stress Tests

class TestStructuralStress:
    """Tests for structural stress dimension."""
    
    def test_structural_stress_returns_result(self, harness):
        """Structural stress returns result."""
        result = harness.apply_stress(StressDimension.STRUCTURAL, 0.5)
        assert result.stress_type == "structural"
    
    def test_high_structural_causes_broken(self, harness):
        """High structural stress causes BROKEN."""
        result = harness.apply_stress(StressDimension.STRUCTURAL, 0.5)
        assert result.failure_mode == FailureMode.BROKEN


# Numerical Stress Tests

class TestNumericalStress:
    """Tests for numerical stress dimension."""
    
    def test_numerical_tracks_epsilon(self, harness):
        """Numerical stress tracks epsilon value."""
        result = harness.apply_stress(StressDimension.NUMERICAL, 0.5)
        assert "epsilon" in result.details
    
    def test_numerical_checks_tolerance(self, harness):
        """Numerical stress checks against tolerance."""
        result = harness.apply_stress(StressDimension.NUMERICAL, 0.1)
        assert "tolerance" in result.details


# Volume Stress Tests

class TestVolumeStress:
    """Tests for volume stress dimension."""
    
    def test_volume_multiplier_calculated(self, harness):
        """Volume stress calculates multiplier."""
        result = harness.apply_stress(StressDimension.VOLUME, 1.0)
        assert result.details["volume_multiplier"] == 10.0  # Max 10x
    
    def test_low_volume_no_failure(self, harness):
        """Low volume stress causes no failure."""
        result = harness.apply_stress(StressDimension.VOLUME, 0.3)
        assert result.failure_mode == FailureMode.NONE


# Memory Stress Tests

class TestMemoryStress:
    """Tests for memory stress dimension."""
    
    def test_memory_stress_is_critical(self, harness):
        """Memory stress consumes most of budget."""
        result = harness.apply_stress(StressDimension.MEMORY, 0.5)
        assert result.divergence_budget_consumed >= 0.4
    
    def test_low_memory_loss_tolerated(self, harness):
        """Low memory loss is tolerated."""
        result = harness.apply_stress(StressDimension.MEMORY, 0.03)
        assert result.failure_mode == FailureMode.NONE


# Identity Stress Tests

class TestIdentityStress:
    """Tests for identity stress dimension."""
    
    def test_identity_stress_returns_result(self, harness):
        """Identity stress returns result."""
        result = harness.apply_stress(StressDimension.IDENTITY, 0.4)
        assert result.stress_type == "identity"
    
    def test_high_truncation_causes_mismatch(self, harness):
        """High truncation causes replay mismatch."""
        result = harness.apply_stress(StressDimension.IDENTITY, 0.6)
        assert result.failure_mode == FailureMode.REPLAY_MISMATCH


# Breaking Point Tests

class TestBreakingPoint:
    """Tests for find_breaking_point method."""
    
    def test_find_breaking_point_returns_result(self, harness):
        """find_breaking_point returns StressResult."""
        result = harness.find_breaking_point(StressDimension.TEMPORAL)
        assert isinstance(result, StressResult)
    
    def test_breaking_point_has_thresholds(self, harness):
        """Breaking point result has thresholds."""
        result = harness.find_breaking_point(StressDimension.NUMERICAL)
        assert result.max_safe_threshold is not None
        assert result.failure_threshold is not None


# Run All Dimensions Tests

class TestRunAllDimensions:
    """Tests for run_all_dimensions method."""
    
    def test_run_all_returns_dict(self, harness):
        """run_all_dimensions returns dictionary."""
        results = harness.run_all_dimensions()
        assert isinstance(results, dict)
    
    def test_run_all_covers_all_dimensions(self, harness):
        """run_all_dimensions covers all 6 dimensions."""
        results = harness.run_all_dimensions()
        assert len(results) == 6
    
    def test_each_dimension_has_result(self, harness):
        """Each dimension has a StressResult."""
        results = harness.run_all_dimensions()
        for dim in StressDimension:
            assert dim.value in results
            assert isinstance(results[dim.value], StressResult)


# Stress Summary Tests

class TestStressSummary:
    """Tests for get_stress_summary method."""
    
    def test_summary_returns_dict(self, harness):
        """get_stress_summary returns dictionary."""
        summary = harness.get_stress_summary()
        assert isinstance(summary, dict)
    
    def test_summary_has_resilient_info(self, harness):
        """Summary includes most resilient dimension."""
        summary = harness.get_stress_summary()
        assert "most_resilient" in summary
    
    def test_summary_has_fragile_info(self, harness):
        """Summary includes most fragile dimension."""
        summary = harness.get_stress_summary()
        assert "most_fragile" in summary
    
    def test_summary_has_budget_consumption(self, harness):
        """Summary includes budget consumption."""
        summary = harness.get_stress_summary()
        assert "total_budget_consumed" in summary


# Divergence Budget Consumption Tests

class TestDivergenceBudgetConsumption:
    """Tests for divergence budget consumption."""
    
    def test_measure_consumption_returns_float(self, harness):
        """measure_divergence_budget_consumption returns float."""
        consumption = harness.measure_divergence_budget_consumption(
            StressDimension.TEMPORAL, 0.5
        )
        assert isinstance(consumption, float)
    
    def test_consumption_increases_with_intensity(self, harness):
        """Budget consumption increases with intensity."""
        low = harness.measure_divergence_budget_consumption(StressDimension.TEMPORAL, 0.1)
        high = harness.measure_divergence_budget_consumption(StressDimension.TEMPORAL, 0.9)
        assert high > low


# Safe Thresholds Tests

class TestSafeThresholds:
    """Tests for get_safe_thresholds method."""
    
    def test_get_safe_thresholds_returns_dict(self, harness):
        """get_safe_thresholds returns dictionary."""
        thresholds = harness.get_safe_thresholds()
        assert isinstance(thresholds, dict)
    
    def test_each_dimension_has_threshold(self, harness):
        """Each dimension has a safe threshold."""
        thresholds = harness.get_safe_thresholds()
        for dim in StressDimension:
            assert dim.value in thresholds
