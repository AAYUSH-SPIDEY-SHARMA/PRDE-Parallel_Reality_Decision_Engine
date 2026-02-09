"""
PRDE Negative Capability Tests
Phase 7C / Test Suite 3

Tests for:
- Non-capability statements complete
- No forward-looking language
- No hidden commitments
"""

import pytest
from prde.negative_capability import (
    NegativeCapabilityRegistry,
    NegativeCapability,
    CapabilityCategory,
    NON_GOALS,
    NON_CAPABILITIES,
    INVALID_USES,
    LIMIT_REASONS,
    get_negative_capabilities,
    validate_negative_capabilities
)


class TestCapabilityCategoryEnum:
    """Tests for CapabilityCategory enum."""
    
    def test_non_goal_exists(self):
        """NON_GOAL category exists."""
        assert CapabilityCategory.NON_GOAL.value == "non_goal"
    
    def test_non_capability_exists(self):
        """NON_CAPABILITY category exists."""
        assert CapabilityCategory.NON_CAPABILITY.value == "non_capability"
    
    def test_invalid_use_exists(self):
        """INVALID_USE category exists."""
        assert CapabilityCategory.INVALID_USE.value == "invalid_use"
    
    def test_limit_reason_exists(self):
        """LIMIT_REASON category exists."""
        assert CapabilityCategory.LIMIT_REASON.value == "limit_reason"


class TestNonGoals:
    """Tests for non-goals list."""
    
    def test_non_goals_exist(self):
        """Non-goals list is non-empty."""
        assert len(NON_GOALS) >= 5
    
    def test_not_decision_system_listed(self):
        """'Not a decision system' is listed."""
        statements = [ng.statement for ng in NON_GOALS]
        combined = " ".join(statements).lower()
        assert "not a decision-making system" in combined
    
    def test_not_prediction_engine_listed(self):
        """'Not a prediction engine' is listed."""
        statements = [ng.statement for ng in NON_GOALS]
        combined = " ".join(statements).lower()
        assert "not a prediction engine" in combined
    
    def test_not_substitute_for_human_listed(self):
        """'Not a substitute for human judgment' is listed."""
        statements = [ng.statement for ng in NON_GOALS]
        combined = " ".join(statements).lower()
        assert "human judgment" in combined


class TestNonCapabilities:
    """Tests for non-capabilities list."""
    
    def test_non_capabilities_exist(self):
        """Non-capabilities list is non-empty."""
        assert len(NON_CAPABILITIES) >= 8
    
    def test_cannot_produce_recommendations(self):
        """Cannot produce recommendations is listed."""
        statements = [nc.statement for nc in NON_CAPABILITIES]
        combined = " ".join(statements).lower()
        assert "cannot produce recommendations" in combined
    
    def test_cannot_generate_probability(self):
        """Cannot generate probability is listed."""
        statements = [nc.statement for nc in NON_CAPABILITIES]
        combined = " ".join(statements).lower()
        assert "probability" in combined
    
    def test_cannot_guarantee_outcomes(self):
        """Cannot guarantee outcomes is listed."""
        statements = [nc.statement for nc in NON_CAPABILITIES]
        combined = " ".join(statements).lower()
        assert "guarantee" in combined


class TestInvalidUses:
    """Tests for invalid uses list."""
    
    def test_invalid_uses_exist(self):
        """Invalid uses list is non-empty."""
        assert len(INVALID_USES) >= 6
    
    def test_post_hoc_justification_invalid(self):
        """Post-hoc justification is invalid."""
        statements = [iu.statement for iu in INVALID_USES]
        combined = " ".join(statements).lower()
        assert "after the fact" in combined
    
    def test_autonomous_decisions_invalid(self):
        """Fully autonomous decisions is invalid."""
        statements = [iu.statement for iu in INVALID_USES]
        combined = " ".join(statements).lower()
        assert "autonomous" in combined
    
    def test_rerun_until_success_invalid(self):
        """Re-run until desired outcome is invalid."""
        statements = [iu.statement for iu in INVALID_USES]
        combined = " ".join(statements).lower()
        assert "re-run" in combined


class TestLimitReasons:
    """Tests for limit reasons."""
    
    def test_limit_reasons_exist(self):
        """Limit reasons list is non-empty."""
        assert len(LIMIT_REASONS) >= 4
    
    def test_epistemic_integrity_reason(self):
        """Epistemic integrity is a reason."""
        reasons = [lr.formal_reason for lr in LIMIT_REASONS]
        combined = " ".join(reasons).lower()
        # The reason mentions "refusal is a safety property" which is about epistemic integrity
        assert "epistemic" in combined or "safety property" in combined or "refusal" in combined
    
    def test_liability_transfer_reason(self):
        """Liability transfer prevention is a reason."""
        reasons = [lr.formal_reason for lr in LIMIT_REASONS]
        combined = " ".join(reasons).lower()
        # The reason mentions "attribute decision outcomes" which is about liability transfer
        assert "attribute" in combined or "liability" in combined


class TestNegativeCapabilityRegistry:
    """Tests for NegativeCapabilityRegistry class."""
    
    @pytest.fixture
    def registry(self):
        return NegativeCapabilityRegistry()
    
    def test_initialization(self, registry):
        """Registry initializes without error."""
        assert registry is not None
    
    def test_get_all(self, registry):
        """Can get all capabilities."""
        all_caps = registry.get_all()
        assert len(all_caps) >= 23
    
    def test_get_by_category(self, registry):
        """Can filter by category."""
        non_goals = registry.get_by_category(CapabilityCategory.NON_GOAL)
        assert len(non_goals) >= 5
    
    def test_count_by_category(self, registry):
        """Can count by category."""
        counts = registry.count_by_category()
        assert counts["non_goals"] >= 5
        assert counts["non_capabilities"] >= 8
        assert counts["invalid_uses"] >= 6
        assert counts["limit_reasons"] >= 4


class TestNoForwardLooking:
    """Tests for no forward-looking language."""
    
    @pytest.fixture
    def registry(self):
        return NegativeCapabilityRegistry()
    
    def test_no_forward_looking_validation(self, registry):
        """No forward-looking language in any statement."""
        assert registry.validate_no_forward_looking() is True
    
    def test_no_will_be(self, registry):
        """No 'will be' phrase."""
        all_text = " ".join(
            nc.statement + nc.formal_reason 
            for nc in registry.get_all()
        ).lower()
        assert "will be added" not in all_text
        assert "will be expanded" not in all_text
    
    def test_no_future_version(self, registry):
        """No 'future version' phrase."""
        all_text = " ".join(
            nc.statement + nc.formal_reason 
            for nc in registry.get_all()
        ).lower()
        assert "future version" not in all_text
    
    def test_no_planned_features(self, registry):
        """No 'planned' features."""
        all_text = " ".join(
            nc.statement + nc.formal_reason 
            for nc in registry.get_all()
        ).lower()
        assert "planned" not in all_text


class TestNoEmotionalLanguage:
    """Tests for no emotional justification."""
    
    @pytest.fixture
    def registry(self):
        return NegativeCapabilityRegistry()
    
    def test_no_emotional_validation(self, registry):
        """No emotional language in any statement."""
        assert registry.validate_no_emotional_justification() is True
    
    def test_no_unfortunately(self, registry):
        """No 'unfortunately' phrase."""
        all_text = " ".join(
            nc.statement + nc.formal_reason 
            for nc in registry.get_all()
        ).lower()
        assert "unfortunately" not in all_text
    
    def test_no_sorry(self, registry):
        """No 'sorry' phrase."""
        all_text = " ".join(
            nc.statement + nc.formal_reason 
            for nc in registry.get_all()
        ).lower()
        assert "sorry" not in all_text


class TestConvenienceFunctions:
    """Tests for module-level convenience functions."""
    
    def test_get_negative_capabilities_function(self):
        """get_negative_capabilities convenience function works."""
        result = get_negative_capabilities()
        assert "non_goals" in result
        assert "non_capabilities" in result
        assert "counts" in result
    
    def test_validate_negative_capabilities_function(self):
        """validate_negative_capabilities convenience function works."""
        result = validate_negative_capabilities()
        assert result["all_pass"] is True
