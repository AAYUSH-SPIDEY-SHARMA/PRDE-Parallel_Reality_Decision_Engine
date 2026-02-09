"""
PRDE Misinterpretation Guard Tests
Phase 7B / Test Suite 4

Tests for:
- Invalid inference detection
- Edge phrasing cases
- Near-miss detection
- Non-claims enumeration
"""

import pytest
from prde.misinterpretation_guard import (
    InferenceValidity,
    OutcomeType,
    NonClaim,
    InferenceCheck,
    MisinterpretationGuard,
    NON_CLAIMS,
    FORBIDDEN_INFERENCE_PATTERNS,
    check_inference,
    get_non_claims
)


class TestEnums:
    """Tests for guard enums."""
    
    def test_inference_validity_values(self):
        """InferenceValidity has expected values."""
        assert InferenceValidity.VALID.value == "valid"
        assert InferenceValidity.INVALID.value == "invalid"
        assert InferenceValidity.UNSUPPORTED.value == "unsupported"
    
    def test_outcome_type_values(self):
        """OutcomeType has expected values."""
        assert OutcomeType.CONVERGED_ROBUST.value == "CONVERGED_ROBUST"
        assert OutcomeType.CONVERGED_FRAGILE.value == "CONVERGED_FRAGILE"
        assert OutcomeType.FAILED_UNCERTAIN.value == "FAILED_UNCERTAIN"


class TestNonClaimsDefinition:
    """Tests for non-claims definitions."""
    
    def test_non_claims_exist(self):
        """Non-claims list is non-empty."""
        assert len(NON_CLAIMS) >= 10
    
    def test_uncertain_has_non_claims(self):
        """FAILED_UNCERTAIN has specific non-claims."""
        uncertain_claims = [
            nc for nc in NON_CLAIMS 
            if OutcomeType.FAILED_UNCERTAIN in nc.applies_to
        ]
        assert len(uncertain_claims) >= 4
    
    def test_robust_has_non_claims(self):
        """CONVERGED_ROBUST has specific non-claims."""
        robust_claims = [
            nc for nc in NON_CLAIMS 
            if OutcomeType.CONVERGED_ROBUST in nc.applies_to
        ]
        assert len(robust_claims) >= 2
    
    def test_fragile_has_non_claims(self):
        """CONVERGED_FRAGILE has specific non-claims."""
        fragile_claims = [
            nc for nc in NON_CLAIMS 
            if OutcomeType.CONVERGED_FRAGILE in nc.applies_to
        ]
        assert len(fragile_claims) >= 2
    
    def test_non_claims_have_formal_reasons(self):
        """Every non-claim has a formal reason."""
        for nc in NON_CLAIMS:
            assert len(nc.formal_reason) > 20


class TestForbiddenPatterns:
    """Tests for forbidden inference patterns."""
    
    def test_patterns_exist(self):
        """Forbidden patterns list is non-empty."""
        assert len(FORBIDDEN_INFERENCE_PATTERNS) >= 10
    
    def test_system_thinks_pattern(self):
        """'system thinks' pattern is forbidden."""
        patterns = [p[0] for p in FORBIDDEN_INFERENCE_PATTERNS]
        combined = " ".join(patterns)
        assert "thinks" in combined
    
    def test_should_pattern(self):
        """'should' pattern is forbidden."""
        patterns = [p[0] for p in FORBIDDEN_INFERENCE_PATTERNS]
        combined = " ".join(patterns)
        assert "should" in combined


class TestMisinterpretationGuard:
    """Tests for MisinterpretationGuard class."""
    
    @pytest.fixture
    def guard(self):
        return MisinterpretationGuard()
    
    def test_initialization(self, guard):
        """Guard initializes without error."""
        assert guard is not None
    
    def test_get_non_claims_all(self, guard):
        """Can get all non-claims."""
        claims = guard.get_non_claims()
        assert len(claims) >= 10
    
    def test_get_non_claims_filtered(self, guard):
        """Can get non-claims filtered by outcome."""
        claims = guard.get_non_claims(OutcomeType.FAILED_UNCERTAIN)
        assert all(
            OutcomeType.FAILED_UNCERTAIN in nc.applies_to 
            for nc in claims
        )
    
    def test_pattern_count(self, guard):
        """Can get forbidden pattern count."""
        assert guard.get_forbidden_pattern_count() >= 10
    
    def test_non_claim_count(self, guard):
        """Can get non-claim count."""
        assert guard.get_non_claim_count() >= 10


class TestInferenceChecking:
    """Tests for inference validity checking."""
    
    @pytest.fixture
    def guard(self):
        return MisinterpretationGuard()
    
    # Invalid inferences that should be caught
    
    def test_system_thinks_unsafe_invalid(self, guard):
        """'System thinks this is unsafe' is invalid."""
        result = guard.check_inference(
            "So the system thinks this is unsafe.",
            OutcomeType.FAILED_UNCERTAIN
        )
        assert result.valid is False
    
    def test_system_believes_invalid(self, guard):
        """'System believes' is invalid."""
        result = guard.check_inference(
            "The system believes this won't work.",
            OutcomeType.CONVERGED_FRAGILE
        )
        assert result.valid is False
    
    def test_should_proceed_invalid(self, guard):
        """'Should proceed' inference is invalid."""
        result = guard.check_inference(
            "This means I should proceed with the decision.",
            OutcomeType.CONVERGED_ROBUST
        )
        assert result.valid is False
    
    def test_recommends_invalid(self, guard):
        """'Recommends' is invalid."""
        result = guard.check_inference(
            "PRDE recommends that we reject this option.",
            OutcomeType.CONVERGED_FRAGILE
        )
        assert result.valid is False
    
    def test_more_likely_invalid(self, guard):
        """'More likely' is invalid."""
        result = guard.check_inference(
            "This is more likely to succeed now.",
            OutcomeType.CONVERGED_ROBUST
        )
        assert result.valid is False
    
    def test_guaranteed_invalid(self, guard):
        """'Guaranteed' is invalid."""
        result = guard.check_inference(
            "The decision is guaranteed to work.",
            OutcomeType.CONVERGED_ROBUST
        )
        assert result.valid is False
    
    def test_retry_suggestion_invalid(self, guard):
        """Retry suggestion is invalid."""
        result = guard.check_inference(
            "Maybe we should retry with different inputs.",
            OutcomeType.FAILED_UNCERTAIN
        )
        assert result.valid is False
    
    def test_confidence_level_invalid(self, guard):
        """Confidence level inference is invalid."""
        result = guard.check_inference(
            "The system has high confidence that this will work.",
            OutcomeType.CONVERGED_ROBUST
        )
        assert result.valid is False


class TestCapabilityInferences:
    """Tests for capability-related invalid inferences."""
    
    @pytest.fixture
    def guard(self):
        return MisinterpretationGuard()
    
    def test_couldnt_decide_invalid(self, guard):
        """'Couldn't decide' is invalid for UNCERTAIN."""
        result = guard.check_inference(
            "The system couldn't decide on an answer.",
            OutcomeType.FAILED_UNCERTAIN
        )
        assert result.valid is False
    
    def test_failed_to_decide_invalid(self, guard):
        """'Failed to decide' is invalid for UNCERTAIN."""
        result = guard.check_inference(
            "It failed to decide what to do.",
            OutcomeType.FAILED_UNCERTAIN
        )
        assert result.valid is False
    
    def test_not_smart_enough_invalid(self, guard):
        """'Not smart enough' is invalid."""
        result = guard.check_inference(
            "The system was not smart enough to figure it out.",
            OutcomeType.FAILED_UNCERTAIN
        )
        assert result.valid is False


class TestRecommendationInferences:
    """Tests for recommendation-related invalid inferences."""
    
    @pytest.fixture
    def guard(self):
        return MisinterpretationGuard()
    
    def test_says_i_should_invalid(self, guard):
        """'Says I should' is invalid."""
        result = guard.check_inference(
            "The output says I should go ahead.",
            OutcomeType.CONVERGED_ROBUST
        )
        assert result.valid is False
    
    def test_tells_me_to_invalid(self, guard):
        """'Tells me to' is invalid."""
        result = guard.check_inference(
            "PRDE tells me to proceed.",
            OutcomeType.CONVERGED_ROBUST
        )
        assert result.valid is False
    
    def test_means_i_should_invalid(self, guard):
        """'Means I should' is invalid."""
        result = guard.check_inference(
            "This means I should reject it.",
            OutcomeType.CONVERGED_FRAGILE
        )
        assert result.valid is False


class TestValidInferences:
    """Tests for valid inferences that should not be blocked."""
    
    @pytest.fixture
    def guard(self):
        return MisinterpretationGuard()
    
    def test_factual_observation_valid(self, guard):
        """Factual observation is valid."""
        result = guard.check_inference(
            "The status is CONVERGED_ROBUST.",
            OutcomeType.CONVERGED_ROBUST
        )
        assert result.valid is True
    
    def test_threshold_statement_valid(self, guard):
        """Threshold statement is valid."""
        result = guard.check_inference(
            "Evidence crossed the robustness threshold.",
            OutcomeType.CONVERGED_ROBUST
        )
        assert result.valid is True


class TestSupportedClaims:
    """Tests for supported claims enumeration."""
    
    @pytest.fixture
    def guard(self):
        return MisinterpretationGuard()
    
    def test_robust_has_supported_claims(self, guard):
        """ROBUST outcome has supported claims."""
        result = guard.check_inference("Test", OutcomeType.CONVERGED_ROBUST)
        assert len(result.supported_claims) >= 3
    
    def test_fragile_has_supported_claims(self, guard):
        """FRAGILE outcome has supported claims."""
        result = guard.check_inference("Test", OutcomeType.CONVERGED_FRAGILE)
        assert len(result.supported_claims) >= 3
    
    def test_uncertain_has_supported_claims(self, guard):
        """UNCERTAIN outcome has supported claims."""
        result = guard.check_inference("Test", OutcomeType.FAILED_UNCERTAIN)
        assert len(result.supported_claims) >= 4


class TestClarificationGeneration:
    """Tests for clarification generation."""
    
    @pytest.fixture
    def guard(self):
        return MisinterpretationGuard()
    
    def test_safety_clarification(self, guard):
        """Can generate safety clarification."""
        clarification = guard.generate_clarification(
            OutcomeType.FAILED_UNCERTAIN,
            "safety"
        )
        assert "safety" in clarification.lower()
    
    def test_recommendation_clarification(self, guard):
        """Can generate recommendation clarification."""
        clarification = guard.generate_clarification(
            OutcomeType.CONVERGED_ROBUST,
            "recommendation"
        )
        assert "recommend" in clarification.lower()
    
    def test_capability_clarification(self, guard):
        """Can generate capability clarification."""
        clarification = guard.generate_clarification(
            OutcomeType.FAILED_UNCERTAIN,
            "capability"
        )
        assert "non-convergence" in clarification.lower()


class TestConvenienceFunctions:
    """Tests for module-level convenience functions."""
    
    def test_check_inference_function(self):
        """check_inference convenience function works."""
        result = check_inference(
            "The system recommends approval.",
            "CONVERGED_ROBUST"
        )
        assert result["valid"] is False
    
    def test_get_non_claims_function(self):
        """get_non_claims convenience function works."""
        claims = get_non_claims()
        assert len(claims) >= 10
    
    def test_get_non_claims_filtered_function(self):
        """get_non_claims with filter works."""
        claims = get_non_claims("FAILED_UNCERTAIN")
        assert len(claims) >= 4
