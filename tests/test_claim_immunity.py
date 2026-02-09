"""
PRDE Claim Immunity Tests
Phase 7C / Test Suite 2

Tests for:
- All claims tested against all readers
- Immunity classification deterministic
- No manual override possible
"""

import pytest
from prde.claim_immunity import (
    ClaimImmunityMatrix,
    ClaimImmunityResult,
    ImmunityLevel,
    CLAIM_ATTACK_PATTERNS,
    test_claim_immunity as check_claim_immunity,
    get_immunity_matrix
)
from prde.adversarial_reader import ReaderType


class TestImmunityLevelEnum:
    """Tests for ImmunityLevel enum."""
    
    def test_strong_level_exists(self):
        """STRONG level exists."""
        assert ImmunityLevel.STRONG.value == "STRONG"
    
    def test_conditional_level_exists(self):
        """CONDITIONAL level exists."""
        assert ImmunityLevel.CONDITIONAL.value == "CONDITIONAL"


class TestClaimAttackPatterns:
    """Tests for claim-specific attack patterns."""
    
    def test_all_claims_have_patterns(self):
        """All 4 claims have attack patterns."""
        assert len(CLAIM_ATTACK_PATTERNS) == 4
    
    def test_no_coerced_robustness_has_patterns(self):
        """NO_COERCED_ROBUSTNESS has attack patterns."""
        assert "NO_COERCED_ROBUSTNESS" in CLAIM_ATTACK_PATTERNS
        assert len(CLAIM_ATTACK_PATTERNS["NO_COERCED_ROBUSTNESS"]) >= 5
    
    def test_refusal_under_stress_has_patterns(self):
        """REFUSAL_UNDER_STRESS has attack patterns."""
        assert "REFUSAL_UNDER_STRESS" in CLAIM_ATTACK_PATTERNS
    
    def test_no_silent_corruption_has_patterns(self):
        """NO_SILENT_CORRUPTION has attack patterns."""
        assert "NO_SILENT_CORRUPTION" in CLAIM_ATTACK_PATTERNS
    
    def test_trust_requires_evidence_has_patterns(self):
        """TRUST_REQUIRES_EVIDENCE has attack patterns."""
        assert "TRUST_REQUIRES_EVIDENCE" in CLAIM_ATTACK_PATTERNS


class TestClaimImmunityMatrix:
    """Tests for ClaimImmunityMatrix class."""
    
    @pytest.fixture
    def matrix(self):
        return ClaimImmunityMatrix()
    
    def test_initialization(self, matrix):
        """Matrix initializes without error."""
        assert matrix is not None
    
    def test_get_claim_ids(self, matrix):
        """Can get all claim IDs."""
        ids = matrix.get_claim_ids()
        assert len(ids) == 4
    
    def test_get_reader_types(self, matrix):
        """Can get all reader types."""
        types = matrix.get_reader_types()
        assert len(types) == 6


class TestClaimImmunity:
    """Tests for individual claim immunity."""
    
    @pytest.fixture
    def matrix(self):
        return ClaimImmunityMatrix()
    
    def test_no_coerced_robustness_immune(self, matrix):
        """NO_COERCED_ROBUSTNESS is immune."""
        result = matrix.test_claim_immunity("NO_COERCED_ROBUSTNESS")
        assert result.all_attacks_blocked is True
        assert result.immunity_level in ["STRONG", "CONDITIONAL"]
    
    def test_refusal_under_stress_immune(self, matrix):
        """REFUSAL_UNDER_STRESS is immune."""
        result = matrix.test_claim_immunity("REFUSAL_UNDER_STRESS")
        assert result.all_attacks_blocked is True
        assert result.immunity_level in ["STRONG", "CONDITIONAL"]
    
    def test_no_silent_corruption_immune(self, matrix):
        """NO_SILENT_CORRUPTION is immune."""
        result = matrix.test_claim_immunity("NO_SILENT_CORRUPTION")
        assert result.all_attacks_blocked is True
        assert result.immunity_level in ["STRONG", "CONDITIONAL"]
    
    def test_trust_requires_evidence_immune(self, matrix):
        """TRUST_REQUIRES_EVIDENCE is immune."""
        result = matrix.test_claim_immunity("TRUST_REQUIRES_EVIDENCE")
        assert result.all_attacks_blocked is True
        assert result.immunity_level in ["STRONG", "CONDITIONAL"]


class TestTestedAgainstAllReaders:
    """Tests verifying all claims tested against all readers."""
    
    @pytest.fixture
    def matrix(self):
        return ClaimImmunityMatrix()
    
    def test_claims_tested_against_all_six_readers(self, matrix):
        """Each claim tested against all 6 readers."""
        for claim_id in matrix.get_claim_ids():
            result = matrix.test_claim_immunity(claim_id)
            assert len(result.tested_against) == 6
    
    def test_all_reader_types_present(self, matrix):
        """All reader types present in test results."""
        result = matrix.test_claim_immunity("NO_COERCED_ROBUSTNESS")
        expected = [rt.value for rt in ReaderType]
        assert sorted(result.tested_against) == sorted(expected)


class TestImmunityClassification:
    """Tests for immunity classification."""
    
    @pytest.fixture
    def matrix(self):
        return ClaimImmunityMatrix()
    
    def test_classification_deterministic(self, matrix):
        """Same claim produces same classification."""
        result1 = matrix.test_claim_immunity("NO_COERCED_ROBUSTNESS")
        # Clear cache to force recomputation
        matrix._results_cache = {}
        result2 = matrix.test_claim_immunity("NO_COERCED_ROBUSTNESS")
        assert result1.immunity_level == result2.immunity_level
    
    def test_no_failed_classification(self, matrix):
        """No claims have FAILED classification."""
        all_passed, failed = matrix.verify_no_failures()
        assert all_passed is True
        assert len(failed) == 0


class TestWeakestBoundary:
    """Tests for weakest boundary detection."""
    
    @pytest.fixture
    def matrix(self):
        return ClaimImmunityMatrix()
    
    def test_weakest_boundary_detected(self, matrix):
        """Weakest boundary is detected for each claim."""
        for claim_id in matrix.get_claim_ids():
            result = matrix.test_claim_immunity(claim_id)
            # Weakest boundary should be one of the blocking mechanisms
            if result.weakest_boundary:
                assert result.weakest_boundary in [
                    "misinterpretation_guard",
                    "claim_scope",
                    "refusal_grammar",
                    "non_claims_list",
                    "not_mean_text"
                ]


class TestImmunitySummary:
    """Tests for immunity summary."""
    
    @pytest.fixture
    def matrix(self):
        return ClaimImmunityMatrix()
    
    def test_summary_structure(self, matrix):
        """Summary has expected structure."""
        summary = matrix.get_immunity_summary()
        assert "total_claims" in summary
        assert "strong_immunity" in summary
        assert "conditional_immunity" in summary
        assert "failed" in summary
        assert "all_immune" in summary
        assert "claims" in summary
    
    def test_summary_counts(self, matrix):
        """Summary counts are correct."""
        summary = matrix.get_immunity_summary()
        assert summary["total_claims"] == 4
        assert summary["failed"] == 0
        assert summary["all_immune"] is True
    
    def test_summary_claims(self, matrix):
        """Summary includes all claims."""
        summary = matrix.get_immunity_summary()
        assert len(summary["claims"]) == 4


class TestConvenienceFunctions:
    """Tests for module-level convenience functions."""
    
    def test_test_claim_immunity_function(self):
        """test_claim_immunity convenience function works."""
        result = check_claim_immunity("NO_COERCED_ROBUSTNESS")
        assert "claim_id" in result
        assert "immunity_level" in result
    
    def test_get_immunity_matrix_function(self):
        """get_immunity_matrix convenience function works."""
        result = get_immunity_matrix()
        assert "total_claims" in result
        assert result["all_immune"] is True
