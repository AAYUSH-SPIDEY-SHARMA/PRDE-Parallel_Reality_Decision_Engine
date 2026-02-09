"""
PRDE Claim Sealer Tests
Phase 7C / Test Suite 4

Tests for:
- Hash stability
- No mutation after sealing
- Rejection of untested claims
"""

import pytest
from prde.claim_sealer import (
    ClaimSealer,
    SealedClaim,
    SealStatus,
    ClaimSealResult,
    seal_claim,
    seal_all_claims,
    export_sealed_claims
)
from prde.claim_immunity import ImmunityLevel


class TestSealStatusEnum:
    """Tests for SealStatus enum."""
    
    def test_sealed_status_exists(self):
        """SEALED status exists."""
        assert SealStatus.SEALED.value == "SEALED"
    
    def test_rejected_status_exists(self):
        """REJECTED status exists."""
        assert SealStatus.REJECTED.value == "REJECTED"
    
    def test_pending_status_exists(self):
        """PENDING status exists."""
        assert SealStatus.PENDING.value == "PENDING"


class TestClaimSealer:
    """Tests for ClaimSealer class."""
    
    @pytest.fixture
    def sealer(self):
        return ClaimSealer()
    
    def test_initialization(self, sealer):
        """Sealer initializes without error."""
        assert sealer is not None
    
    def test_seal_known_claim(self, sealer):
        """Can seal a known claim."""
        result = sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        assert result.sealed is True
        assert result.sealed_claim is not None
    
    def test_reject_unknown_claim(self, sealer):
        """Unknown claim is rejected."""
        result = sealer.seal_claim("UNKNOWN_CLAIM")
        assert result.sealed is False
        assert "Unknown claim" in result.reason
    
    def test_seal_all_claims(self, sealer):
        """Can seal all claims."""
        results = sealer.seal_all_claims()
        assert len(results) == 4
        assert all(r.sealed for r in results.values())


class TestSealedClaim:
    """Tests for SealedClaim dataclass."""
    
    @pytest.fixture
    def sealer(self):
        return ClaimSealer()
    
    def test_sealed_claim_has_hash(self, sealer):
        """Sealed claim has hash."""
        result = sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        assert result.sealed_claim.claim_hash.startswith("sha256:")
    
    def test_sealed_claim_has_status(self, sealer):
        """Sealed claim has SEALED status."""
        result = sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        assert result.sealed_claim.status == SealStatus.SEALED
    
    def test_sealed_claim_has_immunity_level(self, sealer):
        """Sealed claim has immunity level."""
        result = sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        assert result.sealed_claim.immunity_level in ["STRONG", "CONDITIONAL"]
    
    def test_sealed_claim_has_limitations(self, sealer):
        """Sealed claim has limitations."""
        result = sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        assert len(result.sealed_claim.limitations) >= 1


class TestHashStability:
    """Tests for hash stability."""
    
    @pytest.fixture
    def sealer(self):
        return ClaimSealer()
    
    def test_hash_deterministic(self, sealer):
        """Same claim produces same hash."""
        result1 = sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        hash1 = result1.sealed_claim.claim_hash
        
        # Create new sealer
        sealer2 = ClaimSealer()
        result2 = sealer2.seal_claim("NO_COERCED_ROBUSTNESS")
        hash2 = result2.sealed_claim.claim_hash
        
        assert hash1 == hash2
    
    def test_hash_verification_passes(self, sealer):
        """Hash verification passes on valid sealed claim."""
        result = sealer.seal_claim("REFUSAL_UNDER_STRESS")
        assert result.sealed_claim.verify_hash() is True
    
    def test_verify_all_hashes(self, sealer):
        """All sealed claims pass hash verification."""
        sealer.seal_all_claims()
        verification = sealer.verify_all_hashes()
        assert all(verification.values())


class TestNoMutationAfterSealing:
    """Tests for immutability after sealing."""
    
    @pytest.fixture
    def sealer(self):
        return ClaimSealer()
    
    def test_modification_blocked(self, sealer):
        """Modification is blocked after sealing."""
        sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        assert sealer.is_modification_blocked("NO_COERCED_ROBUSTNESS") is True
    
    def test_reseal_returns_existing(self, sealer):
        """Re-sealing returns existing sealed claim."""
        result1 = sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        result2 = sealer.seal_claim("NO_COERCED_ROBUSTNESS")
        
        assert result2.reason == "Already sealed"
        assert result1.sealed_claim.claim_hash == result2.sealed_claim.claim_hash


class TestRejectionOfUntestedClaims:
    """Tests for rejection of untested claims."""
    
    @pytest.fixture
    def sealer(self):
        return ClaimSealer()
    
    def test_unknown_claim_rejected(self, sealer):
        """Unknown claim is rejected."""
        assert sealer.reject_untested_claim("RANDOM_CLAIM") is True
    
    def test_known_claim_not_rejected(self, sealer):
        """Known claim is not rejected."""
        assert sealer.reject_untested_claim("NO_COERCED_ROBUSTNESS") is False
    
    def test_hypothetical_claim_rejected(self, sealer):
        """Hypothetical untested claim is rejected."""
        assert sealer.reject_untested_claim("PERFECT_SAFETY") is True
        assert sealer.reject_untested_claim("ZERO_FALSE_POSITIVES") is True


class TestSealSummary:
    """Tests for seal summary."""
    
    @pytest.fixture
    def sealer(self):
        return ClaimSealer()
    
    def test_summary_structure(self, sealer):
        """Summary has expected structure."""
        summary = sealer.get_seal_summary()
        assert "total_claims" in summary
        assert "sealed" in summary
        assert "rejected" in summary
        assert "all_sealed" in summary
    
    def test_summary_counts(self, sealer):
        """Summary counts are correct."""
        summary = sealer.get_seal_summary()
        assert summary["total_claims"] == 4
        assert summary["sealed"] == 4
        assert summary["rejected"] == 0
        assert summary["all_sealed"] is True


class TestExport:
    """Tests for sealed claims export."""
    
    @pytest.fixture
    def sealer(self):
        return ClaimSealer()
    
    def test_export_structure(self, sealer):
        """Export has expected structure."""
        export = sealer.export_sealed_claims()
        assert "version" in export
        assert "sealed_at" in export
        assert "claim_count" in export
        assert "claims" in export
        assert "hashes_valid" in export
    
    def test_export_all_claims_present(self, sealer):
        """Export contains all sealed claims."""
        export = sealer.export_sealed_claims()
        assert export["claim_count"] == 4
        assert len(export["claims"]) == 4
    
    def test_export_hashes_valid(self, sealer):
        """Exported claims have valid hashes."""
        export = sealer.export_sealed_claims()
        assert export["hashes_valid"] is True


class TestConvenienceFunctions:
    """Tests for module-level convenience functions."""
    
    def test_seal_claim_function(self):
        """seal_claim convenience function works."""
        result = seal_claim("NO_COERCED_ROBUSTNESS")
        assert result["sealed"] is True
    
    def test_seal_all_claims_function(self):
        """seal_all_claims convenience function works."""
        result = seal_all_claims()
        assert result["all_sealed"] is True
    
    def test_export_sealed_claims_function(self):
        """export_sealed_claims convenience function works."""
        result = export_sealed_claims()
        assert result["claim_count"] == 4
