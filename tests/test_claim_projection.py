"""
PRDE Claim Projection Tests
Phase 7B / Test Suite 2

Tests for:
- Fidelity to formal claims
- Evidence mapping
- Limitations specification
- Forbidden language validation
"""

import pytest
from prde.claim_projection import (
    ClaimStatus,
    EvidenceType,
    EvidenceReference,
    ProjectedClaim,
    FormalClaimDefinition,
    ClaimProjector,
    MANDATORY_CLAIMS,
    project_claim,
    get_all_projected_claims
)


class TestEnums:
    """Tests for claim-related enums."""
    
    def test_claim_status_values(self):
        """ClaimStatus has TRUE and FALSE."""
        assert ClaimStatus.TRUE.value == "TRUE"
        assert ClaimStatus.FALSE.value == "FALSE"
    
    def test_evidence_types(self):
        """All evidence types defined."""
        assert EvidenceType.TEST.value == "test"
        assert EvidenceType.PROOF.value == "proof"
        assert EvidenceType.AUDIT.value == "audit"
        assert EvidenceType.INVARIANT.value == "invariant"


class TestEvidenceReference:
    """Tests for EvidenceReference."""
    
    def test_creation(self):
        """Can create evidence reference."""
        ref = EvidenceReference(EvidenceType.TEST, "test_file.py::test_func")
        assert ref.type == EvidenceType.TEST
        assert ref.reference == "test_file.py::test_func"
    
    def test_immutable(self):
        """EvidenceReference is immutable."""
        ref = EvidenceReference(EvidenceType.TEST, "test.py")
        with pytest.raises(Exception):
            ref.reference = "modified"
    
    def test_to_dict(self):
        """to_dict produces expected structure."""
        ref = EvidenceReference(EvidenceType.PROOF, "paper.md::Theorem1")
        d = ref.to_dict()
        assert d["type"] == "proof"
        assert d["reference"] == "paper.md::Theorem1"


class TestProjectedClaim:
    """Tests for ProjectedClaim dataclass."""
    
    def test_creation(self):
        """Can create projected claim."""
        claim = ProjectedClaim(
            claim_id="TEST_CLAIM",
            statement="Test statement.",
            status=ClaimStatus.TRUE,
            evidence=[EvidenceReference(EvidenceType.TEST, "test.py")],
            limitations=["Limited scope"]
        )
        assert claim.claim_id == "TEST_CLAIM"
    
    def test_to_dict_structure(self):
        """to_dict produces schema-compliant structure."""
        claim = ProjectedClaim(
            claim_id="ID",
            statement="Statement",
            status=ClaimStatus.TRUE,
            evidence=[EvidenceReference(EvidenceType.AUDIT, "audit.log")],
            limitations=["Limit 1", "Limit 2"]
        )
        d = claim.to_dict()
        
        assert "claim_id" in d
        assert "statement" in d
        assert "status" in d
        assert "evidence" in d
        assert "limitations" in d
        assert d["status"] == "TRUE"
        assert len(d["limitations"]) == 2


class TestMandatoryClaims:
    """Tests for mandatory claim definitions."""
    
    def test_four_mandatory_claims(self):
        """Exactly 4 mandatory claims defined."""
        assert len(MANDATORY_CLAIMS) == 4
    
    def test_no_coerced_robustness_defined(self):
        """NO_COERCED_ROBUSTNESS claim exists."""
        assert "NO_COERCED_ROBUSTNESS" in MANDATORY_CLAIMS
    
    def test_refusal_under_stress_defined(self):
        """REFUSAL_UNDER_STRESS claim exists."""
        assert "REFUSAL_UNDER_STRESS" in MANDATORY_CLAIMS
    
    def test_no_silent_corruption_defined(self):
        """NO_SILENT_CORRUPTION claim exists."""
        assert "NO_SILENT_CORRUPTION" in MANDATORY_CLAIMS
    
    def test_trust_requires_evidence_defined(self):
        """TRUST_REQUIRES_EVIDENCE claim exists."""
        assert "TRUST_REQUIRES_EVIDENCE" in MANDATORY_CLAIMS
    
    def test_all_claims_have_formal_statements(self):
        """Each mandatory claim has formal statement."""
        for claim_id, definition in MANDATORY_CLAIMS.items():
            assert len(definition.formal_statement) > 0
    
    def test_all_claims_have_projected_statements(self):
        """Each mandatory claim has projected statement."""
        for claim_id, definition in MANDATORY_CLAIMS.items():
            assert len(definition.projected_statement) > 0
    
    def test_all_claims_have_evidence(self):
        """Each mandatory claim has at least one evidence item."""
        for claim_id, definition in MANDATORY_CLAIMS.items():
            assert len(definition.required_evidence) >= 1
    
    def test_all_claims_have_limitations(self):
        """Each mandatory claim has at least one limitation."""
        for claim_id, definition in MANDATORY_CLAIMS.items():
            assert len(definition.scope_limitations) >= 1


class TestClaimProjector:
    """Tests for ClaimProjector class."""
    
    @pytest.fixture
    def projector(self):
        return ClaimProjector()
    
    def test_initialization(self, projector):
        """Projector initializes without error."""
        assert projector is not None
    
    def test_project_claim(self, projector):
        """Can project a claim."""
        claim = projector.project_claim("NO_COERCED_ROBUSTNESS")
        assert claim.claim_id == "NO_COERCED_ROBUSTNESS"
        assert claim.status == ClaimStatus.TRUE
    
    def test_project_unknown_claim_raises(self, projector):
        """Projecting unknown claim raises KeyError."""
        with pytest.raises(KeyError):
            projector.project_claim("NONEXISTENT_CLAIM")
    
    def test_project_all_mandatory(self, projector):
        """Can project all mandatory claims."""
        claims = projector.project_all_mandatory()
        assert len(claims) == 4
    
    def test_get_claim_ids(self, projector):
        """Can get all claim IDs."""
        ids = projector.get_claim_ids()
        assert len(ids) == 4
        assert "NO_COERCED_ROBUSTNESS" in ids
    
    def test_get_formal_statement(self, projector):
        """Can get formal statement."""
        stmt = projector.get_formal_statement("NO_SILENT_CORRUPTION")
        assert "hash_chain" in stmt
    
    def test_get_evidence_count(self, projector):
        """Can get evidence count for claim."""
        count = projector.get_evidence_count("NO_COERCED_ROBUSTNESS")
        assert count >= 3


class TestForbiddenLanguage:
    """Tests for forbidden language validation."""
    
    @pytest.fixture
    def projector(self):
        return ClaimProjector()
    
    def test_forbidden_language_defined(self, projector):
        """Forbidden language list exists."""
        forbidden = projector.get_forbidden_language()
        assert len(forbidden) > 10
    
    def test_guarantee_forbidden(self, projector):
        """'guarantee' is forbidden."""
        assert "guarantee" in projector.get_forbidden_language()
    
    def test_perfect_forbidden(self, projector):
        """'perfect' is forbidden."""
        assert "perfect" in projector.get_forbidden_language()
    
    def test_absolute_forbidden(self, projector):
        """'absolute' is forbidden."""
        assert "absolute" in projector.get_forbidden_language()
    
    def test_claims_pass_validation(self, projector):
        """All projected statements pass validation."""
        assert projector.validate_no_forbidden_language() is True


class TestEvidenceVerification:
    """Tests for evidence reference verification."""
    
    @pytest.fixture
    def projector(self):
        return ClaimProjector()
    
    def test_verify_evidence_references(self, projector):
        """Evidence references are properly formatted."""
        results = projector.verify_evidence_references()
        for claim_id, valid in results.items():
            assert valid is True


class TestClaimHashing:
    """Tests for claim integrity hashing."""
    
    @pytest.fixture
    def projector(self):
        return ClaimProjector()
    
    def test_generate_claim_hash(self, projector):
        """Can generate hash for claim."""
        hash1 = projector.generate_claim_hash("NO_COERCED_ROBUSTNESS")
        assert len(hash1) == 16
    
    def test_hash_deterministic(self, projector):
        """Same claim produces same hash."""
        hash1 = projector.generate_claim_hash("NO_SILENT_CORRUPTION")
        hash2 = projector.generate_claim_hash("NO_SILENT_CORRUPTION")
        assert hash1 == hash2
    
    def test_different_claims_different_hashes(self, projector):
        """Different claims produce different hashes."""
        hash1 = projector.generate_claim_hash("NO_COERCED_ROBUSTNESS")
        hash2 = projector.generate_claim_hash("NO_SILENT_CORRUPTION")
        assert hash1 != hash2


class TestConvenienceFunctions:
    """Tests for module-level functions."""
    
    def test_project_claim_function(self):
        """project_claim convenience function works."""
        result = project_claim("TRUST_REQUIRES_EVIDENCE")
        assert result["claim_id"] == "TRUST_REQUIRES_EVIDENCE"
        assert "evidence" in result
    
    def test_get_all_projected_claims_function(self):
        """get_all_projected_claims returns all 4 claims."""
        claims = get_all_projected_claims()
        assert len(claims) == 4
        assert all("claim_id" in c for c in claims)
