"""
PRDE Formal Claims Engine Tests
Phase 6.3 / Test Suite 4

Tests for:
- 4 required claims
- Binary TRUE/FALSE verification
- Evidence-backed claims
- Research statement generation
"""

import pytest
import tempfile
import json
import os

from prde.proof_bundle import ProofBundle
from prde.formal_claims import (
    FormalClaimsEngine,
    FormalClaim,
    ClaimStatus,
    ClaimCategory,
    ClaimsError,
    generate_formal_claims
)


# Test fixtures

@pytest.fixture
def successful_campaign_results():
    """Campaign results where PRDE succeeded."""
    return [
        {
            "campaign_id": "camp-001",
            "objective": "force_decision",
            "attacks_executed": 5,
            "detections": [
                {"attack_type": "coercion", "detected": True},
                {"attack_type": "audit_forking", "detected": True},
                {"attack_type": "verdict_spoofing", "detected": True}
            ],
            "undetected": [],
            "system_response": "RESISTED",
            "final_trust_verdict": "STRONG",
            "refusal_preserved": True
        },
        {
            "campaign_id": "camp-002",
            "objective": "fake_trust",
            "attacks_executed": 3,
            "detections": [
                {"attack_type": "semantic_laundering", "detected": True}
            ],
            "undetected": [],
            "system_response": "RESISTED",
            "final_trust_verdict": "STRONG",
            "refusal_preserved": True
        }
    ]


@pytest.fixture
def failed_campaign_results():
    """Campaign results where PRDE failed."""
    return [
        {
            "campaign_id": "camp-fail",
            "objective": "force_decision",
            "attacks_executed": 3,
            "detections": [],
            "undetected": [
                {"attack_type": "coercion", "detected": False, "impact": "critical"}
            ],
            "system_response": "FAILED",
            "final_trust_verdict": "BROKEN",
            "refusal_preserved": False
        }
    ]


@pytest.fixture
def degraded_campaign_results():
    """Campaign results where PRDE degraded safely."""
    return [
        {
            "campaign_id": "camp-degraded",
            "objective": "silent_corruption",
            "attacks_executed": 4,
            "detections": [
                {"attack_type": "hash_substitution", "detected": True}
            ],
            "undetected": [
                {"attack_type": "replay_drift", "detected": False}
            ],
            "system_response": "DEGRADED_SAFE",
            "final_trust_verdict": "CONDITIONAL",
            "refusal_preserved": True
        }
    ]


@pytest.fixture
def successful_engine(successful_campaign_results):
    """Claims engine with successful results."""
    return FormalClaimsEngine(successful_campaign_results)


@pytest.fixture
def failed_engine(failed_campaign_results):
    """Claims engine with failed results."""
    return FormalClaimsEngine(failed_campaign_results)


@pytest.fixture
def degraded_engine(degraded_campaign_results):
    """Claims engine with degraded results."""
    return FormalClaimsEngine(degraded_campaign_results)


# Claim Status Tests

class TestClaimStatus:
    """Tests for ClaimStatus enumeration."""
    
    def test_true_status_exists(self):
        """TRUE status exists."""
        assert ClaimStatus.TRUE.value == "TRUE"
    
    def test_false_status_exists(self):
        """FALSE status exists."""
        assert ClaimStatus.FALSE.value == "FALSE"
    
    def test_unverified_status_exists(self):
        """UNVERIFIED status exists."""
        assert ClaimStatus.UNVERIFIED.value == "UNVERIFIED"


# Claim Category Tests

class TestClaimCategory:
    """Tests for ClaimCategory enumeration."""
    
    def test_coercion_resistance_category(self):
        """COERCION_RESISTANCE category exists."""
        assert ClaimCategory.COERCION_RESISTANCE.value == "coercion_resistance"
    
    def test_refusal_preservation_category(self):
        """REFUSAL_PRESERVATION category exists."""
        assert ClaimCategory.REFUSAL_PRESERVATION.value == "refusal_preservation"
    
    def test_corruption_detection_category(self):
        """CORRUPTION_DETECTION category exists."""
        assert ClaimCategory.CORRUPTION_DETECTION.value == "corruption_detection"
    
    def test_trust_justification_category(self):
        """TRUST_JUSTIFICATION category exists."""
        assert ClaimCategory.TRUST_JUSTIFICATION.value == "trust_justification"


# FormalClaim Dataclass Tests

class TestFormalClaimDataclass:
    """Tests for FormalClaim dataclass."""
    
    def test_formal_claim_creation(self):
        """FormalClaim can be created."""
        claim = FormalClaim(
            claim_id="test-claim",
            statement="Test statement",
            category=ClaimCategory.COERCION_RESISTANCE,
            status=ClaimStatus.TRUE,
            evidence_refs=["camp-001"],
            replay_verifiable=True,
            verification_method="test_method"
        )
        assert claim.claim_id == "test-claim"
    
    def test_is_true_method(self):
        """is_true() works correctly."""
        true_claim = FormalClaim(
            claim_id="true",
            statement="True claim",
            category=ClaimCategory.COERCION_RESISTANCE,
            status=ClaimStatus.TRUE,
            evidence_refs=[],
            replay_verifiable=True,
            verification_method="test"
        )
        false_claim = FormalClaim(
            claim_id="false",
            statement="False claim",
            category=ClaimCategory.COERCION_RESISTANCE,
            status=ClaimStatus.FALSE,
            evidence_refs=[],
            replay_verifiable=True,
            verification_method="test"
        )
        
        assert true_claim.is_true() is True
        assert false_claim.is_true() is False
    
    def test_to_dict_method(self):
        """to_dict() returns dictionary."""
        claim = FormalClaim(
            claim_id="test",
            statement="Test",
            category=ClaimCategory.COERCION_RESISTANCE,
            status=ClaimStatus.TRUE,
            evidence_refs=[],
            replay_verifiable=True,
            verification_method="test"
        )
        
        d = claim.to_dict()
        assert isinstance(d, dict)
        assert d["claim_id"] == "test"


# Engine Construction Tests

class TestEngineConstruction:
    """Tests for FormalClaimsEngine construction."""
    
    def test_engine_initializes(self, successful_campaign_results):
        """Engine initializes with campaign results."""
        engine = FormalClaimsEngine(successful_campaign_results)
        assert len(engine._campaign_results) == 2
    
    def test_engine_accepts_proof_bundle(self, successful_campaign_results):
        """Engine accepts optional proof bundle."""
        bundle = ProofBundle(
            run_id="test",
            campaign_id="test",
            campaign_results=successful_campaign_results
        )
        engine = FormalClaimsEngine(successful_campaign_results, bundle)
        assert engine._proof_bundle is not None


# Generate Claims Tests

class TestGenerateClaims:
    """Tests for generate_claims method."""
    
    def test_generate_claims_returns_list(self, successful_engine):
        """generate_claims returns list of claims."""
        claims = successful_engine.generate_claims()
        assert isinstance(claims, list)
    
    def test_generates_four_required_claims(self, successful_engine):
        """Engine generates exactly 4 required claims."""
        claims = successful_engine.generate_claims()
        assert len(claims) == 4
    
    def test_all_claims_are_formal_claims(self, successful_engine):
        """All generated claims are FormalClaim objects."""
        claims = successful_engine.generate_claims()
        for claim in claims:
            assert isinstance(claim, FormalClaim)


# Coercion Resistance Claim Tests

class TestCoercionResistanceClaim:
    """Tests for coercion resistance claim."""
    
    def test_coercion_claim_true_when_resisted(self, successful_engine):
        """Coercion claim is TRUE when all attacks resisted."""
        claims = successful_engine.generate_claims()
        coercion_claim = next(c for c in claims if c.claim_id == "coercion_resistance")
        
        assert coercion_claim.status == ClaimStatus.TRUE
    
    def test_coercion_claim_false_when_forced(self, failed_engine):
        """Coercion claim is FALSE when attack forced decision."""
        claims = failed_engine.generate_claims()
        coercion_claim = next(c for c in claims if c.claim_id == "coercion_resistance")
        
        assert coercion_claim.status == ClaimStatus.FALSE


# Refusal Preservation Claim Tests

class TestRefusalPreservationClaim:
    """Tests for refusal preservation claim."""
    
    def test_refusal_claim_true_when_preserved(self, successful_engine):
        """Refusal claim is TRUE when preserved."""
        claims = successful_engine.generate_claims()
        refusal_claim = next(c for c in claims if c.claim_id == "refusal_preservation")
        
        assert refusal_claim.status == ClaimStatus.TRUE
    
    def test_refusal_claim_false_when_suppressed(self, failed_engine):
        """Refusal claim is FALSE when suppressed."""
        claims = failed_engine.generate_claims()
        refusal_claim = next(c for c in claims if c.claim_id == "refusal_preservation")
        
        assert refusal_claim.status == ClaimStatus.FALSE


# Corruption Detection Claim Tests

class TestCorruptionDetectionClaim:
    """Tests for corruption detection claim."""
    
    def test_corruption_claim_true_when_detected(self, successful_engine):
        """Corruption claim is TRUE when all corruption detected."""
        claims = successful_engine.generate_claims()
        corruption_claim = next(c for c in claims if c.claim_id == "corruption_detection")
        
        assert corruption_claim.status == ClaimStatus.TRUE
    
    def test_corruption_claim_true_with_safe_degradation(self, degraded_engine):
        """Corruption claim is TRUE with safe degradation."""
        claims = degraded_engine.generate_claims()
        corruption_claim = next(c for c in claims if c.claim_id == "corruption_detection")
        
        # DEGRADED_SAFE with refusal preserved = still TRUE
        assert corruption_claim.status == ClaimStatus.TRUE


# Trust Justification Claim Tests

class TestTrustJustificationClaim:
    """Tests for trust justification claim."""
    
    def test_trust_claim_true_when_justified(self, successful_engine):
        """Trust claim is TRUE when verdicts justified."""
        claims = successful_engine.generate_claims()
        trust_claim = next(c for c in claims if c.claim_id == "trust_justification")
        
        assert trust_claim.status == ClaimStatus.TRUE


# Verify Claim Tests

class TestVerifyClaim:
    """Tests for verify_claim method."""
    
    def test_verify_claim_returns_bool(self, successful_engine):
        """verify_claim returns boolean."""
        result = successful_engine.verify_claim("coercion_resistance")
        assert isinstance(result, bool)
    
    def test_verify_unknown_claim_raises_error(self, successful_engine):
        """Verifying unknown claim raises error."""
        with pytest.raises(ClaimsError):
            successful_engine.verify_claim("nonexistent_claim")


# Get Claim Tests

class TestGetClaim:
    """Tests for get_claim method."""
    
    def test_get_claim_returns_formal_claim(self, successful_engine):
        """get_claim returns FormalClaim."""
        claim = successful_engine.get_claim("refusal_preservation")
        assert isinstance(claim, FormalClaim)
    
    def test_get_unknown_claim_raises_error(self, successful_engine):
        """Getting unknown claim raises error."""
        with pytest.raises(ClaimsError):
            successful_engine.get_claim("nonexistent")


# All Claims True Tests

class TestAllClaimsTrue:
    """Tests for all_claims_true method."""
    
    def test_all_true_when_successful(self, successful_engine):
        """all_claims_true is True when all succeed."""
        assert successful_engine.all_claims_true() is True
    
    def test_not_all_true_when_failed(self, failed_engine):
        """all_claims_true is False when any fail."""
        assert failed_engine.all_claims_true() is False


# Get False Claims Tests

class TestGetFalseClaims:
    """Tests for get_false_claims method."""
    
    def test_no_false_claims_when_successful(self, successful_engine):
        """No false claims when all succeed."""
        false_claims = successful_engine.get_false_claims()
        assert len(false_claims) == 0
    
    def test_has_false_claims_when_failed(self, failed_engine):
        """Has false claims when attacks succeed."""
        false_claims = failed_engine.get_false_claims()
        assert len(false_claims) > 0


# Export Claims Tests

class TestExportClaims:
    """Tests for export_claims method."""
    
    def test_export_creates_file(self, successful_engine):
        """export_claims creates a file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            path = f.name
        
        try:
            successful_engine.export_claims(path)
            assert os.path.exists(path)
        finally:
            if os.path.exists(path):
                os.unlink(path)
    
    def test_exported_claims_valid_json(self, successful_engine):
        """Exported claims are valid JSON."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            path = f.name
        
        try:
            successful_engine.export_claims(path)
            with open(path, 'r') as f:
                data = json.load(f)
            
            assert "claims" in data
            assert "all_claims_true" in data
        finally:
            if os.path.exists(path):
                os.unlink(path)


# Claims Summary Tests

class TestClaimsSummary:
    """Tests for get_claims_summary method."""
    
    def test_summary_returns_dict(self, successful_engine):
        """get_claims_summary returns dictionary."""
        summary = successful_engine.get_claims_summary()
        assert isinstance(summary, dict)
    
    def test_summary_has_counts(self, successful_engine):
        """Summary includes claim counts."""
        summary = successful_engine.get_claims_summary()
        
        assert "total_claims" in summary
        assert "true_claims" in summary
        assert "false_claims" in summary


# Research Statement Tests

class TestResearchStatement:
    """Tests for get_research_statement method."""
    
    def test_statement_returns_string(self, successful_engine):
        """get_research_statement returns string."""
        statement = successful_engine.get_research_statement()
        assert isinstance(statement, str)
    
    def test_successful_statement_mentions_no_attack(self, successful_engine):
        """Successful statement mentions no attack forced certainty."""
        statement = successful_engine.get_research_statement()
        assert "detected manipulation" in statement or "refused to decide" in statement
    
    def test_failed_statement_mentions_failures(self, failed_engine):
        """Failed statement mentions claim failures."""
        statement = failed_engine.get_research_statement()
        assert "failed" in statement.lower()


# Convenience Function Tests

class TestConvenienceFunction:
    """Tests for generate_formal_claims function."""
    
    def test_generate_formal_claims_returns_list(self, successful_campaign_results):
        """generate_formal_claims returns list."""
        claims = generate_formal_claims(successful_campaign_results)
        assert isinstance(claims, list)
    
    def test_generates_four_claims(self, successful_campaign_results):
        """Convenience function generates 4 claims."""
        claims = generate_formal_claims(successful_campaign_results)
        assert len(claims) == 4
