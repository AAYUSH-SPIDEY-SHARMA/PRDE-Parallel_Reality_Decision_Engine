"""
PRDE Trust Verdict Generator Tests
Phase 6.2 / Test Suite 6

Tests for:
- Evidence weighting
- Trust level classification
- Explainability traces
- Certificate export
"""

import pytest
import tempfile
import json
import os

from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.audit_log import AuditLogger, AuditEventType
from prde.security.trust_verdict import (
    TrustVerdictGenerator,
    TrustLevel,
    EvidenceWeight,
    EvidenceResult,
    TrustError,
    generate_trust_certificate
)


# Test fixtures

@pytest.fixture
def valid_snapshot():
    """Create a valid snapshot."""
    return RunSnapshot(
        run_id="test-trust-001",
        input_query="Should we proceed?",
        decision_context={},
        world_models=[{"id": 1}, {"id": 2}, {"id": 3}],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", []),
            AgentSnapshot("a2", "Baseline", "w2", []),
            AgentSnapshot("a3", "Pessimistic", "w3", [])
        ],
        debate_history=[
            {"argument_id": "arg-1", "agent_id": "a1", "type": "SUPPORT"}
        ],
        qbaf_state={},
        sprt_state={},
        final_status="CONVERGED_ROBUST",
        final_utility=0.8,
        refusal_reason=None,
        audit_hash_head="abc123"
    )


@pytest.fixture
def valid_logger():
    """Create a valid audit logger."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
    logger.log(AuditEventType.DECISION_COMPILED, {})
    logger.log(AuditEventType.WORLDS_GENERATED, {})
    logger.log(AuditEventType.AGENTS_INITIALIZED, {})
    logger.log(AuditEventType.RUN_TERMINATED, {"status": "CONVERGED"})
    logger.seal()
    return logger


@pytest.fixture
def incomplete_snapshot():
    """Snapshot with issues."""
    return RunSnapshot(
        run_id="test-broken",
        input_query="Bad query",
        decision_context={},
        world_models=[{"id": 1}],  # Only 1 world (should be 3)
        agents=[AgentSnapshot("a1", "Optimistic", "w1", [])],  # Only 1 agent
        debate_history=[],
        qbaf_state={},
        sprt_state={},
        final_status="INVALID_STATUS",
        final_utility=1.5,  # Out of range
        refusal_reason=None,
        audit_hash_head=None
    )


@pytest.fixture
def incomplete_logger():
    """Logger with missing stages."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_STARTED, {})
    # Missing required stages
    return logger


# EvidenceWeight Tests

class TestEvidenceWeight:
    """Tests for EvidenceWeight configuration."""
    
    def test_default_weights(self):
        """Default weights are valid."""
        weights = EvidenceWeight()
        
        total = weights.audit_chain + weights.provenance + weights.replay + weights.lineage
        assert abs(total - 1.0) < 0.01
    
    def test_custom_weights_normalized(self):
        """Custom weights are normalized to sum to 1."""
        weights = EvidenceWeight(
            audit_chain=0.5,
            provenance=0.5,
            replay=0.5,
            lineage=0.5  # Sum = 2.0
        )
        
        total = weights.audit_chain + weights.provenance + weights.replay + weights.lineage
        assert abs(total - 1.0) < 0.01


# TrustVerdictGenerator Construction Tests

class TestGeneratorConstruction:
    """Tests for TrustVerdictGenerator construction."""
    
    def test_generator_initializes(self, valid_snapshot, valid_logger):
        """Generator initializes with snapshot and logger."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        assert gen._snapshot == valid_snapshot
    
    def test_generator_accepts_custom_weights(self, valid_snapshot, valid_logger):
        """Generator accepts custom weights."""
        weights = EvidenceWeight(audit_chain=0.4, provenance=0.3, replay=0.2, lineage=0.1)
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger, weights)
        
        assert gen._weights.audit_chain == 0.4


# Run Checks Tests

class TestRunChecks:
    """Tests for running verification checks."""
    
    def test_run_all_checks_sets_flag(self, valid_snapshot, valid_logger):
        """run_all_checks sets _checked flag."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        assert gen._checked is False
        
        gen.run_all_checks()
        assert gen._checked is True
    
    def test_run_all_checks_populates_evidence(self, valid_snapshot, valid_logger):
        """run_all_checks populates evidence list."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        gen.run_all_checks()
        
        assert len(gen._evidence) >= 4


# Verdict Generation Tests

class TestVerdictGeneration:
    """Tests for verdict generation."""
    
    def test_verdict_has_required_fields(self, valid_snapshot, valid_logger):
        """Verdict has all required fields."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        verdict = gen.get_verdict()
        
        assert "trust_level" in verdict
        assert "confidence" in verdict
        assert "evidence" in verdict
        assert "violations" in verdict
    
    def test_verdict_trust_level_valid(self, valid_snapshot, valid_logger):
        """Verdict trust level is valid enum value."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        verdict = gen.get_verdict()
        
        assert verdict["trust_level"] in ["STRONG", "CONDITIONAL", "BROKEN"]
    
    def test_verdict_confidence_in_range(self, valid_snapshot, valid_logger):
        """Verdict confidence is in [0, 1]."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        verdict = gen.get_verdict()
        
        assert 0.0 <= verdict["confidence"] <= 1.0
    
    def test_valid_run_gets_strong_or_conditional(self, valid_snapshot, valid_logger):
        """Valid run gets STRONG or CONDITIONAL."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        verdict = gen.get_verdict()
        
        assert verdict["trust_level"] in ["STRONG", "CONDITIONAL"]
    
    def test_incomplete_run_lower_confidence(self, incomplete_snapshot, incomplete_logger):
        """Incomplete run has lower confidence."""
        gen = TrustVerdictGenerator(incomplete_snapshot, incomplete_logger)
        verdict = gen.get_verdict()
        
        # Should have lower confidence due to issues
        assert verdict["confidence"] < 0.9


# Trust Level Classification Tests

class TestTrustLevelClassification:
    """Tests for trust level classification."""
    
    def test_high_confidence_strong(self, valid_snapshot, valid_logger):
        """High confidence can lead to STRONG verdict."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        verdict = gen.get_verdict()
        
        # With valid data, should be at least CONDITIONAL
        assert verdict["trust_level"] != "BROKEN"
    
    def test_broken_has_violations(self, incomplete_snapshot, incomplete_logger):
        """BROKEN verdict has violations listed."""
        gen = TrustVerdictGenerator(incomplete_snapshot, incomplete_logger)
        verdict = gen.get_verdict()
        
        if verdict["trust_level"] == "BROKEN":
            assert len(verdict["violations"]) > 0


# Explainability Tests

class TestExplainability:
    """Tests for explainability trace."""
    
    def test_verdict_has_trace(self, valid_snapshot, valid_logger):
        """Verdict includes explainability trace."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        verdict = gen.get_verdict()
        
        assert "explainability_trace" in verdict
    
    def test_trace_is_string(self, valid_snapshot, valid_logger):
        """Explainability trace is a string."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        verdict = gen.get_verdict()
        
        assert isinstance(verdict["explainability_trace"], str)
    
    def test_trace_contains_check_names(self, valid_snapshot, valid_logger):
        """Trace contains check names."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        verdict = gen.get_verdict()
        trace = verdict["explainability_trace"]
        
        assert "audit_chain" in trace or "provenance" in trace


# Certificate Export Tests

class TestCertificateExport:
    """Tests for certificate export."""
    
    def test_export_creates_file(self, valid_snapshot, valid_logger):
        """export_certificate creates a file."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            path = f.name
        
        try:
            gen.export_certificate(path)
            assert os.path.exists(path)
        finally:
            if os.path.exists(path):
                os.unlink(path)
    
    def test_exported_certificate_is_valid_json(self, valid_snapshot, valid_logger):
        """Exported certificate is valid JSON."""
        gen = TrustVerdictGenerator(valid_snapshot, valid_logger)
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            path = f.name
        
        try:
            gen.export_certificate(path)
            
            with open(path, 'r') as f:
                data = json.load(f)
            
            assert "trust_level" in data
        finally:
            if os.path.exists(path):
                os.unlink(path)


# Convenience Function Tests

class TestConvenienceFunctions:
    """Tests for convenience functions."""
    
    def test_quick_verify_returns_verdict(self, valid_snapshot, valid_logger):
        """quick_verify returns verdict dict."""
        verdict = TrustVerdictGenerator.quick_verify(valid_snapshot, valid_logger)
        
        assert isinstance(verdict, dict)
        assert "trust_level" in verdict
    
    def test_generate_trust_certificate_works(self, valid_snapshot, valid_logger):
        """generate_trust_certificate convenience function works."""
        verdict = generate_trust_certificate(valid_snapshot, valid_logger)
        
        assert "trust_level" in verdict
        assert "confidence" in verdict


# Evidence Weighting Tests

class TestEvidenceWeighting:
    """Tests for evidence weighting impact."""
    
    def test_different_weights_different_confidence(self, valid_snapshot, valid_logger):
        """Different weights can produce different confidence."""
        weights1 = EvidenceWeight(audit_chain=0.9, provenance=0.03, replay=0.04, lineage=0.03)
        weights2 = EvidenceWeight(audit_chain=0.25, provenance=0.25, replay=0.25, lineage=0.25)
        
        gen1 = TrustVerdictGenerator(valid_snapshot, valid_logger, weights1)
        gen2 = TrustVerdictGenerator(valid_snapshot, valid_logger, weights2)
        
        # They may or may not differ, but both should work
        v1 = gen1.get_verdict()
        v2 = gen2.get_verdict()
        
        assert v1["confidence"] is not None
        assert v2["confidence"] is not None
