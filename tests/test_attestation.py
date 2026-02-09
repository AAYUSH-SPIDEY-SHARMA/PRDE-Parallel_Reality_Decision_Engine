"""
PRDE Orchestrator Integrity Attestation Tests
Phase 6.2 / Test Suite 3

Tests for:
- Stage order verification
- Stage completeness
- Reverse causality detection
- Silent retry detection
- Shadow call detection
"""

import pytest
from datetime import datetime, timezone, timedelta

from prde.audit_log import AuditLogger, AuditEventType
from prde.security.attestation import (
    OrchestratorAttestor,
    AttestationResult,
    AttestationError,
    StageOrderViolation,
    CausalityViolation,
    IntegrityViolation,
    attest_orchestrator
)


# Test fixtures

@pytest.fixture
def valid_audit_logger():
    """Create a valid audit logger with proper stage sequence."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
    logger.log(AuditEventType.DECISION_COMPILED, {"utility_function": "test", "hypotheses": []})
    logger.log(AuditEventType.WORLDS_GENERATED, {"worlds": []})
    logger.log(AuditEventType.AGENTS_INITIALIZED, {"agents": []})
    logger.log(AuditEventType.RUN_TERMINATED, {"status": "CONVERGED_ROBUST"})
    logger.seal()
    return logger


@pytest.fixture
def incomplete_logger():
    """Logger missing some stages."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
    logger.log(AuditEventType.DECISION_COMPILED, {})
    # Missing WORLDS_GENERATED and AGENTS_INITIALIZED
    logger.log(AuditEventType.RUN_TERMINATED, {"status": "failed"})
    return logger


@pytest.fixture
def out_of_order_logger():
    """Logger with stages in wrong order."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_TERMINATED, {})  # Wrong!
    logger.log(AuditEventType.RUN_STARTED, {})
    return logger


# Stage Order Tests

class TestStageOrder:
    """Tests for stage order verification."""
    
    def test_valid_order_passes(self, valid_audit_logger):
        """Valid stage order passes."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.verify_stage_order()
        
        assert result.passed is True
        assert len(result.violations) == 0
    
    def test_out_of_order_fails(self, out_of_order_logger):
        """Out of order stages fail."""
        attestor = OrchestratorAttestor(out_of_order_logger)
        result = attestor.verify_stage_order()
        
        assert result.passed is False
        assert len(result.violations) > 0
    
    def test_result_contains_event_sequence(self, valid_audit_logger):
        """Result includes event sequence."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.verify_stage_order()
        
        assert "event_sequence" in result.details


# Stage Completeness Tests

class TestStageCompleteness:
    """Tests for stage completeness verification."""
    
    def test_complete_stages_pass(self, valid_audit_logger):
        """Complete stage set passes."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.verify_stage_completeness()
        
        assert result.passed is True
    
    def test_missing_stages_fail(self, incomplete_logger):
        """Missing stages cause failure."""
        attestor = OrchestratorAttestor(incomplete_logger)
        result = attestor.verify_stage_completeness()
        
        assert result.passed is False
        assert len(result.violations) > 0
    
    def test_identifies_missing_stages(self, incomplete_logger):
        """Result identifies which stages are missing."""
        attestor = OrchestratorAttestor(incomplete_logger)
        result = attestor.verify_stage_completeness()
        
        # Should mention WORLDS_GENERATED
        assert any("WORLDS_GENERATED" in v for v in result.violations)


# Reverse Causality Tests

class TestReverseCausality:
    """Tests for reverse causality detection."""
    
    def test_valid_causality_passes(self, valid_audit_logger):
        """Valid causality passes."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.verify_no_future_dependency()
        
        assert result.passed is True
    
    def test_result_tracks_data_production(self, valid_audit_logger):
        """Result tracks when data was produced."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.verify_no_future_dependency()
        
        assert "data_produced" in result.details


# Silent Retry Detection Tests

class TestSilentRetryDetection:
    """Tests for silent retry detection."""
    
    def test_no_retries_passes(self, valid_audit_logger):
        """No retries passes the check."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.detect_silent_retries()
        
        assert result.passed is True
    
    def test_duplicate_singleton_detected(self):
        """Duplicate singleton stages detected."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {})
        logger.log(AuditEventType.RUN_STARTED, {})  # Duplicate!
        
        attestor = OrchestratorAttestor(logger)
        result = attestor.detect_silent_retries()
        
        assert result.passed is False
    
    def test_tracks_stage_counts(self, valid_audit_logger):
        """Result includes stage counts."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.detect_silent_retries()
        
        assert "stage_counts" in result.details


# Shadow Call Detection Tests

class TestShadowCallDetection:
    """Tests for shadow call detection."""
    
    def test_clean_log_passes(self, valid_audit_logger):
        """Clean log passes shadow check."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.detect_shadow_calls()
        
        assert result.passed is True
    
    def test_result_has_event_count(self, valid_audit_logger):
        """Result includes event count."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.detect_shadow_calls()
        
        assert "event_count" in result.details


# Full Attestation Tests

class TestFullAttestation:
    """Tests for complete attestation."""
    
    def test_attest_returns_dict(self, valid_audit_logger):
        """attest() returns a dictionary."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.attest()
        
        assert isinstance(result, dict)
    
    def test_attest_has_required_fields(self, valid_audit_logger):
        """Attestation result has required fields."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.attest()
        
        assert "attestation_passed" in result
        assert "checks" in result
        assert "violations" in result
    
    def test_valid_log_passes_attestation(self, valid_audit_logger):
        """Valid log passes full attestation."""
        attestor = OrchestratorAttestor(valid_audit_logger)
        result = attestor.attest()
        
        assert result["attestation_passed"] is True
    
    def test_incomplete_log_fails_attestation(self, incomplete_logger):
        """Incomplete log fails attestation."""
        attestor = OrchestratorAttestor(incomplete_logger)
        result = attestor.attest()
        
        assert result["attestation_passed"] is False


# Convenience Function Tests

class TestConvenienceFunction:
    """Tests for attest_orchestrator function."""
    
    def test_convenience_function_works(self, valid_audit_logger):
        """Convenience function returns attestation."""
        result = attest_orchestrator(valid_audit_logger)
        
        assert isinstance(result, dict)
        assert "attestation_passed" in result
