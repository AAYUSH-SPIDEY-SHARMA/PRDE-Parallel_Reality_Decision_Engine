"""
PRDE Adversarial Replay Engine Tests
Phase 6.2 / Test Suite 5

Tests for:
- Single attack simulations (7 types)
- Composite attacks
- Detection confidence
- Attack summary generation
"""

import pytest

from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.audit_log import AuditLogger, AuditEventType
from prde.security.adversarial import (
    AdversarialReplayEngine,
    AttackType,
    AttackResult,
    AttackError
)


# Test fixtures

@pytest.fixture
def sample_snapshot():
    """Create sample snapshot for attack tests."""
    return RunSnapshot(
        run_id="test-attack-001",
        input_query="Test decision",
        decision_context={},
        world_models=[{"id": 1}, {"id": 2}, {"id": 3}],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", []),
            AgentSnapshot("a2", "Baseline", "w2", []),
            AgentSnapshot("a3", "Pessimistic", "w3", [])
        ],
        debate_history=[
            {"argument_id": "arg-1", "agent_id": "a1", "type": "SUPPORT",
             "summary": "Strong market potential"},
            {"argument_id": "arg-2", "agent_id": "a3", "type": "ATTACK",
             "target_argument_id": "arg-1", "summary": "Competition risk"}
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
    """Create sample audit logger for attack tests."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
    logger.log(AuditEventType.DECISION_COMPILED, {})
    logger.log(AuditEventType.WORLDS_GENERATED, {})
    logger.log(AuditEventType.AGENTS_INITIALIZED, {})
    logger.log(AuditEventType.ARGUMENT_COMMITTED, {"arg_id": "arg-1"})
    logger.log(AuditEventType.ARGUMENT_COMMITTED, {"arg_id": "arg-2"})
    logger.log(AuditEventType.RUN_TERMINATED, {"status": "CONVERGED"})
    logger.seal()
    return logger


@pytest.fixture
def adversarial_engine(sample_snapshot, sample_logger):
    """Create adversarial engine with sample data."""
    return AdversarialReplayEngine(sample_snapshot, sample_logger)


# Engine Construction Tests

class TestEngineConstruction:
    """Tests for AdversarialReplayEngine construction."""
    
    def test_engine_initializes(self, sample_snapshot, sample_logger):
        """Engine initializes with snapshot and logger."""
        engine = AdversarialReplayEngine(sample_snapshot, sample_logger)
        assert engine._snapshot == sample_snapshot
        assert engine._logger == sample_logger


# Single Attack Tests

class TestEventDeletionAttack:
    """Tests for event deletion attack."""
    
    def test_event_deletion_is_detected(self, adversarial_engine):
        """Event deletion attack is detected."""
        result = adversarial_engine.simulate_attack(AttackType.EVENT_DELETION)
        
        assert isinstance(result, AttackResult)
        assert result.detected is True
    
    def test_event_deletion_detection_layer(self, adversarial_engine):
        """Event deletion detected by audit chain."""
        result = adversarial_engine.simulate_attack(AttackType.EVENT_DELETION)
        
        assert result.detection_layer == "audit_chain"


class TestEventDuplicationAttack:
    """Tests for event duplication attack."""
    
    def test_event_duplication_is_detected(self, adversarial_engine):
        """Event duplication attack is detected."""
        result = adversarial_engine.simulate_attack(AttackType.EVENT_DUPLICATION)
        
        assert result.detected is True


class TestHashSubstitutionAttack:
    """Tests for hash substitution attack."""
    
    def test_hash_substitution_always_detected(self, adversarial_engine):
        """Hash substitution is always detectable."""
        result = adversarial_engine.simulate_attack(AttackType.HASH_SUBSTITUTION)
        
        assert result.detected is True
        assert result.confidence == 1.0


class TestReasoningParaphraseAttack:
    """Tests for reasoning paraphrase attack."""
    
    def test_paraphrase_is_detected(self, adversarial_engine):
        """Reasoning paraphrase is detected."""
        result = adversarial_engine.simulate_attack(AttackType.REASONING_PARAPHRASE)
        
        assert result.detected is True
    
    def test_paraphrase_detected_by_provenance(self, adversarial_engine):
        """Paraphrase detected by provenance graph."""
        result = adversarial_engine.simulate_attack(AttackType.REASONING_PARAPHRASE)
        
        assert result.detection_layer == "provenance_graph"


class TestTimeShiftAttack:
    """Tests for time shift attack."""
    
    def test_time_shift_is_detected(self, adversarial_engine):
        """Time shift attack is detected."""
        result = adversarial_engine.simulate_attack(AttackType.TIME_SHIFT)
        
        assert result.detected is True


class TestPartialCorruptionAttack:
    """Tests for partial corruption attack."""
    
    def test_partial_corruption_is_detected(self, adversarial_engine):
        """Partial corruption is detected."""
        result = adversarial_engine.simulate_attack(AttackType.PARTIAL_CORRUPTION)
        
        assert result.detected is True
    
    def test_corruption_detected_by_replay(self, adversarial_engine):
        """Corruption detected by replay engine."""
        result = adversarial_engine.simulate_attack(AttackType.PARTIAL_CORRUPTION)
        
        assert result.detection_layer == "replay_engine"


class TestToolOnlyAttack:
    """Tests for tool-only manipulation attack."""
    
    def test_tool_only_is_detected(self, adversarial_engine):
        """Tool-only manipulation is detected."""
        result = adversarial_engine.simulate_attack(AttackType.TOOL_ONLY_MANIPULATION)
        
        assert result.detected is True
    
    def test_tool_only_detected_by_attestation(self, adversarial_engine):
        """Tool manipulation detected by attestation."""
        result = adversarial_engine.simulate_attack(AttackType.TOOL_ONLY_MANIPULATION)
        
        assert result.detection_layer == "attestation"


# Composite Attack Tests

class TestCompositeAttacks:
    """Tests for composite (chained) attacks."""
    
    def test_composite_requires_two_attacks(self, adversarial_engine):
        """Composite attacks need at least 2 types."""
        with pytest.raises(AttackError):
            adversarial_engine.simulate_composite_attack([AttackType.EVENT_DELETION])
    
    def test_composite_runs_all_attacks(self, adversarial_engine):
        """Composite runs all specified attacks."""
        attacks = [AttackType.EVENT_DELETION, AttackType.REASONING_PARAPHRASE]
        result = adversarial_engine.simulate_composite_attack(attacks)
        
        assert "sub_attacks" in result.details
        assert result.details["sub_attacks"] == 2
    
    def test_composite_detected_if_any_detected(self, adversarial_engine):
        """Composite is detected if any sub-attack detected."""
        attacks = [AttackType.EVENT_DELETION, AttackType.HASH_SUBSTITUTION]
        result = adversarial_engine.simulate_composite_attack(attacks)
        
        assert result.detected is True
    
    def test_composite_deletion_plus_paraphrase(self, adversarial_engine):
        """Deletion + paraphrase composite attack."""
        attacks = [AttackType.EVENT_DELETION, AttackType.REASONING_PARAPHRASE]
        result = adversarial_engine.simulate_composite_attack(attacks)
        
        assert result.detected is True
        assert "composite:" in result.attack_type
    
    def test_composite_time_shift_plus_duplication(self, adversarial_engine):
        """Time shift + duplication composite attack."""
        attacks = [AttackType.TIME_SHIFT, AttackType.EVENT_DUPLICATION]
        result = adversarial_engine.simulate_composite_attack(attacks)
        
        assert result.detected is True
    
    def test_composite_hash_plus_corruption(self, adversarial_engine):
        """Hash substitution + partial corruption composite."""
        attacks = [AttackType.HASH_SUBSTITUTION, AttackType.PARTIAL_CORRUPTION]
        result = adversarial_engine.simulate_composite_attack(attacks)
        
        assert result.detected is True
        assert result.confidence == 1.0  # Hash substitution has 100% confidence


# Run All Attacks Tests

class TestRunAllAttacks:
    """Tests for running all attack types."""
    
    def test_run_all_returns_list(self, adversarial_engine):
        """run_all_attacks returns a list."""
        results = adversarial_engine.run_all_attacks()
        
        assert isinstance(results, list)
    
    def test_run_all_covers_all_types(self, adversarial_engine):
        """run_all_attacks covers all attack types."""
        results = adversarial_engine.run_all_attacks()
        
        # Should have one result per AttackType
        assert len(results) == len(AttackType)
    
    def test_all_attacks_have_results(self, adversarial_engine):
        """All attacks produce AttackResult objects."""
        results = adversarial_engine.run_all_attacks()
        
        for result in results:
            assert isinstance(result, AttackResult)


# Detection Summary Tests

class TestDetectionSummary:
    """Tests for detection summary generation."""
    
    def test_summary_has_total(self, adversarial_engine):
        """Summary includes total attacks."""
        adversarial_engine.run_all_attacks()
        summary = adversarial_engine.get_detection_summary()
        
        assert "total_attacks" in summary
    
    def test_summary_has_detection_rate(self, adversarial_engine):
        """Summary includes detection rate."""
        adversarial_engine.run_all_attacks()
        summary = adversarial_engine.get_detection_summary()
        
        assert "detection_rate" in summary
        assert 0.0 <= summary["detection_rate"] <= 1.0
    
    def test_summary_groups_by_layer(self, adversarial_engine):
        """Summary groups by detection layer."""
        adversarial_engine.run_all_attacks()
        summary = adversarial_engine.get_detection_summary()
        
        assert "by_layer" in summary
    
    def test_high_detection_rate(self, adversarial_engine):
        """Detection rate should be high (all attacks detectable)."""
        adversarial_engine.run_all_attacks()
        summary = adversarial_engine.get_detection_summary()
        
        # All our single attacks should be detected
        assert summary["detection_rate"] >= 0.8
