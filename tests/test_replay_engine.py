"""
Unit Tests for PRDE Replay Engine
Phase 6.1 / Task 3

Tests verify:
1. Full replay correctness
2. Audit verification
3. Tampering detection
4. Snapshot integrity validation
"""

import pytest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.replay_engine import (
    PRDEReplayEngine,
    ReplayError,
    ReplayMismatchError,
    ReplayValidationError,
    replay_run,
    verify_audit_chain
)
from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.audit_log import AuditLogger, AuditEventType, AuditTamperingDetected


class TestPRDEReplayEngine:
    """Tests for PRDEReplayEngine class."""
    
    @pytest.fixture
    def sample_snapshot(self):
        """Create sample snapshot with debate history."""
        return RunSnapshot(
            run_id="test-run-123",
            input_query="Should we invest?",
            decision_context={"decision_id": "dec-1"},
            world_models=[
                {"world_id": "w1", "world_type": "OPTIMISTIC"},
                {"world_id": "w2", "world_type": "BASELINE"},
                {"world_id": "w3", "world_type": "PESSIMISTIC"}
            ],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[
                {
                    "argument_id": "arg-1",
                    "turn_index": 0,
                    "agent_id": "a1",
                    "type": "SUPPORT",
                    "target_argument_id": None,
                    "weight": 0.7
                },
                {
                    "argument_id": "arg-2",
                    "turn_index": 0,
                    "agent_id": "a2",
                    "type": "ATTACK",
                    "target_argument_id": "arg-1",
                    "weight": 0.6
                }
            ],
            qbaf_state={"nodes": 3},
            sprt_state={"status": "ROBUST", "rounds_executed": 1},
            final_status="CONVERGED_ROBUST",
            final_utility=0.65,
            refusal_reason=None,
            audit_hash_head="abc123"
        )
    
    def test_init(self, sample_snapshot):
        """Engine should initialize with snapshot."""
        engine = PRDEReplayEngine(sample_snapshot)
        assert engine._snapshot == sample_snapshot
    
    def test_replay_full_returns_dict(self, sample_snapshot):
        """replay_full should return result dict."""
        engine = PRDEReplayEngine(sample_snapshot)
        result = engine.replay_full()
        assert isinstance(result, dict)
    
    def test_replay_full_has_success_field(self, sample_snapshot):
        """Result should have success field."""
        engine = PRDEReplayEngine(sample_snapshot)
        result = engine.replay_full()
        assert "success" in result
    
    def test_replay_full_has_rounds_replayed(self, sample_snapshot):
        """Result should track rounds replayed."""
        engine = PRDEReplayEngine(sample_snapshot)
        result = engine.replay_full()
        assert "rounds_replayed" in result
        assert result["rounds_replayed"] >= 0
    
    def test_replay_full_has_utility(self, sample_snapshot):
        """Result should have replay utility."""
        engine = PRDEReplayEngine(sample_snapshot)
        result = engine.replay_full()
        assert "replay_utility" in result
    
    def test_replay_empty_history(self):
        """Should handle empty debate history."""
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="CONVERGED_ROBUST",
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head=None
        )
        engine = PRDEReplayEngine(snapshot)
        result = engine.replay_full()
        assert result["success"]


class TestAuditVerification:
    """Tests for audit chain verification."""
    
    @pytest.fixture
    def snapshot_and_logger(self):
        """Create matching snapshot and audit logger."""
        logger = AuditLogger(run_id="test-run")
        logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
        logger.log(AuditEventType.DECISION_COMPILED, {"ctx": {}})
        logger.log(AuditEventType.WORLDS_GENERATED, {"count": 3})
        logger.log(AuditEventType.RUN_TERMINATED, {"status": "ROBUST"})
        
        snapshot = RunSnapshot(
            run_id="test-run",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="CONVERGED_ROBUST",
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head=logger.hash_head
        )
        
        return snapshot, logger
    
    def test_verify_audit_valid_chain(self, snapshot_and_logger):
        """Should verify valid audit chain."""
        snapshot, logger = snapshot_and_logger
        engine = PRDEReplayEngine(snapshot)
        result = engine.verify_audit(logger)
        assert result["verified"]
    
    def test_verify_audit_detects_tampering(self, snapshot_and_logger):
        """Should detect tampered audit log."""
        snapshot, logger = snapshot_and_logger
        
        # Tamper with payload
        logger._events[0].payload["query"] = "tampered"
        
        engine = PRDEReplayEngine(snapshot)
        with pytest.raises(AuditTamperingDetected):
            engine.verify_audit(logger)
    
    def test_verify_audit_hash_head_mismatch(self, snapshot_and_logger):
        """Should detect hash head mismatch."""
        snapshot, logger = snapshot_and_logger
        
        # Create snapshot with wrong hash head
        bad_snapshot = RunSnapshot(
            run_id="test-run",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="CONVERGED_ROBUST",
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head="wrong_hash"
        )
        
        engine = PRDEReplayEngine(bad_snapshot)
        with pytest.raises(AuditTamperingDetected):
            engine.verify_audit(logger)


class TestSnapshotIntegrity:
    """Tests for snapshot integrity validation."""
    
    def test_verify_valid_snapshot(self):
        """Should pass for valid snapshot."""
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="CONVERGED_ROBUST",
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head=None
        )
        assert PRDEReplayEngine.verify_snapshot_integrity(snapshot)
    
    def test_verify_wrong_world_count(self):
        """Should fail if not exactly 3 worlds."""
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}],  # Only 2 worlds
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="CONVERGED_ROBUST",
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head=None
        )
        assert not PRDEReplayEngine.verify_snapshot_integrity(snapshot)
    
    def test_verify_wrong_agent_count(self):
        """Should fail if not exactly 3 agents."""
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", [])
                # Missing third agent
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="CONVERGED_ROBUST",
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head=None
        )
        assert not PRDEReplayEngine.verify_snapshot_integrity(snapshot)
    
    def test_verify_invalid_status(self):
        """Should fail for invalid status."""
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="INVALID_STATUS",  # Invalid
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head=None
        )
        assert not PRDEReplayEngine.verify_snapshot_integrity(snapshot)
    
    def test_verify_refusal_without_reason(self):
        """Should fail if FAILED_UNCERTAIN has no refusal reason."""
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="FAILED_UNCERTAIN",
            final_utility=0.5,
            refusal_reason=None,  # Missing!
            audit_hash_head=None
        )
        assert not PRDEReplayEngine.verify_snapshot_integrity(snapshot)


class TestConvenienceFunctions:
    """Tests for convenience functions."""
    
    def test_replay_run(self):
        """replay_run should work like engine.replay_full."""
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="CONVERGED_ROBUST",
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head=None
        )
        result = replay_run(snapshot)
        assert "success" in result
    
    def test_verify_audit_chain(self):
        """verify_audit_chain should work like engine.verify_audit."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {})
        logger.log(AuditEventType.DECISION_COMPILED, {})
        logger.log(AuditEventType.WORLDS_GENERATED, {})
        logger.log(AuditEventType.RUN_TERMINATED, {})
        
        snapshot = RunSnapshot(
            run_id="test",
            input_query="test",
            decision_context={},
            world_models=[{}, {}, {}],
            agents=[
                AgentSnapshot("a1", "Optimistic", "w1", []),
                AgentSnapshot("a2", "Baseline", "w2", []),
                AgentSnapshot("a3", "Pessimistic", "w3", [])
            ],
            debate_history=[],
            qbaf_state={},
            sprt_state={},
            final_status="CONVERGED_ROBUST",
            final_utility=0.5,
            refusal_reason=None,
            audit_hash_head=logger.hash_head
        )
        
        result = verify_audit_chain(snapshot, logger)
        assert result["verified"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
