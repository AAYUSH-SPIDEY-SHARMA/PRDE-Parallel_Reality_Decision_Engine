"""
Unit Tests for PRDE Audit Logging System
Phase 6.1 / Task 1

Tests verify:
1. Hash chain integrity
2. Append-only semantics
3. Event ordering
4. Tampering detection
5. Serialization correctness
"""

import pytest
import sys
import os
import json
from datetime import datetime, timezone

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.audit_log import (
    AuditLogger,
    AuditEventType,
    AuditRecord,
    AuditError,
    AuditChainBrokenError,
    AuditTamperingDetected,
    AuditMissingEventError,
    canonical_json,
    compute_hash
)


class TestCanonicalJson:
    """Tests for canonical JSON serialization."""
    
    def test_sorted_keys(self):
        """Keys should be sorted."""
        result = canonical_json({"z": 1, "a": 2})
        assert result == '{"a":2,"z":1}'
    
    def test_no_whitespace(self):
        """No whitespace in output."""
        result = canonical_json({"key": "value"})
        assert " " not in result
        assert "\n" not in result
    
    def test_deterministic(self):
        """Same input should produce same output."""
        obj = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
        assert canonical_json(obj) == canonical_json(obj)
    
    def test_handles_non_serializable(self):
        """Should handle non-serializable objects."""
        class CustomClass:
            pass
        result = canonical_json({"obj": CustomClass()})
        assert "CustomClass" in result


class TestComputeHash:
    """Tests for hash computation."""
    
    def test_sha256_format(self):
        """Hash should be 64 character hex string."""
        result = compute_hash("test")
        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)
    
    def test_deterministic(self):
        """Same input should produce same hash."""
        assert compute_hash("test") == compute_hash("test")
    
    def test_different_inputs(self):
        """Different inputs should produce different hashes."""
        assert compute_hash("test1") != compute_hash("test2")


class TestAuditRecord:
    """Tests for AuditRecord class."""
    
    def test_to_dict(self):
        """to_dict should produce valid dictionary."""
        record = AuditRecord(
            event_id="test-id",
            run_id="run-id",
            timestamp_utc="2024-01-01T00:00:00Z",
            event_type="RUN_STARTED",
            payload={"query": "test"},
            hash_prev=None,
            hash_self="abc123"
        )
        d = record.to_dict()
        assert d["event_id"] == "test-id"
        assert d["run_id"] == "run-id"
        assert d["payload"] == {"query": "test"}
    
    def test_from_dict(self):
        """from_dict should reconstruct record."""
        data = {
            "event_id": "test-id",
            "run_id": "run-id",
            "timestamp_utc": "2024-01-01T00:00:00Z",
            "event_type": "RUN_STARTED",
            "payload": {"query": "test"},
            "hash_prev": None,
            "hash_self": "abc123"
        }
        record = AuditRecord.from_dict(data)
        assert record.event_id == "test-id"
        assert record.payload == {"query": "test"}
    
    def test_verify_hash_correct(self):
        """verify_hash should return True for correct hash."""
        payload = {"test": "value"}
        event_type = "RUN_STARTED"
        hash_prev = None
        
        hash_input = canonical_json(payload) + event_type + ""
        expected_hash = compute_hash(hash_input)
        
        record = AuditRecord(
            event_id="test",
            run_id="run",
            timestamp_utc="2024-01-01T00:00:00Z",
            event_type=event_type,
            payload=payload,
            hash_prev=hash_prev,
            hash_self=expected_hash
        )
        assert record.verify_hash()
    
    def test_verify_hash_incorrect(self):
        """verify_hash should return False for incorrect hash."""
        record = AuditRecord(
            event_id="test",
            run_id="run",
            timestamp_utc="2024-01-01T00:00:00Z",
            event_type="RUN_STARTED",
            payload={"test": "value"},
            hash_prev=None,
            hash_self="wrong_hash"
        )
        assert not record.verify_hash()


class TestAuditLogger:
    """Tests for AuditLogger class."""
    
    def test_init_creates_run_id(self):
        """Logger should generate run_id if not provided."""
        logger = AuditLogger()
        assert logger.run_id is not None
        assert len(logger.run_id) > 0
    
    def test_init_uses_provided_run_id(self):
        """Logger should use provided run_id."""
        logger = AuditLogger(run_id="my-run-id")
        assert logger.run_id == "my-run-id"
    
    def test_log_creates_record(self):
        """log() should create and return record."""
        logger = AuditLogger()
        record = logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
        assert isinstance(record, AuditRecord)
        assert record.event_type == "RUN_STARTED"
    
    def test_log_appends_to_events(self):
        """log() should append to events list."""
        logger = AuditLogger()
        assert len(logger.events) == 0
        logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
        assert len(logger.events) == 1
    
    def test_first_event_has_null_hash_prev(self):
        """First event should have null hash_prev."""
        logger = AuditLogger()
        record = logger.log(AuditEventType.RUN_STARTED, {})
        assert record.hash_prev is None
    
    def test_subsequent_events_link_to_previous(self):
        """Subsequent events should link to previous hash."""
        logger = AuditLogger()
        record1 = logger.log(AuditEventType.RUN_STARTED, {"step": 1})
        record2 = logger.log(AuditEventType.DECISION_COMPILED, {"step": 2})
        assert record2.hash_prev == record1.hash_self
    
    def test_hash_head_tracks_latest(self):
        """hash_head should return hash of latest event."""
        logger = AuditLogger()
        assert logger.hash_head is None
        record1 = logger.log(AuditEventType.RUN_STARTED, {})
        assert logger.hash_head == record1.hash_self
        record2 = logger.log(AuditEventType.DECISION_COMPILED, {})
        assert logger.hash_head == record2.hash_self
    
    def test_seal_prevents_logging(self):
        """Sealed logger should reject new events."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {})
        logger.seal()
        
        with pytest.raises(AuditError):
            logger.log(AuditEventType.DECISION_COMPILED, {})
    
    def test_is_sealed_property(self):
        """is_sealed should track seal state."""
        logger = AuditLogger()
        assert not logger.is_sealed
        logger.seal()
        assert logger.is_sealed
    
    def test_verify_chain_valid(self):
        """verify_chain should pass for valid chain."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {"a": 1})
        logger.log(AuditEventType.DECISION_COMPILED, {"b": 2})
        logger.log(AuditEventType.WORLDS_GENERATED, {"c": 3})
        
        assert logger.verify_chain()
    
    def test_verify_chain_detects_tampering(self):
        """verify_chain should detect modified payload."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {"original": True})
        
        # Manually tamper with payload
        logger._events[0].payload["original"] = False
        
        with pytest.raises(AuditTamperingDetected):
            logger.verify_chain()
    
    def test_verify_chain_detects_broken_link(self):
        """verify_chain should detect broken hash link."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {})
        record2 = logger.log(AuditEventType.DECISION_COMPILED, {})
        
        # Manually break the link
        logger._events[1] = AuditRecord(
            event_id=record2.event_id,
            run_id=record2.run_id,
            timestamp_utc=record2.timestamp_utc,
            event_type=record2.event_type,
            payload=record2.payload,
            hash_prev="wrong_hash",  # Broken link
            hash_self=record2.hash_self
        )
        
        with pytest.raises(AuditTamperingDetected):
            logger.verify_chain()
    
    def test_get_events_by_type(self):
        """get_events_by_type should filter correctly."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {})
        logger.log(AuditEventType.ROUND_STARTED, {"round": 1})
        logger.log(AuditEventType.ROUND_STARTED, {"round": 2})
        
        rounds = logger.get_events_by_type(AuditEventType.ROUND_STARTED)
        assert len(rounds) == 2
    
    def test_to_json_serializable(self):
        """to_json should produce valid JSON."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
        
        json_str = logger.to_json()
        parsed = json.loads(json_str)
        
        assert "run_id" in parsed
        assert "events" in parsed
    
    def test_from_json_roundtrip(self):
        """from_json should reconstruct logger."""
        logger1 = AuditLogger(run_id="test-run")
        logger1.log(AuditEventType.RUN_STARTED, {"query": "test"})
        logger1.log(AuditEventType.DECISION_COMPILED, {"ctx": "value"})
        
        json_str = logger1.to_json()
        logger2 = AuditLogger.from_json(json_str)
        
        assert logger2.run_id == "test-run"
        assert len(logger2.events) == 2
        assert logger2.hash_head == logger1.hash_head
    
    def test_require_event_success(self):
        """require_event should return single event."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
        
        event = logger.require_event(AuditEventType.RUN_STARTED)
        assert event.event_type == "RUN_STARTED"
    
    def test_require_event_missing(self):
        """require_event should raise if missing."""
        logger = AuditLogger()
        logger.log(AuditEventType.RUN_STARTED, {})
        
        with pytest.raises(AuditMissingEventError):
            logger.require_event(AuditEventType.DECISION_COMPILED)


class TestHashChainIntegrity:
    """Integration tests for hash chain integrity."""
    
    def test_full_run_chain(self):
        """Complete run should have valid chain."""
        logger = AuditLogger()
        
        # Simulate full PRDE run
        logger.log(AuditEventType.RUN_STARTED, {"query": "Should we invest?"})
        logger.log(AuditEventType.DECISION_COMPILED, {"decision_id": "123"})
        logger.log(AuditEventType.WORLDS_GENERATED, {"count": 3})
        logger.log(AuditEventType.AGENTS_INITIALIZED, {"agents": ["a", "b", "c"]})
        logger.log(AuditEventType.ROUND_STARTED, {"round": 1})
        logger.log(AuditEventType.ARGUMENT_COMMITTED, {"arg": "test"})
        logger.log(AuditEventType.QBAF_UPDATED, {"utility": 0.6})
        logger.log(AuditEventType.SPRT_UPDATED, {"status": "CONTINUE"})
        logger.log(AuditEventType.RUN_TERMINATED, {"status": "CONVERGED_ROBUST"})
        logger.seal()
        
        # Chain should be valid
        assert logger.verify_chain()
        
        # Roundtrip should preserve chain
        json_str = logger.to_json()
        restored = AuditLogger.from_json(json_str)
        assert restored.verify_chain()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
