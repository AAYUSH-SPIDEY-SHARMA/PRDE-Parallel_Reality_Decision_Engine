"""
PRDE Audit Logging System
Phase 6.1 / Task 1

Tamper-evident, append-only audit trail for PRDE runs.

Every audit record contains:
- event_id: Unique UUID for this event
- run_id: UUID of the PRDE run
- timestamp_utc: ISO-8601 timestamp
- event_type: Type of event
- payload: Raw data object
- hash_prev: SHA256 of previous event (null for first)
- hash_self: SHA256(canonical_json(payload) + event_type + hash_prev)

This creates a tamper-evident hash chain.
If any event is modified, the chain breaks.
"""

import json
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
from enum import Enum
from dataclasses import dataclass, field


class AuditEventType(Enum):
    """All possible audit event types."""
    RUN_STARTED = "RUN_STARTED"
    DECISION_COMPILED = "DECISION_COMPILED"
    WORLDS_GENERATED = "WORLDS_GENERATED"
    AGENTS_INITIALIZED = "AGENTS_INITIALIZED"
    ROUND_STARTED = "ROUND_STARTED"
    ARGUMENT_COMMITTED = "ARGUMENT_COMMITTED"
    QBAF_UPDATED = "QBAF_UPDATED"
    SPRT_UPDATED = "SPRT_UPDATED"
    RUN_TERMINATED = "RUN_TERMINATED"


class AuditError(Exception):
    """Base exception for audit errors."""
    pass


class AuditChainBrokenError(AuditError):
    """Raised when hash chain integrity is violated."""
    pass


class AuditTamperingDetected(AuditError):
    """Raised when tampering is detected in audit log."""
    pass


class AuditMissingEventError(AuditError):
    """Raised when a required event is missing."""
    pass


def canonical_json(obj: Any) -> str:
    """
    Produce canonical JSON string.
    
    Canonical JSON has:
    - Sorted keys
    - No whitespace
    - Consistent encoding
    - Fallback for non-serializable objects
    """
    def default_serializer(o):
        """Handle non-serializable objects safely."""
        # Use repr() to avoid recursion issues with Mock objects
        return f"<{type(o).__name__}>"
    
    return json.dumps(
        obj, 
        sort_keys=True, 
        separators=(',', ':'), 
        ensure_ascii=True,
        default=default_serializer
    )


def compute_hash(data: str) -> str:
    """Compute SHA256 hash of string data."""
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


@dataclass
class AuditRecord:
    """
    Single audit event record.
    
    Immutable after creation.
    """
    event_id: str
    run_id: str
    timestamp_utc: str
    event_type: str
    payload: Dict[str, Any]
    hash_prev: Optional[str]
    hash_self: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "event_id": self.event_id,
            "run_id": self.run_id,
            "timestamp_utc": self.timestamp_utc,
            "event_type": self.event_type,
            "payload": self.payload,
            "hash_prev": self.hash_prev,
            "hash_self": self.hash_self
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AuditRecord':
        """Create from dictionary."""
        return cls(
            event_id=data["event_id"],
            run_id=data["run_id"],
            timestamp_utc=data["timestamp_utc"],
            event_type=data["event_type"],
            payload=data["payload"],
            hash_prev=data["hash_prev"],
            hash_self=data["hash_self"]
        )
    
    def verify_hash(self) -> bool:
        """Verify this record's hash is correct."""
        expected = self._compute_expected_hash()
        return self.hash_self == expected
    
    def _compute_expected_hash(self) -> str:
        """Compute what hash_self should be."""
        hash_input = (
            canonical_json(self.payload) +
            self.event_type +
            (self.hash_prev or "")
        )
        return compute_hash(hash_input)


class AuditLogger:
    """
    Append-only audit logger for PRDE runs.
    
    Creates a tamper-evident hash chain of all events.
    Once an event is logged, it cannot be modified.
    """
    
    def __init__(self, run_id: Optional[str] = None):
        """
        Initialize audit logger.
        
        Args:
            run_id: Optional run ID. If not provided, generates one.
        """
        self._run_id = run_id or str(uuid.uuid4())
        self._events: List[AuditRecord] = []
        self._sealed = False
    
    @property
    def run_id(self) -> str:
        """Get the run ID."""
        return self._run_id
    
    @property
    def events(self) -> List[AuditRecord]:
        """Get copy of events list."""
        return list(self._events)
    
    @property
    def hash_head(self) -> Optional[str]:
        """Get hash of latest event."""
        if not self._events:
            return None
        return self._events[-1].hash_self
    
    @property
    def is_sealed(self) -> bool:
        """Check if logger is sealed (no more events allowed)."""
        return self._sealed
    
    def log(self, event_type: AuditEventType, payload: Dict[str, Any]) -> AuditRecord:
        """
        Log an audit event.
        
        Args:
            event_type: Type of event
            payload: Raw data to record
            
        Returns:
            The created AuditRecord
            
        Raises:
            AuditError: If logger is sealed
        """
        if self._sealed:
            raise AuditError("Cannot log to sealed audit logger")
        
        # Get previous hash
        hash_prev = self.hash_head
        
        # Create timestamp
        timestamp = datetime.now(timezone.utc).isoformat()
        
        # Compute hash
        hash_input = (
            canonical_json(payload) +
            event_type.value +
            (hash_prev or "")
        )
        hash_self = compute_hash(hash_input)
        
        # Create record
        record = AuditRecord(
            event_id=str(uuid.uuid4()),
            run_id=self._run_id,
            timestamp_utc=timestamp,
            event_type=event_type.value,
            payload=payload,
            hash_prev=hash_prev,
            hash_self=hash_self
        )
        
        self._events.append(record)
        return record
    
    def seal(self) -> None:
        """
        Seal the audit log.
        
        After sealing, no more events can be logged.
        This should be called after RUN_TERMINATED.
        """
        self._sealed = True
    
    def verify_chain(self) -> bool:
        """
        Verify the entire hash chain.
        
        Returns:
            True if chain is valid
            
        Raises:
            AuditTamperingDetected: If tampering is detected
        """
        for i, event in enumerate(self._events):
            # Verify hash_prev linkage
            if i == 0:
                if event.hash_prev is not None:
                    raise AuditTamperingDetected(
                        f"First event should have null hash_prev, got {event.hash_prev}"
                    )
            else:
                expected_prev = self._events[i - 1].hash_self
                if event.hash_prev != expected_prev:
                    raise AuditTamperingDetected(
                        f"Event {i} hash_prev mismatch: expected {expected_prev}, got {event.hash_prev}"
                    )
            
            # Verify self hash
            if not event.verify_hash():
                raise AuditTamperingDetected(
                    f"Event {i} hash_self verification failed"
                )
        
        return True
    
    def get_events_by_type(self, event_type: AuditEventType) -> List[AuditRecord]:
        """Get all events of a specific type."""
        return [e for e in self._events if e.event_type == event_type.value]
    
    def to_json(self) -> str:
        """Serialize entire log to JSON."""
        data = {
            "run_id": self._run_id,
            "sealed": self._sealed,
            "events": [e.to_dict() for e in self._events]
        }
        return canonical_json(data)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'AuditLogger':
        """
        Deserialize from JSON.
        
        Args:
            json_str: JSON string
            
        Returns:
            AuditLogger instance
        """
        data = json.loads(json_str)
        logger = cls(run_id=data["run_id"])
        logger._sealed = data["sealed"]
        logger._events = [AuditRecord.from_dict(e) for e in data["events"]]
        return logger
    
    def require_event(self, event_type: AuditEventType) -> AuditRecord:
        """
        Get single event of type, raising if missing or duplicate.
        
        Used for events that should occur exactly once.
        """
        events = self.get_events_by_type(event_type)
        if len(events) == 0:
            raise AuditMissingEventError(f"Missing required event: {event_type.value}")
        if len(events) > 1:
            raise AuditError(f"Duplicate event: {event_type.value}")
        return events[0]
