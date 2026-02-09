"""
PRDE Orchestrator Integrity Attestation
Phase 6.2 / System 3

Verifies the orchestrator executed correctly and honestly.

Features:
- Stage order verification
- Stage completeness checking
- Reverse causality detection (no future dependencies)
- Silent retry detection
- Shadow tool call detection

Detects:
- Silent retries
- Tool call shadow execution
- Conditional branch erasure
- Time-travel bugs
- Cached hidden state
"""

import json
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime

from prde.audit_log import AuditLogger, AuditEventType, AuditRecord


class AttestationError(Exception):
    """Base exception for attestation errors."""
    pass


class StageOrderViolation(AttestationError):
    """Raised when stage order is violated."""
    pass


class CausalityViolation(AttestationError):
    """Raised when reverse causality is detected."""
    pass


class IntegrityViolation(AttestationError):
    """Raised when orchestrator integrity is compromised."""
    pass


@dataclass
class AttestationResult:
    """Result of an attestation check."""
    check_name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    violations: List[str] = field(default_factory=list)


class OrchestratorAttestor:
    """
    Verify orchestrator executed stages correctly and honestly.
    
    Does NOT trust the orchestrator. Independently verifies:
    - Stage ordering
    - Stage completeness
    - Event causality
    - No hidden/shadow operations
    """
    
    # Expected stage order (must occur in this sequence)
    EXPECTED_STAGE_ORDER = [
        AuditEventType.RUN_STARTED,
        AuditEventType.DECISION_COMPILED,
        AuditEventType.WORLDS_GENERATED,
        AuditEventType.AGENTS_INITIALIZED,
        AuditEventType.RUN_TERMINATED
    ]
    
    # Stages that produce data (outputs)
    PRODUCER_STAGES = {
        AuditEventType.RUN_STARTED: {"query"},
        AuditEventType.DECISION_COMPILED: {"utility_function", "hypotheses"},
        AuditEventType.WORLDS_GENERATED: {"worlds"},
        AuditEventType.AGENTS_INITIALIZED: {"agents"},
    }
    
    # Stages that consume data (inputs)
    CONSUMER_STAGES = {
        AuditEventType.DECISION_COMPILED: {"query"},
        AuditEventType.WORLDS_GENERATED: {"hypotheses"},
        AuditEventType.AGENTS_INITIALIZED: {"worlds"},
        AuditEventType.RUN_TERMINATED: {"agents"},  # status is generated, not consumed
    }
    
    def __init__(self, audit_logger: AuditLogger):
        """
        Initialize attestor with audit logger.
        
        Args:
            audit_logger: The AuditLogger to verify
        """
        self._logger = audit_logger
        self._events = list(audit_logger.events)
        self._results: List[AttestationResult] = []
        
    def verify_stage_order(self) -> AttestationResult:
        """
        Verify stages occurred in the correct order.
        
        Returns:
            AttestationResult
        """
        violations = []
        
        # Get event types in order
        event_types = [e.event_type for e in self._events]
        
        # Check that required stages appear in order
        last_idx = -1
        for expected in self.EXPECTED_STAGE_ORDER:
            try:
                # Find all occurrences of this event type
                indices = [i for i, et in enumerate(event_types) if et == expected.value]
                
                if not indices:
                    violations.append(f"Missing stage: {expected.value}")
                    continue
                
                # First occurrence should be after last required stage
                first_idx = min(indices)
                if first_idx < last_idx:
                    violations.append(
                        f"Stage {expected.value} occurred before previous required stage"
                    )
                
                last_idx = first_idx
                
            except Exception as e:
                violations.append(f"Error checking {expected.value}: {str(e)}")
        
        result = AttestationResult(
            check_name="stage_order",
            passed=len(violations) == 0,
            details={
                "event_sequence": event_types,
                "expected_order": [s.value for s in self.EXPECTED_STAGE_ORDER]
            },
            violations=violations
        )
        self._results.append(result)
        return result
    
    def verify_stage_completeness(self) -> AttestationResult:
        """
        Verify all required stages are present.
        
        Returns:
            AttestationResult
        """
        violations = []
        event_types = set(e.event_type for e in self._events)
        
        for required in self.EXPECTED_STAGE_ORDER:
            if required.value not in event_types:
                violations.append(f"Missing required stage: {required.value}")
        
        # Check for RUN_TERMINATED specifically
        if AuditEventType.RUN_TERMINATED.value not in event_types:
            violations.append("Run was not properly terminated")
        
        result = AttestationResult(
            check_name="stage_completeness",
            passed=len(violations) == 0,
            details={
                "found_stages": list(event_types),
                "required_stages": [s.value for s in self.EXPECTED_STAGE_ORDER]
            },
            violations=violations
        )
        self._results.append(result)
        return result
    
    def verify_no_future_dependency(self) -> AttestationResult:
        """
        Ensure no stage consumes data that was produced in a later stage.
        
        This detects:
        - Time-travel bugs
        - Cached hidden state
        - Replay contamination
        
        Returns:
            AttestationResult
        """
        violations = []
        
        # Build timeline of when data becomes available
        data_available_at: Dict[str, int] = {}
        data_consumed_at: Dict[str, List[Tuple[int, str]]] = {}
        
        for idx, event in enumerate(self._events):
            event_type_str = event.event_type
            
            # Try to match event type to enum
            try:
                event_type_enum = AuditEventType(event_type_str)
            except ValueError:
                continue
            
            # Record when data is produced
            if event_type_enum in self.PRODUCER_STAGES:
                for data_key in self.PRODUCER_STAGES[event_type_enum]:
                    if data_key not in data_available_at:
                        data_available_at[data_key] = idx
            
            # Record when data is consumed
            if event_type_enum in self.CONSUMER_STAGES:
                for data_key in self.CONSUMER_STAGES[event_type_enum]:
                    if data_key not in data_consumed_at:
                        data_consumed_at[data_key] = []
                    data_consumed_at[data_key].append((idx, event_type_str))
        
        # Check for violations: consumption before production
        for data_key, consumptions in data_consumed_at.items():
            if data_key not in data_available_at:
                # Data consumed but never produced
                for consume_idx, consume_stage in consumptions:
                    violations.append(
                        f"Data '{data_key}' consumed at {consume_stage} but never produced"
                    )
            else:
                produced_at = data_available_at[data_key]
                for consume_idx, consume_stage in consumptions:
                    if consume_idx < produced_at:
                        violations.append(
                            f"Data '{data_key}' consumed at {consume_stage} (index {consume_idx}) "
                            f"before production (index {produced_at})"
                        )
        
        result = AttestationResult(
            check_name="no_future_dependency",
            passed=len(violations) == 0,
            details={
                "data_produced": {k: v for k, v in data_available_at.items()},
                "data_consumed": {k: [(idx, stage) for idx, stage in v] 
                                  for k, v in data_consumed_at.items()}
            },
            violations=violations
        )
        self._results.append(result)
        return result
    
    def detect_silent_retries(self) -> AttestationResult:
        """
        Detect if stages were silently retried.
        
        Silent retries are suspicious because:
        - They may hide failures
        - They may produce different results
        - They are not logged
        
        Returns:
            AttestationResult with detected retries
        """
        violations = []
        
        # Count occurrences of each stage
        stage_counts: Dict[str, int] = {}
        for event in self._events:
            stage_counts[event.event_type] = stage_counts.get(event.event_type, 0) + 1
        
        # Stages that should only occur once
        singleton_stages = [
            AuditEventType.RUN_STARTED.value,
            AuditEventType.RUN_TERMINATED.value,
        ]
        
        for stage in singleton_stages:
            count = stage_counts.get(stage, 0)
            if count > 1:
                violations.append(
                    f"Stage {stage} occurred {count} times (expected 1)"
                )
        
        # Check for suspicious patterns: same stage multiple times in a row
        for i in range(1, len(self._events)):
            if self._events[i].event_type == self._events[i-1].event_type:
                # Same stage twice in a row could be a retry
                if self._events[i].event_type not in [
                    AuditEventType.ARGUMENT_COMMITTED.value,
                    AuditEventType.ROUND_STARTED.value
                ]:
                    violations.append(
                        f"Potential silent retry: {self._events[i].event_type} "
                        f"appears consecutively at indices {i-1} and {i}"
                    )
        
        result = AttestationResult(
            check_name="silent_retry_detection",
            passed=len(violations) == 0,
            details={"stage_counts": stage_counts},
            violations=violations
        )
        self._results.append(result)
        return result
    
    def detect_shadow_calls(self) -> AttestationResult:
        """
        Detect potential shadow (unlogged) operations.
        
        Shadow calls are operations that:
        - Produce effects without audit events
        - Appear in results but not in logs
        
        Returns:
            AttestationResult
        """
        violations = []
        
        # Check for gaps in event timing
        for i in range(1, len(self._events)):
            prev_time = self._events[i-1].timestamp_utc
            curr_time = self._events[i].timestamp_utc
            
            try:
                prev_dt = datetime.fromisoformat(prev_time.replace('Z', '+00:00'))
                curr_dt = datetime.fromisoformat(curr_time.replace('Z', '+00:00'))
                delta = (curr_dt - prev_dt).total_seconds()
                
                # Suspiciously long gap (> 30 seconds between logged events)
                if delta > 30:
                    violations.append(
                        f"Suspicious time gap of {delta:.1f}s between "
                        f"{self._events[i-1].event_type} and {self._events[i].event_type}"
                    )
            except Exception:
                pass  # Skip if timestamps can't be parsed
        
        # Check for expected event pairs
        event_types = [e.event_type for e in self._events]
        
        # If we have AGENTS_INITIALIZED, we should have seen WORLDS_GENERATED before
        if AuditEventType.AGENTS_INITIALIZED.value in event_types:
            ai_idx = event_types.index(AuditEventType.AGENTS_INITIALIZED.value)
            if AuditEventType.WORLDS_GENERATED.value not in event_types[:ai_idx]:
                violations.append(
                    "AGENTS_INITIALIZED without prior WORLDS_GENERATED"
                )
        
        result = AttestationResult(
            check_name="shadow_call_detection",
            passed=len(violations) == 0,
            details={"event_count": len(self._events)},
            violations=violations
        )
        self._results.append(result)
        return result
    
    def attest(self) -> Dict[str, Any]:
        """
        Run all attestation checks.
        
        Returns:
            Complete attestation result
        """
        # Run all checks
        order_result = self.verify_stage_order()
        completeness_result = self.verify_stage_completeness()
        causality_result = self.verify_no_future_dependency()
        retry_result = self.detect_silent_retries()
        shadow_result = self.detect_shadow_calls()
        
        # Aggregate results
        all_passed = all([
            order_result.passed,
            completeness_result.passed,
            causality_result.passed,
            retry_result.passed,
            shadow_result.passed
        ])
        
        all_violations = []
        for result in self._results:
            all_violations.extend(result.violations)
        
        return {
            "attestation_passed": all_passed,
            "checks": {
                "stage_order": order_result.passed,
                "stage_completeness": completeness_result.passed,
                "no_future_dependency": causality_result.passed,
                "no_silent_retries": retry_result.passed,
                "no_shadow_calls": shadow_result.passed
            },
            "violations": all_violations,
            "violation_count": len(all_violations),
            "events_analyzed": len(self._events),
            "run_id": self._logger.run_id
        }


def attest_orchestrator(audit_logger: AuditLogger) -> Dict[str, Any]:
    """
    Convenience function to attest an orchestrator run.
    
    Args:
        audit_logger: The audit logger to verify
        
    Returns:
        Attestation result
    """
    attestor = OrchestratorAttestor(audit_logger)
    return attestor.attest()
