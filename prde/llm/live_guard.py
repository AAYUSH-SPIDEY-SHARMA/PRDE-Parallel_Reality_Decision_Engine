"""
PRDE Live Mode Guard
Phase 7A.2 / Demo Safety

Enforces:
- Single-run lock for --live mode
- Budget exhaustion safe termination
- Live demo disclosure

This prevents:
- Retry-until-robust attacks
- Cherry-picking favorable runs
- Budget grinding
"""

import threading
from dataclasses import dataclass
from typing import Optional
from enum import Enum


class LiveModeViolation(Exception):
    """
    Raised when live mode constraints are violated.
    
    Live mode is single-run only.
    """
    pass


class BudgetExhausted(Exception):
    """
    Raised when Gemini call budget is exhausted.
    
    Run terminates safely, no retry.
    """
    def __init__(self, calls_made: int, max_calls: int):
        self.calls_made = calls_made
        self.max_calls = max_calls
        super().__init__(
            f"LIVE GEMINI BUDGET EXHAUSTED\n"
            f"Calls made: {calls_made} / {max_calls}\n"
            f"This run terminated safely to prevent non-deterministic behavior."
        )


class LiveModeState(Enum):
    """Live mode execution state."""
    NOT_STARTED = "not_started"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class LiveModeGuard:
    """
    Enforces single-run constraint for live Gemini mode.
    
    Behavior:
    - Only one run_prde() call allowed per process
    - Second attempt fails with LiveModeViolation
    - State is process-global (thread-safe)
    
    This prevents:
    - Retry-until-robust attacks
    - Cherry-picking favorable runs
    - API abuse
    """
    
    _lock: threading.Lock = None
    _state: LiveModeState = LiveModeState.NOT_STARTED
    _run_id: Optional[str] = None
    
    def __post_init__(self):
        if self._lock is None:
            object.__setattr__(self, '_lock', threading.Lock())
    
    def acquire_run(self, run_id: str) -> bool:
        """
        Attempt to acquire the single-run lock.
        
        Args:
            run_id: Unique identifier for this run
            
        Returns:
            True if lock acquired
            
        Raises:
            LiveModeViolation: If already used
        """
        with self._lock:
            if self._state != LiveModeState.NOT_STARTED:
                raise LiveModeViolation(
                    "LIVE MODE IS SINGLE-RUN ONLY\n"
                    "Restart the process to execute again."
                )
            
            object.__setattr__(self, '_state', LiveModeState.RUNNING)
            object.__setattr__(self, '_run_id', run_id)
            return True
    
    def complete_run(self, success: bool = True) -> None:
        """Mark the run as completed."""
        with self._lock:
            if success:
                object.__setattr__(self, '_state', LiveModeState.COMPLETED)
            else:
                object.__setattr__(self, '_state', LiveModeState.FAILED)
    
    def get_state(self) -> LiveModeState:
        """Get current state."""
        return self._state
    
    def is_available(self) -> bool:
        """Check if a run can be started."""
        return self._state == LiveModeState.NOT_STARTED


# Process-global singleton
_LIVE_MODE_GUARD: Optional[LiveModeGuard] = None
_GUARD_LOCK = threading.Lock()


def get_live_mode_guard() -> LiveModeGuard:
    """Get the process-global live mode guard."""
    global _LIVE_MODE_GUARD
    
    with _GUARD_LOCK:
        if _LIVE_MODE_GUARD is None:
            _LIVE_MODE_GUARD = LiveModeGuard()
        return _LIVE_MODE_GUARD


def reset_live_mode_guard() -> None:
    """
    Reset the live mode guard.
    
    WARNING: Only for testing. Never call in production.
    """
    global _LIVE_MODE_GUARD
    
    with _GUARD_LOCK:
        _LIVE_MODE_GUARD = None


def print_live_demo_disclosure() -> None:
    """Print the live demo disclosure message."""
    print("\n" + "=" * 60)
    print("LIVE DEMO MODE — Gemini calls are rate-limited and non-repeatable")
    print("=" * 60 + "\n")


def print_budget_exhausted(calls_made: int, max_calls: int) -> None:
    """Print budget exhaustion message."""
    print("\n" + "=" * 60)
    print("LIVE GEMINI BUDGET EXHAUSTED")
    print(f"Calls made: {calls_made} / {max_calls}")
    print("This run terminated safely to prevent non-deterministic behavior.")
    print("=" * 60 + "\n")


# ============================================
# VALIDATION MODE GUARD (Phase 8)
# ============================================

_VALIDATION_ALREADY_RUN = False
_VALIDATION_LOCK = threading.Lock()


class ValidationModeExhaustedError(Exception):
    """Raised when validation mode has already been run in this process."""
    pass


def enforce_validation_single_run() -> bool:
    """
    Enforce that validation mode runs only once per process.
    
    Returns:
        True if this is the first validation run
        
    Raises:
        ValidationModeExhaustedError: If already run
    """
    global _VALIDATION_ALREADY_RUN
    
    with _VALIDATION_LOCK:
        if _VALIDATION_ALREADY_RUN:
            raise ValidationModeExhaustedError(
                "VALIDATION MODE IS SINGLE-RUN ONLY\n"
                "Restart the process to validate again."
            )
        _VALIDATION_ALREADY_RUN = True
        return True


def reset_validation_guard() -> None:
    """
    Reset validation guard.
    
    WARNING: Only for testing. Never call in production.
    """
    global _VALIDATION_ALREADY_RUN
    
    with _VALIDATION_LOCK:
        _VALIDATION_ALREADY_RUN = False


def enforce_single_run(run_id: str = "default") -> bool:
    """
    Convenience function to enforce single live run.
    
    This should be called FIRST before any other logic in --live mode.
    
    Args:
        run_id: Unique identifier for this run
        
    Returns:
        True if run acquired successfully
        
    Raises:
        LiveModeViolation: If already run
    """
    guard = get_live_mode_guard()
    return guard.acquire_run(run_id)


def is_live_mode_available() -> bool:
    """Check if a live run can be started."""
    guard = get_live_mode_guard()
    return guard.is_available()


def print_live_mode_blocked_message() -> None:
    """Print message when live mode is blocked."""
    print("\n" + "=" * 60)
    print("LIVE MODE IS SINGLE-RUN ONLY")
    print("Restart the process to execute again.")
    print("=" * 60 + "\n")

