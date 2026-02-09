"""
PRDE Rate Limit Guard
Phase 7A / Gemini Integration Layer

Enforces hard limits on LLM calls per run.
No backoff, no retry - abort on exceed.

This protects:
- API costs
- Brute-force prevention
- Determinism
"""

from typing import Optional
from dataclasses import dataclass, field
from datetime import datetime


class RateLimitExceeded(Exception):
    """
    Raised when LLM call limit is exceeded.
    
    Run must abort with FAILED_UNCERTAIN.
    NO retries allowed.
    """
    def __init__(self, message: str, call_count: int, max_calls: int):
        super().__init__(message)
        self.call_count = call_count
        self.max_calls = max_calls


@dataclass
class RateLimitGuard:
    """
    Enforces hard limit on LLM calls per PRDE run.
    
    Configuration:
        MAX_CALLS_PER_RUN = 30 (HARD LIMIT)
    
    Behavior:
        - Each check() increments counter
        - Exceeding limit raises RateLimitExceeded
        - No backoff, no retry, immediate abort
    
    Usage:
        guard = RateLimitGuard()
        guard.check()  # Call before each LLM request
    """
    
    MAX_CALLS_PER_RUN: int = 30  # HARD LIMIT - not configurable
    
    call_count: int = field(default=0, init=False)
    _start_time: datetime = field(default_factory=datetime.now, init=False)
    
    def check(self) -> None:
        """
        Check if another call is allowed.
        
        Raises:
            RateLimitExceeded: If limit would be exceeded
        """
        if self.call_count >= self.MAX_CALLS_PER_RUN:
            raise RateLimitExceeded(
                f"Rate limit exceeded: {self.call_count}/{self.MAX_CALLS_PER_RUN} calls. "
                f"Abort run, no retry.",
                call_count=self.call_count,
                max_calls=self.MAX_CALLS_PER_RUN
            )
        self.call_count += 1
    
    def get_remaining(self) -> int:
        """Return remaining calls allowed."""
        return max(0, self.MAX_CALLS_PER_RUN - self.call_count)
    
    def get_usage_fraction(self) -> float:
        """Return fraction of limit used (0.0 to 1.0)."""
        return self.call_count / self.MAX_CALLS_PER_RUN
    
    def reset(self) -> None:
        """
        Reset counter for new run.
        
        WARNING: Only call between independent PRDE runs.
        """
        self.call_count = 0
        self._start_time = datetime.now()
    
    def get_stats(self) -> dict:
        """Return usage statistics."""
        return {
            "call_count": self.call_count,
            "max_calls": self.MAX_CALLS_PER_RUN,
            "remaining": self.get_remaining(),
            "usage_fraction": self.get_usage_fraction(),
            "start_time": self._start_time.isoformat()
        }


# ============================================
# MODEL-SPECIFIC RATE LIMITS (Phase 8)
# ============================================

# Free tier limits per model
MODEL_LIMITS = {
    "gemini-2.0-flash": {
        "per_minute": 15,
        "per_day": 1500,  # Best free tier option
    },
    "gemini-2.0-flash-lite": {
        "per_minute": 30,
        "per_day": 1500,
    },
    "gemini-2.5-flash": {
        "per_minute": 5,
        "per_day": 20,
    },
    "gemini-2.5-pro": {
        "per_minute": 2,
        "per_day": 50,
    },
    "gemini-3-pro-preview": {
        "per_minute": 5,
        "per_day": 100,
    },
    "gemini-3-flash-preview": {
        "per_minute": 10,
        "per_day": 500,
    },
    # Default for unknown models
    "default": {
        "per_minute": 2,
        "per_day": 10,
    }
}


def get_model_limits(model_name: str) -> dict:
    """
    Get rate limits for a specific model.
    
    Args:
        model_name: Name of the Gemini model
        
    Returns:
        Dict with per_minute and per_day limits
    """
    return MODEL_LIMITS.get(model_name, MODEL_LIMITS["default"])


def estimate_calls(num_agents: int, rounds: int) -> int:
    """
    Estimate API calls needed for a PRDE run.
    
    Call Breakdown:
    - Each agent makes 2 calls per round (argument + response)
    - Final verdict: 1 call
    - SPRT: 0 calls (pure Python on existing weights)
    
    Formula: num_agents × rounds × 2 + 1
    
    Args:
        num_agents: Number of PRDE agents
        rounds: Number of debate rounds
        
    Returns:
        Estimated total API calls
    """
    # 3 agents × 5 rounds × 2 calls + 1 final = 31 calls
    return num_agents * rounds * 2 + 1


def can_complete_run(
    model_name: str, 
    num_agents: int = 3, 
    rounds: int = 5
) -> bool:
    """
    Check if a full PRDE run can complete within quota.
    
    CRITICAL: Abort before starting if quota is insufficient.
    
    Args:
        model_name: Gemini model name
        num_agents: Number of PRDE agents
        rounds: Number of debate rounds
        
    Returns:
        True if sufficient quota exists
    """
    limits = get_model_limits(model_name)
    estimated = estimate_calls(num_agents, rounds)
    
    return estimated <= limits["per_day"]


def get_quota_status(
    model_name: str,
    num_agents: int = 3,
    rounds: int = 5
) -> dict:
    """
    Get detailed quota status for a model.
    
    Returns dict with:
    - model_name
    - per_minute limit
    - per_day limit
    - estimated_calls
    - can_complete
    """
    limits = get_model_limits(model_name)
    estimated = estimate_calls(num_agents, rounds)
    
    return {
        "model_name": model_name,
        "per_minute": limits["per_minute"],
        "per_day": limits["per_day"],
        "estimated_calls": estimated,
        "can_complete": estimated <= limits["per_day"],
        "deficit": max(0, estimated - limits["per_day"])
    }


def print_quota_warning(
    model_name: str,
    num_agents: int = 3,
    rounds: int = 5
) -> bool:
    """
    Print quota warning if insufficient.
    
    Returns:
        True if sufficient quota, False if aborting
    """
    status = get_quota_status(model_name, num_agents, rounds)
    
    if status["can_complete"]:
        print(f"✓ Quota check: {status['estimated_calls']} calls needed, "
              f"{status['per_day']}/day available")
        return True
    else:
        print("\n" + "=" * 60)
        print("ABORTING: Insufficient Gemini quota for full PRDE run")
        print(f"Estimated calls: {status['estimated_calls']}")
        print(f"Available per day: {status['per_day']}")
        print(f"Deficit: {status['deficit']} calls")
        print("=" * 60 + "\n")
        return False

