"""
PRDE LLM Module
Phase 7A / Gemini Integration Layer

Dual-mode LLM execution layer:
- PRDE_LLM_MODE=mock  → GeminiMockClient (tests, CI)
- PRDE_LLM_MODE=gemini → GeminiLiveClient (live demo)

Default: mock mode for safety.
"""

import os
from typing import Union

from prde.llm.gemini_client import (
    PRDELLMClient,
    LLMResponse,
    ThinkingLevel,
    MissingThoughtSignatureError,
    SchemaValidationError,
    get_thinking_level,
    THINKING_LEVEL_POLICY
)
from prde.llm.rate_limit import (
    RateLimitGuard,
    RateLimitExceeded
)
from prde.llm.gemini_mock import GeminiMockClient
from prde.llm.prompts import (
    CanonicalPrompt,
    PromptModule,
    get_prompt,
    get_all_fingerprints,
    get_frozen_fingerprints,
    verify_fingerprints,
    PROMPT_REGISTRY,
    FROZEN_FINGERPRINTS
)
from prde.llm.live_guard import (
    LiveModeGuard,
    LiveModeViolation,
    BudgetExhausted,
    LiveModeState,
    get_live_mode_guard,
    reset_live_mode_guard,
    print_live_demo_disclosure,
    print_budget_exhausted
)


# Environment variable for mode switching
LLM_MODE_ENV_VAR = "PRDE_LLM_MODE"

# Valid modes
MODE_MOCK = "mock"
MODE_GEMINI = "gemini"

# Default mode (safe)
DEFAULT_MODE = MODE_MOCK


def get_llm_mode() -> str:
    """
    Get current LLM mode from environment.
    
    Returns:
        "mock" or "gemini"
    """
    mode = os.environ.get(LLM_MODE_ENV_VAR, DEFAULT_MODE).lower()
    
    if mode not in [MODE_MOCK, MODE_GEMINI]:
        raise ValueError(
            f"Invalid PRDE_LLM_MODE: {mode}. "
            f"Must be 'mock' or 'gemini'."
        )
    
    return mode


def get_client(role_name: str = "default") -> PRDELLMClient:
    """
    Factory function to get appropriate LLM client.
    
    Args:
        role_name: Agent role name for mock fixtures
        
    Returns:
        GeminiMockClient or GeminiLiveClient based on PRDE_LLM_MODE
    """
    mode = get_llm_mode()
    
    if mode == MODE_GEMINI:
        from prde.llm.gemini_live import GeminiLiveClient
        return GeminiLiveClient()
    else:
        return GeminiMockClient(role_name=role_name)


def is_live_mode() -> bool:
    """Check if running in live Gemini mode."""
    return get_llm_mode() == MODE_GEMINI


def is_mock_mode() -> bool:
    """Check if running in mock mode."""
    return get_llm_mode() == MODE_MOCK


__all__ = [
    # Core abstractions
    "PRDELLMClient",
    "LLMResponse",
    "ThinkingLevel",
    
    # Exceptions
    "MissingThoughtSignatureError",
    "SchemaValidationError",
    "RateLimitExceeded",
    
    # Rate limiting
    "RateLimitGuard",
    
    # Clients
    "GeminiMockClient",
    
    # Factory
    "get_client",
    "get_llm_mode",
    "is_live_mode",
    "is_mock_mode",
    
    # Thinking levels
    "get_thinking_level",
    "THINKING_LEVEL_POLICY",
    
    # Constants
    "LLM_MODE_ENV_VAR",
    "MODE_MOCK",
    "MODE_GEMINI",
]
