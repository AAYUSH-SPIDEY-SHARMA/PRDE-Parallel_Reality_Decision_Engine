"""
PRDE LLM Client Abstraction
Phase 7A / Gemini Integration Layer

Core abstractions for dual-mode LLM execution:
- PRDELLMClient: Abstract base class
- LLMResponse: Structured response container
- ThinkingLevel: Architecture-locked reasoning depth

CRITICAL: thinking_level is NOT configurable by user, env, or CLI.
This is an architectural safety constraint per Phase 7A.

Author: PRDE Team
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Any, Optional
import json


class ThinkingLevel(Enum):
    """
    Gemini 3 thinking depth levels.
    
    ARCHITECTURE-LOCKED per Phase 7A.
    NOT configurable by user, env, or CLI.
    """
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# thinking_level is architecture-locked per Phase 7A
# This mapping is INTERNAL ONLY - no external configuration allowed
THINKING_LEVEL_POLICY: Dict[str, ThinkingLevel] = {
    "decision_compiler": ThinkingLevel.LOW,
    "world_generator": ThinkingLevel.HIGH,
    "adversarial_agent": ThinkingLevel.HIGH,
    "synthesizer": ThinkingLevel.MEDIUM,
}


@dataclass
class LLMResponse:
    """
    Structured response from LLM.
    
    Attributes:
        content: Validated JSON content matching requested schema
        thought_signature: Gemini thought signature for state persistence
        raw_response: Original response object for debugging
        call_id: Unique identifier for this call
    """
    content: Dict[str, Any]
    thought_signature: str  # REQUIRED - extracted from response
    raw_response: Any = field(default=None, repr=False)
    call_id: str = ""


class MissingThoughtSignatureError(Exception):
    """
    Raised when Gemini response lacks thought signature.
    
    PRDE rejects any Gemini response that does not emit a thought signature,
    as state persistence is a correctness requirement.
    """
    pass


class SchemaValidationError(Exception):
    """
    Raised when response does not match expected schema.
    
    No retries allowed - run must abort.
    """
    pass


class PRDELLMClient(ABC):
    """
    Abstract base class for PRDE LLM clients.
    
    Provides unified interface for:
    - GeminiLiveClient (real API)
    - GeminiMockClient (deterministic fixtures)
    
    The generate() method is the ONLY entry point for LLM calls.
    """
    
    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        thinking_level: ThinkingLevel,
        previous_thought_signature: Optional[str] = None
    ) -> LLMResponse:
        """
        Generate structured JSON response from LLM.
        
        Args:
            system_prompt: System-level instructions (role, constraints)
            user_prompt: User-level input (query, context)
            schema: JSON schema for response validation
            thinking_level: Reasoning depth (architecture-locked)
            previous_thought_signature: Prior thought state for propagation
            
        Returns:
            LLMResponse with validated content and new thought signature
            
        Raises:
            MissingThoughtSignatureError: If response lacks signature
            SchemaValidationError: If response doesn't match schema
            RateLimitExceeded: If call limit exceeded
        """
        pass
    
    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model identifier."""
        pass
    
    @abstractmethod
    def get_call_count(self) -> int:
        """Return total calls made in this session."""
        pass


def get_thinking_level(module_name: str) -> ThinkingLevel:
    """
    Get architecture-locked thinking level for a module.
    
    Args:
        module_name: One of: decision_compiler, world_generator, 
                     adversarial_agent, synthesizer
                     
    Returns:
        ThinkingLevel for the module
        
    Raises:
        ValueError: If module_name is not recognized
    """
    if module_name not in THINKING_LEVEL_POLICY:
        raise ValueError(
            f"Unknown module: {module_name}. "
            f"Valid modules: {list(THINKING_LEVEL_POLICY.keys())}"
        )
    return THINKING_LEVEL_POLICY[module_name]
