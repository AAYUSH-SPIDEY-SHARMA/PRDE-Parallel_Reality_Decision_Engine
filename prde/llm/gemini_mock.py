"""
PRDE Gemini Mock Client — Phase 8 Enhanced
Mock-First Quota-Safe Architecture

Features:
- Deterministic mock responses
- Multiple mock profiles (success AND failure shapes)
- Mirrors real Gemini response structure exactly
- Zero API calls during testing

CRITICAL: Mock must simulate BOTH success AND failure modes.
If mock can trigger a bug, live Gemini will eventually do it.
"""

import json
import uuid
import hashlib
from typing import Optional, Dict, Any, List
from pathlib import Path
from enum import Enum

from prde.llm.gemini_client import (
    PRDELLMClient,
    LLMResponse,
    ThinkingLevel,
    MissingThoughtSignatureError,
    SchemaValidationError
)
from prde.llm.rate_limit import RateLimitGuard


# Mock model identifier
MOCK_MODEL_NAME = "gemini-3-pro-preview-mock"

# Path to fixtures
FIXTURES_PATH = Path(__file__).parent.parent.parent / "tests" / "fixtures" / "gemini"


class MockProfile(Enum):
    """
    Mock response profiles for testing different scenarios.
    
    VALID profiles should pass all validators.
    INVALID profiles should FAIL preflight.
    """
    # Valid profiles (should pass all validators)
    VALID_BASELINE = "valid_baseline"
    VALID_OPTIMISTIC = "valid_optimistic"
    VALID_PESSIMISTIC = "valid_pessimistic"
    VALID_ARRAY_PREMISE = "valid_array_premise"
    VALID_EDGE_WEIGHTS = "valid_edge_weights"
    
    # Invalid profiles (MUST fail preflight)
    INVALID_MISSING_SIGNATURE = "invalid_missing_signature"
    INVALID_MISSING_CLAIM = "invalid_missing_claim"
    INVALID_BAD_WEIGHT = "invalid_bad_weight"
    INVALID_BAD_TYPE = "invalid_bad_type"
    INVALID_MALFORMED_JSON = "invalid_malformed_json"


# Pre-defined mock responses for each profile
MOCK_RESPONSES: Dict[str, Dict[str, Any]] = {
    # ============================================
    # VALID PROFILES (Must pass all validators)
    # ============================================
    
    MockProfile.VALID_BASELINE.value: {
        "argument_id": "mock-arg-baseline-001",
        "agent_id": "agent-baseline",
        "turn_index": 1,
        "type": "SUPPORT",
        "target_argument_id": None,
        "claim": "Nuclear energy provides reliable baseload power with minimal carbon emissions.",
        "premise_source": "World model axiom: Energy demands increase at 4% annually",
        "weight": 0.72,
        "thought_signature": "mock-sig-baseline-r1-abc123"
    },
    
    MockProfile.VALID_OPTIMISTIC.value: {
        "argument_id": "mock-arg-optimistic-001",
        "agent_id": "agent-optimistic",
        "turn_index": 1,
        "type": "SUPPORT",
        "target_argument_id": None,
        "claim": "Technology advances will reduce costs significantly by 2030.",
        "premise_source": "World model axiom: Private investment exceeds government funding",
        "weight": 0.85,
        "thought_signature": "mock-sig-optimistic-r1-def456"
    },
    
    MockProfile.VALID_PESSIMISTIC.value: {
        "argument_id": "mock-arg-pessimistic-001",
        "agent_id": "agent-pessimistic",
        "turn_index": 1,
        "type": "ATTACK",
        "target_argument_id": "mock-arg-baseline-001",
        "claim": "Regulatory delays will push costs 40% higher than projected.",
        "premise_source": "World model axiom: EIA projects flat energy policy 2025-2040",
        "weight": 0.68,
        "thought_signature": "mock-sig-pessimistic-r1-ghi789"
    },
    
    # CRITICAL: Array format for premise_source (caught real bug!)
    MockProfile.VALID_ARRAY_PREMISE.value: {
        "argument_id": "mock-arg-array-001",
        "agent_id": "agent-baseline",
        "turn_index": 2,
        "type": "SUPPORT",
        "target_argument_id": None,
        "claim": "Multiple factors support the investment decision.",
        "premise_source": [
            "Capital costs rise due to perceived risk premium",
            "Regulatory gridlock delays all major projects",
            "Public opposition blocks multiple project sites"
        ],
        "weight": 0.75,
        "thought_signature": "mock-sig-array-r2-jkl012"
    },
    
    # Edge case weights (0.0 and 1.0 are valid boundaries)
    MockProfile.VALID_EDGE_WEIGHTS.value: {
        "argument_id": "mock-arg-edge-001",
        "agent_id": "agent-baseline",
        "turn_index": 1,
        "type": "SUPPORT",
        "target_argument_id": None,
        "claim": "Edge case with boundary weight value.",
        "premise_source": "Axiom test",
        "weight": 1.0,  # Maximum valid weight
        "thought_signature": "mock-sig-edge-mno345"
    },
    
    # ============================================
    # INVALID PROFILES (MUST fail preflight)
    # ============================================
    
    MockProfile.INVALID_MISSING_SIGNATURE.value: {
        "argument_id": "mock-arg-nosig-001",
        "agent_id": "agent-baseline",
        "turn_index": 1,
        "type": "SUPPORT",
        "target_argument_id": None,
        "claim": "This response has no thought signature.",
        "premise_source": "Missing signature test",
        "weight": 0.5,
        # NOTE: thought_signature intentionally missing!
    },
    
    MockProfile.INVALID_MISSING_CLAIM.value: {
        "argument_id": "mock-arg-noclaim-001",
        "agent_id": "agent-baseline",
        "turn_index": 1,
        "type": "SUPPORT",
        "target_argument_id": None,
        # NOTE: claim intentionally missing!
        "premise_source": "Missing claim test",
        "weight": 0.5,
        "thought_signature": "mock-sig-noclaim-pqr678"
    },
    
    MockProfile.INVALID_BAD_WEIGHT.value: {
        "argument_id": "mock-arg-badweight-001",
        "agent_id": "agent-baseline",
        "turn_index": 1,
        "type": "SUPPORT",
        "target_argument_id": None,
        "claim": "This has an invalid weight > 1.0",
        "premise_source": "Bad weight test",
        "weight": 1.5,  # INVALID: weight must be 0.0-1.0
        "thought_signature": "mock-sig-badweight-stu901"
    },
    
    MockProfile.INVALID_BAD_TYPE.value: {
        "argument_id": "mock-arg-badtype-001",
        "agent_id": "agent-baseline",
        "turn_index": 1,
        "type": "NEUTRAL",  # INVALID: must be SUPPORT or ATTACK
        "target_argument_id": None,
        "claim": "This has an invalid type field.",
        "premise_source": "Bad type test",
        "weight": 0.5,
        "thought_signature": "mock-sig-badtype-vwx234"
    },
    
    MockProfile.INVALID_MALFORMED_JSON.value: {
        "_error": "This represents a malformed JSON response",
        # Missing required structure
    },
}


class GeminiMockClient(PRDELLMClient):
    """
    Deterministic mock client for testing.
    
    Features:
    - Returns predefined fixtures with realistic edge cases
    - No randomness (deterministic by design)
    - Mirrors live response structure exactly
    - Includes mock thought signatures
    - Supports multiple profiles for testing failure modes
    
    Usage:
        # For normal mock testing (rotates through agents)
        client = GeminiMockClient(role_name="baseline")
        
        # For testing specific failure modes
        client = GeminiMockClient(profile=MockProfile.INVALID_BAD_WEIGHT)
    """
    
    def __init__(
        self, 
        role_name: str = "baseline",
        profile: Optional[MockProfile] = None
    ):
        """
        Initialize mock client.
        
        Args:
            role_name: Agent role for fixture selection
            profile: Optional specific mock profile to use
        """
        self._call_count = 0
        self._rate_guard = RateLimitGuard()
        self._role_name = role_name
        self._profile = profile
        self._fixtures = self._load_fixtures()
        self._validators_exercised: List[str] = []
    
    def _load_fixtures(self) -> Dict[str, Any]:
        """Load fixtures from disk if available."""
        fixtures = {}
        
        if FIXTURES_PATH.exists():
            for fixture_file in FIXTURES_PATH.glob("*.json"):
                try:
                    with open(fixture_file, "r") as f:
                        fixtures[fixture_file.stem] = json.load(f)
                except (json.JSONDecodeError, IOError):
                    pass
        
        return fixtures
    
    def _generate_mock_signature(self, call_count: int) -> str:
        """Generate deterministic mock thought signature."""
        return f"mock-sig-{self._role_name}-call-{call_count}"
    
    def _get_mock_response(self, schema: dict) -> Dict[str, Any]:
        """
        Get mock response based on profile or schema.
        
        Priority:
        1. Specific profile if set
        2. Role-based selection
        3. Schema-based generation
        """
        # If specific profile is set, use it
        if self._profile:
            return MOCK_RESPONSES.get(self._profile.value, {}).copy()
        
        # Role-based mapping
        role_profile_map = {
            "baseline": MockProfile.VALID_BASELINE,
            "optimistic": MockProfile.VALID_OPTIMISTIC,
            "pessimistic": MockProfile.VALID_PESSIMISTIC,
            "default": MockProfile.VALID_BASELINE,
        }
        
        # Use array premise on even calls to test edge case
        if self._call_count > 0 and self._call_count % 2 == 0:
            base_response = MOCK_RESPONSES[MockProfile.VALID_ARRAY_PREMISE.value].copy()
        else:
            profile = role_profile_map.get(self._role_name, MockProfile.VALID_BASELINE)
            base_response = MOCK_RESPONSES[profile.value].copy()
        
        # Update with call-specific values
        base_response["argument_id"] = f"mock-arg-{self._role_name}-{self._call_count:03d}"
        base_response["agent_id"] = f"agent-{self._role_name}"
        base_response["turn_index"] = (self._call_count // 3) + 1  # Simulate turns
        base_response["thought_signature"] = self._generate_mock_signature(self._call_count)
        
        return base_response
    
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        thinking_level: ThinkingLevel,
        previous_thought_signature: Optional[str] = None
    ) -> LLMResponse:
        """
        Generate deterministic mock response.
        
        Args:
            system_prompt: System-level instructions (logged but not used)
            user_prompt: User-level input (logged but not used)
            schema: JSON schema for response generation
            thinking_level: Reasoning depth (logged but not used)
            previous_thought_signature: Prior thought state (logged)
            
        Returns:
            LLMResponse with deterministic content
        """
        # Check rate limit for parity with live client
        self._rate_guard.check()
        self._call_count += 1
        
        # Get mock response
        response_json = self._get_mock_response(schema)
        
        # Extract thought signature (may be missing in invalid profiles!)
        thought_signature = response_json.get(
            "thought_signature", 
            self._generate_mock_signature(self._call_count)
        )
        
        # For invalid_missing_signature profile, return None signature
        if self._profile == MockProfile.INVALID_MISSING_SIGNATURE:
            thought_signature = None
        
        return LLMResponse(
            content=response_json,
            thought_signature=thought_signature,
            raw_response=None,
            call_id=f"mock-call-{self._call_count}"
        )
    
    def get_model_name(self) -> str:
        """Return the mock model identifier."""
        return MOCK_MODEL_NAME
    
    def get_call_count(self) -> int:
        """Return total calls made in this session."""
        return self._call_count
    
    def get_rate_limit_stats(self) -> dict:
        """Return rate limit usage statistics."""
        return self._rate_guard.get_stats()
    
    def record_validator_exercised(self, validator_name: str) -> None:
        """Record that a validator was exercised (for coverage check)."""
        if validator_name not in self._validators_exercised:
            self._validators_exercised.append(validator_name)
    
    def get_validators_exercised(self) -> List[str]:
        """Return list of validators that were exercised."""
        return self._validators_exercised.copy()


def get_all_valid_profiles() -> List[MockProfile]:
    """Return all valid mock profiles for testing."""
    return [
        MockProfile.VALID_BASELINE,
        MockProfile.VALID_OPTIMISTIC,
        MockProfile.VALID_PESSIMISTIC,
        MockProfile.VALID_ARRAY_PREMISE,
        MockProfile.VALID_EDGE_WEIGHTS,
    ]


def get_all_invalid_profiles() -> List[MockProfile]:
    """Return all invalid mock profiles for preflight failure testing."""
    return [
        MockProfile.INVALID_MISSING_SIGNATURE,
        MockProfile.INVALID_MISSING_CLAIM,
        MockProfile.INVALID_BAD_WEIGHT,
        MockProfile.INVALID_BAD_TYPE,
        MockProfile.INVALID_MALFORMED_JSON,
    ]
