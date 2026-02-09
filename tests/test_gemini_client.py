"""
PRDE Gemini Client Tests
Phase 7A / Test Suite

Tests for:
- PRDELLMClient abstraction
- ThinkingLevel policy
- GeminiMockClient
- RateLimitGuard
- Mode switching
"""

import pytest
import os
from unittest.mock import patch

from prde.llm import (
    PRDELLMClient,
    LLMResponse,
    ThinkingLevel,
    GeminiMockClient,
    RateLimitGuard,
    RateLimitExceeded,
    MissingThoughtSignatureError,
    SchemaValidationError,
    get_client,
    get_llm_mode,
    get_thinking_level,
    is_mock_mode,
    is_live_mode,
    THINKING_LEVEL_POLICY,
    MODE_MOCK,
    MODE_GEMINI,
    LLM_MODE_ENV_VAR
)


# =============================================================================
# ThinkingLevel Tests
# =============================================================================

class TestThinkingLevel:
    """Tests for ThinkingLevel enum."""
    
    def test_low_level_exists(self):
        """LOW thinking level exists."""
        assert ThinkingLevel.LOW.value == "low"
    
    def test_medium_level_exists(self):
        """MEDIUM thinking level exists."""
        assert ThinkingLevel.MEDIUM.value == "medium"
    
    def test_high_level_exists(self):
        """HIGH thinking level exists."""
        assert ThinkingLevel.HIGH.value == "high"


class TestThinkingLevelPolicy:
    """Tests for architecture-locked thinking level policy."""
    
    def test_decision_compiler_uses_low(self):
        """Decision compiler uses LOW."""
        assert get_thinking_level("decision_compiler") == ThinkingLevel.LOW
    
    def test_world_generator_uses_high(self):
        """World generator uses HIGH."""
        assert get_thinking_level("world_generator") == ThinkingLevel.HIGH
    
    def test_adversarial_agent_uses_high(self):
        """Adversarial agent uses HIGH."""
        assert get_thinking_level("adversarial_agent") == ThinkingLevel.HIGH
    
    def test_synthesizer_uses_medium(self):
        """Synthesizer uses MEDIUM."""
        assert get_thinking_level("synthesizer") == ThinkingLevel.MEDIUM
    
    def test_unknown_module_raises_error(self):
        """Unknown module raises ValueError."""
        with pytest.raises(ValueError):
            get_thinking_level("unknown_module")
    
    def test_policy_has_four_modules(self):
        """Policy covers exactly 4 modules."""
        assert len(THINKING_LEVEL_POLICY) == 4


# =============================================================================
# LLMResponse Tests
# =============================================================================

class TestLLMResponse:
    """Tests for LLMResponse dataclass."""
    
    def test_response_requires_content(self):
        """Response has content field."""
        response = LLMResponse(
            content={"key": "value"},
            thought_signature="sig-123"
        )
        assert response.content == {"key": "value"}
    
    def test_response_requires_thought_signature(self):
        """Response has thought_signature field."""
        response = LLMResponse(
            content={},
            thought_signature="sig-abc"
        )
        assert response.thought_signature == "sig-abc"
    
    def test_response_has_optional_raw_response(self):
        """Response can have raw_response."""
        response = LLMResponse(
            content={},
            thought_signature="sig",
            raw_response={"raw": True}
        )
        assert response.raw_response == {"raw": True}


# =============================================================================
# RateLimitGuard Tests
# =============================================================================

class TestRateLimitGuard:
    """Tests for rate limit enforcement."""
    
    def test_max_calls_is_30(self):
        """Max calls per run is 30."""
        guard = RateLimitGuard()
        assert guard.MAX_CALLS_PER_RUN == 30
    
    def test_initial_count_is_zero(self):
        """Initial call count is 0."""
        guard = RateLimitGuard()
        assert guard.call_count == 0
    
    def test_check_increments_count(self):
        """check() increments call count."""
        guard = RateLimitGuard()
        guard.check()
        assert guard.call_count == 1
    
    def test_multiple_checks_increment(self):
        """Multiple checks increment correctly."""
        guard = RateLimitGuard()
        for _ in range(5):
            guard.check()
        assert guard.call_count == 5
    
    def test_exceeding_limit_raises(self):
        """Exceeding limit raises RateLimitExceeded."""
        guard = RateLimitGuard()
        guard.call_count = 30  # At limit
        
        with pytest.raises(RateLimitExceeded):
            guard.check()
    
    def test_get_remaining(self):
        """get_remaining() returns correct value."""
        guard = RateLimitGuard()
        guard.call_count = 10
        assert guard.get_remaining() == 20
    
    def test_reset_clears_count(self):
        """reset() clears call count."""
        guard = RateLimitGuard()
        guard.call_count = 15
        guard.reset()
        assert guard.call_count == 0


# =============================================================================
# GeminiMockClient Tests
# =============================================================================

class TestGeminiMockClient:
    """Tests for mock Gemini client."""
    
    def test_mock_client_is_prde_llm_client(self):
        """Mock client implements PRDELLMClient."""
        client = GeminiMockClient()
        assert isinstance(client, PRDELLMClient)
    
    def test_mock_model_name(self):
        """Mock client has correct model name."""
        client = GeminiMockClient()
        assert "mock" in client.get_model_name().lower()
    
    def test_mock_returns_llm_response(self):
        """Mock generate returns LLMResponse."""
        client = GeminiMockClient()
        schema = {"type": "object", "properties": {}}
        
        response = client.generate(
            system_prompt="test",
            user_prompt="test",
            schema=schema,
            thinking_level=ThinkingLevel.LOW
        )
        
        assert isinstance(response, LLMResponse)
    
    def test_mock_includes_thought_signature(self):
        """Mock response includes thought signature."""
        client = GeminiMockClient()
        schema = {"type": "object", "properties": {}}
        
        response = client.generate(
            system_prompt="test",
            user_prompt="test",
            schema=schema,
            thinking_level=ThinkingLevel.HIGH
        )
        
        assert response.thought_signature is not None
        assert len(response.thought_signature) > 0
    
    def test_mock_increments_call_count(self):
        """Mock client increments call count."""
        client = GeminiMockClient()
        schema = {"type": "object", "properties": {}}
        
        assert client.get_call_count() == 0
        
        client.generate(
            system_prompt="test",
            user_prompt="test",
            schema=schema,
            thinking_level=ThinkingLevel.LOW
        )
        
        assert client.get_call_count() == 1
    
    def test_mock_respects_rate_limit(self):
        """Mock client enforces rate limit."""
        client = GeminiMockClient()
        client._rate_guard.call_count = 30
        
        schema = {"type": "object", "properties": {}}
        
        with pytest.raises(RateLimitExceeded):
            client.generate(
                system_prompt="test",
                user_prompt="test",
                schema=schema,
                thinking_level=ThinkingLevel.LOW
            )
    
    def test_mock_deterministic_signature(self):
        """Mock signatures are deterministic."""
        client1 = GeminiMockClient(role_name="baseline")
        client2 = GeminiMockClient(role_name="baseline")
        
        schema = {"type": "object", "properties": {}}
        
        response1 = client1.generate(
            system_prompt="test",
            user_prompt="test",
            schema=schema,
            thinking_level=ThinkingLevel.LOW
        )
        
        response2 = client2.generate(
            system_prompt="test",
            user_prompt="test",
            schema=schema,
            thinking_level=ThinkingLevel.LOW
        )
        
        # Same role, same call count → same signature
        assert response1.thought_signature == response2.thought_signature


# =============================================================================
# Mode Switching Tests
# =============================================================================

class TestModeSwitch:
    """Tests for PRDE_LLM_MODE environment variable."""
    
    def test_default_mode_is_mock(self):
        """Default mode is mock."""
        with patch.dict(os.environ, {}, clear=True):
            # Remove env var if present
            os.environ.pop(LLM_MODE_ENV_VAR, None)
            assert get_llm_mode() == MODE_MOCK
    
    def test_mock_mode_explicit(self):
        """Explicit mock mode works."""
        with patch.dict(os.environ, {LLM_MODE_ENV_VAR: "mock"}):
            assert get_llm_mode() == MODE_MOCK
    
    def test_gemini_mode(self):
        """Gemini mode works."""
        with patch.dict(os.environ, {LLM_MODE_ENV_VAR: "gemini"}):
            assert get_llm_mode() == MODE_GEMINI
    
    def test_invalid_mode_raises(self):
        """Invalid mode raises error."""
        with patch.dict(os.environ, {LLM_MODE_ENV_VAR: "gpt"}):
            with pytest.raises(ValueError):
                get_llm_mode()
    
    def test_get_client_returns_mock_by_default(self):
        """get_client returns mock by default."""
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop(LLM_MODE_ENV_VAR, None)
            client = get_client()
            assert isinstance(client, GeminiMockClient)
    
    def test_is_mock_mode(self):
        """is_mock_mode() works."""
        with patch.dict(os.environ, {LLM_MODE_ENV_VAR: "mock"}):
            assert is_mock_mode() is True
            assert is_live_mode() is False


# =============================================================================
# Exception Tests
# =============================================================================

class TestExceptions:
    """Tests for custom exceptions."""
    
    def test_missing_thought_signature_error(self):
        """MissingThoughtSignatureError exists."""
        err = MissingThoughtSignatureError("Missing signature")
        assert "Missing signature" in str(err)
    
    def test_schema_validation_error(self):
        """SchemaValidationError exists."""
        err = SchemaValidationError("Schema mismatch")
        assert "Schema mismatch" in str(err)
    
    def test_rate_limit_exceeded_has_counts(self):
        """RateLimitExceeded includes counts."""
        err = RateLimitExceeded("Limit hit", call_count=30, max_calls=30)
        assert err.call_count == 30
        assert err.max_calls == 30
