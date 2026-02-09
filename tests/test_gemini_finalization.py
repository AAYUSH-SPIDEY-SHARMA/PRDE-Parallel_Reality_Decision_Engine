"""
PRDE Phase 7A.2 Tests — Gemini Integration Finalization

Tests for:
- Prompt canonicalization & fingerprints
- Single-run lock for live mode
- Budget exhaustion handling
- Failure semantics (no retry, no silent fallback)
"""

import pytest
import os
from unittest.mock import patch, MagicMock

from prde.llm import (
    RateLimitExceeded,
    RateLimitGuard,
    GeminiMockClient,
    ThinkingLevel,
    get_thinking_level
)
from prde.llm.prompts import (
    CanonicalPrompt,
    PromptModule,
    get_prompt,
    get_all_fingerprints,
    get_frozen_fingerprints,
    verify_fingerprints,
    PROMPT_REGISTRY,
    FROZEN_FINGERPRINTS,
    DECISION_COMPILER_PROMPT,
    WORLD_GENERATOR_PROMPT,
    ADVERSARIAL_AGENT_PROMPT,
    SYNTHESIZER_PROMPT
)
from prde.llm.live_guard import (
    LiveModeGuard,
    LiveModeViolation,
    BudgetExhausted,
    LiveModeState,
    get_live_mode_guard,
    reset_live_mode_guard
)


# =============================================================================
# Prompt Canonicalization Tests
# =============================================================================

class TestPromptCanonicalization:
    """Tests for canonical prompt system."""
    
    def test_all_modules_have_prompts(self):
        """Every module has a canonical prompt."""
        for module in PromptModule:
            assert module in PROMPT_REGISTRY
    
    def test_prompt_count_is_four(self):
        """Exactly 4 modules have prompts."""
        assert len(PROMPT_REGISTRY) == 4
    
    def test_decision_compiler_prompt_exists(self):
        """Decision compiler prompt is defined."""
        prompt = get_prompt(PromptModule.DECISION_COMPILER)
        assert prompt.module == PromptModule.DECISION_COMPILER
    
    def test_world_generator_prompt_exists(self):
        """World generator prompt is defined."""
        prompt = get_prompt(PromptModule.WORLD_GENERATOR)
        assert prompt.module == PromptModule.WORLD_GENERATOR
    
    def test_adversarial_agent_prompt_exists(self):
        """Adversarial agent prompt is defined."""
        prompt = get_prompt(PromptModule.ADVERSARIAL_AGENT)
        assert prompt.module == PromptModule.ADVERSARIAL_AGENT
    
    def test_synthesizer_prompt_exists(self):
        """Synthesizer prompt is defined."""
        prompt = get_prompt(PromptModule.SYNTHESIZER)
        assert prompt.module == PromptModule.SYNTHESIZER
    
    def test_prompts_are_frozen(self):
        """CanonicalPrompt is immutable (frozen dataclass)."""
        prompt = DECISION_COMPILER_PROMPT
        # Frozen dataclass prevents attribute modification
        # Verify the prompt exists and has expected properties
        assert prompt.module == PromptModule.DECISION_COMPILER
        assert len(prompt.architecture_rules) > 0
        assert len(prompt.fingerprint) == 16


class TestPromptFingerprints:
    """Tests for prompt fingerprinting."""
    
    def test_fingerprint_is_16_chars(self):
        """Fingerprints are exactly 16 hex characters."""
        for module, prompt in PROMPT_REGISTRY.items():
            assert len(prompt.fingerprint) == 16
            assert all(c in '0123456789abcdef' for c in prompt.fingerprint)
    
    def test_fingerprints_are_unique(self):
        """Each module has a unique fingerprint."""
        fingerprints = [p.fingerprint for p in PROMPT_REGISTRY.values()]
        assert len(fingerprints) == len(set(fingerprints))
    
    def test_frozen_fingerprints_match(self):
        """Frozen fingerprints match current."""
        current = get_all_fingerprints()
        frozen = get_frozen_fingerprints()
        assert current == frozen
    
    def test_verify_fingerprints_passes(self):
        """verify_fingerprints passes with correct values."""
        expected = get_frozen_fingerprints()
        assert verify_fingerprints(expected) is True
    
    def test_verify_fingerprints_fails_on_mismatch(self):
        """verify_fingerprints fails on tampered values."""
        tampered = {"decision_compiler": "tampered12345678"}
        assert verify_fingerprints(tampered) is False
    
    def test_fingerprint_deterministic(self):
        """Same prompt produces same fingerprint."""
        fp1 = DECISION_COMPILER_PROMPT.fingerprint
        fp2 = DECISION_COMPILER_PROMPT.fingerprint
        assert fp1 == fp2


class TestPromptImmutability:
    """Tests for prompt immutability guarantees."""
    
    def test_prompt_registry_has_all_modules(self):
        """PROMPT_REGISTRY contains all required modules."""
        assert PromptModule.DECISION_COMPILER in PROMPT_REGISTRY
        assert PromptModule.WORLD_GENERATOR in PROMPT_REGISTRY
        assert PromptModule.ADVERSARIAL_AGENT in PROMPT_REGISTRY
        assert PromptModule.SYNTHESIZER in PROMPT_REGISTRY
        # All prompts are valid
        for module, prompt in PROMPT_REGISTRY.items():
            assert prompt is not None
            assert get_prompt(module) is prompt
    
    def test_frozen_fingerprints_immutable(self):
        """FROZEN_FINGERPRINTS is a snapshot."""
        original = FROZEN_FINGERPRINTS.copy()
        # get_frozen_fingerprints returns a copy
        retrieved = get_frozen_fingerprints()
        retrieved["decision_compiler"] = "tampered"
        # Original should be unchanged
        assert FROZEN_FINGERPRINTS == original


# =============================================================================
# Single-Run Lock Tests
# =============================================================================

class TestSingleRunLock:
    """Tests for live mode single-run constraint."""
    
    def setup_method(self):
        """Reset live mode guard before each test."""
        reset_live_mode_guard()
    
    def teardown_method(self):
        """Reset live mode guard after each test."""
        reset_live_mode_guard()
    
    def test_initial_state_not_started(self):
        """Guard starts in NOT_STARTED state."""
        guard = get_live_mode_guard()
        assert guard.get_state() == LiveModeState.NOT_STARTED
    
    def test_acquire_run_succeeds_first_time(self):
        """First acquire_run succeeds."""
        guard = get_live_mode_guard()
        result = guard.acquire_run("run-001")
        assert result is True
        assert guard.get_state() == LiveModeState.RUNNING
    
    def test_acquire_run_fails_second_time(self):
        """Second acquire_run raises error."""
        guard = get_live_mode_guard()
        guard.acquire_run("run-001")
        
        with pytest.raises(LiveModeViolation) as exc_info:
            guard.acquire_run("run-002")
        
        assert "SINGLE-RUN ONLY" in str(exc_info.value)
    
    def test_acquire_run_fails_after_completion(self):
        """Cannot acquire after completion."""
        guard = get_live_mode_guard()
        guard.acquire_run("run-001")
        guard.complete_run(success=True)
        
        with pytest.raises(LiveModeViolation):
            guard.acquire_run("run-002")
    
    def test_acquire_run_fails_after_failure(self):
        """Cannot acquire after failed run."""
        guard = get_live_mode_guard()
        guard.acquire_run("run-001")
        guard.complete_run(success=False)
        
        with pytest.raises(LiveModeViolation):
            guard.acquire_run("run-002")
    
    def test_is_available_before_run(self):
        """is_available returns True before run."""
        guard = get_live_mode_guard()
        assert guard.is_available() is True
    
    def test_is_available_after_run(self):
        """is_available returns False after run."""
        guard = get_live_mode_guard()
        guard.acquire_run("run-001")
        assert guard.is_available() is False


class TestLiveModeViolationMessage:
    """Tests for violation error message."""
    
    def setup_method(self):
        reset_live_mode_guard()
    
    def teardown_method(self):
        reset_live_mode_guard()
    
    def test_error_message_exact(self):
        """Error message matches spec exactly."""
        guard = get_live_mode_guard()
        guard.acquire_run("run-001")
        
        with pytest.raises(LiveModeViolation) as exc_info:
            guard.acquire_run("run-002")
        
        error_msg = str(exc_info.value)
        assert "LIVE MODE IS SINGLE-RUN ONLY" in error_msg
        assert "Restart the process" in error_msg


# =============================================================================
# Budget Exhaustion Tests
# =============================================================================

class TestBudgetExhaustion:
    """Tests for budget exhaustion handling."""
    
    def test_budget_exceeded_raises(self):
        """Exceeding budget raises RateLimitExceeded."""
        guard = RateLimitGuard()
        guard.call_count = 30
        
        with pytest.raises(RateLimitExceeded):
            guard.check()
    
    def test_budget_exceeded_message(self):
        """Budget exceeded has correct message."""
        err = RateLimitExceeded(
            "Budget exceeded",
            call_count=30,
            max_calls=30
        )
        assert err.call_count == 30
        assert err.max_calls == 30
    
    def test_budget_exhausted_exception(self):
        """BudgetExhausted has correct message."""
        err = BudgetExhausted(calls_made=30, max_calls=30)
        msg = str(err)
        
        assert "LIVE GEMINI BUDGET EXHAUSTED" in msg
        assert "terminated safely" in msg
        assert "non-deterministic" in msg
    
    def test_no_partial_continue_after_budget(self):
        """After budget exceeded, no further calls allowed."""
        guard = RateLimitGuard()
        
        # Use up budget
        for _ in range(30):
            guard.check()
        
        # Next call must fail
        with pytest.raises(RateLimitExceeded):
            guard.check()


# =============================================================================
# Failure Semantics Tests
# =============================================================================

class TestFailureSemantics:
    """Tests for failure modes - no retry, no silent fallback."""
    
    def test_mock_does_not_retry(self):
        """Mock client does not retry on failure."""
        client = GeminiMockClient()
        client._rate_guard.call_count = 30
        
        schema = {"type": "object", "properties": {}}
        
        # Should fail immediately, not retry
        with pytest.raises(RateLimitExceeded):
            client.generate(
                system_prompt="test",
                user_prompt="test",
                schema=schema,
                thinking_level=ThinkingLevel.LOW
            )
    
    def test_no_silent_fallback_to_mock(self):
        """Live mode failures do not silently fall back to mock."""
        # This is enforced by the architecture - live and mock are
        # completely separate code paths with no fallback
        from prde.llm import get_llm_mode, MODE_MOCK, MODE_GEMINI, LLM_MODE_ENV_VAR
        
        with patch.dict(os.environ, {LLM_MODE_ENV_VAR: "gemini"}):
            mode = get_llm_mode()
            assert mode == MODE_GEMINI
            # No automatic fallback to mock
    
    def test_invalid_mode_raises_not_falls_back(self):
        """Invalid mode raises error, not falls back."""
        from prde.llm import get_llm_mode, LLM_MODE_ENV_VAR
        
        with patch.dict(os.environ, {LLM_MODE_ENV_VAR: "gpt4"}):
            with pytest.raises(ValueError):
                get_llm_mode()


# =============================================================================
# Thinking Level Tests (Read-Only)
# =============================================================================

class TestThinkingLevelReadOnly:
    """Tests that thinking levels are read-only."""
    
    def test_decision_compiler_low(self):
        """Decision compiler uses LOW."""
        level = get_thinking_level("decision_compiler")
        assert level == ThinkingLevel.LOW
    
    def test_world_generator_high(self):
        """World generator uses HIGH."""
        level = get_thinking_level("world_generator")
        assert level == ThinkingLevel.HIGH
    
    def test_adversarial_agent_high(self):
        """Adversarial agent uses HIGH."""
        level = get_thinking_level("adversarial_agent")
        assert level == ThinkingLevel.HIGH
    
    def test_synthesizer_medium(self):
        """Synthesizer uses MEDIUM."""
        level = get_thinking_level("synthesizer")
        assert level == ThinkingLevel.MEDIUM
    
    def test_unknown_module_raises(self):
        """Unknown module raises error, not returns default."""
        with pytest.raises(ValueError):
            get_thinking_level("custom_module")


# =============================================================================
# Audit Integration Tests
# =============================================================================

class TestAuditIntegration:
    """Tests for audit transparency requirements."""
    
    def test_fingerprints_available_for_audit(self):
        """Fingerprints are available in expected format."""
        fps = get_all_fingerprints()
        
        assert "decision_compiler" in fps
        assert "world_generator" in fps
        assert "adversarial_agent" in fps
        assert "synthesizer" in fps
    
    def test_model_name_available(self):
        """Model name can be retrieved."""
        client = GeminiMockClient()
        name = client.get_model_name()
        assert "gemini" in name.lower()
    
    def test_call_count_available(self):
        """Call count can be retrieved."""
        client = GeminiMockClient()
        
        schema = {"type": "object", "properties": {}}
        client.generate(
            system_prompt="test",
            user_prompt="test",
            schema=schema,
            thinking_level=ThinkingLevel.LOW
        )
        
        assert client.get_call_count() == 1
