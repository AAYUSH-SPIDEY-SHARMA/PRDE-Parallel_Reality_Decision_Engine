"""
Phase 8 — No Live Leakage Tests
Mock-First Quota-Safe Architecture

Ensures:
- GeminiLiveClient cannot be instantiated outside live mode
- No hidden live calls from tests or submodules
- run_prde.py is the ONLY live entrypoint
"""

import pytest
import os
from unittest.mock import patch, MagicMock

from prde.llm import LLM_MODE_ENV_VAR, MODE_GEMINI


class TestNoLiveLeakage:
    """Test that live Gemini cannot be used outside proper context."""
    
    def test_mock_client_does_not_leak_to_live(self):
        """Mock client should never instantiate live client."""
        from prde.llm.gemini_mock import GeminiMockClient
        
        # Create mock client
        client = GeminiMockClient()
        
        # It should NOT be able to make real API calls
        assert "mock" in client.get_model_name().lower()
        assert client.get_call_count() == 0
    
    def test_live_client_not_in_mock_mode(self):
        """Live client should not be instantiated in mock mode."""
        # Ensure we're in mock mode
        os.environ.pop(LLM_MODE_ENV_VAR, None)
        
        # Import get_client
        from prde.llm import get_client
        
        # Get client should return mock, not live
        client = get_client()
        assert "mock" in client.get_model_name().lower()
    
    def test_preflight_uses_mock_client(self):
        """Preflight validator should only use mock client."""
        from prde.llm.preflight import PreflightValidator
        
        validator = PreflightValidator()
        result = validator.validate_all()
        
        # Should pass without any live API calls
        assert result.is_success
    
    def test_mock_profiles_dont_hit_api(self):
        """All mock profiles should work without API."""
        from prde.llm.gemini_mock import (
            GeminiMockClient, 
            MockProfile,
            get_all_valid_profiles,
            get_all_invalid_profiles
        )
        from prde.llm.gemini_client import ThinkingLevel
        
        # Test each profile
        for profile in get_all_valid_profiles() + get_all_invalid_profiles():
            client = GeminiMockClient(profile=profile)
            
            # Generate should work without network
            response = client.generate(
                system_prompt="test",
                user_prompt="test",
                schema={"type": "object"},
                thinking_level=ThinkingLevel.LOW
            )
            
            assert response is not None
            assert "mock" in client.get_model_name()
    
    def test_tests_dont_import_live_client_directly(self):
        """Test modules should not import GeminiLiveClient."""
        import tests
        import pkgutil
        import importlib
        
        # Get all test modules
        for importer, modname, ispkg in pkgutil.walk_packages(
            tests.__path__, 
            prefix="tests."
        ):
            # Skip this test file to avoid recursion
            if "test_no_live_leakage" in modname:
                continue
            
            try:
                module = importlib.import_module(modname)
                module_source = getattr(module, '__file__', '')
                
                if module_source:
                    with open(module_source, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        
                    # Check for direct live client usage
                    # Allow imports that are mocked or conditional
                    if 'GeminiLiveClient()' in content:
                        # Check if it's properly mocked
                        if 'mock' not in content.lower() and 'patch' not in content.lower():
                            pytest.fail(
                                f"Module {modname} directly instantiates GeminiLiveClient "
                                "without mocking. This can leak live API calls."
                            )
            except (ImportError, Exception):
                # Skip modules that can't be imported
                continue


class TestLiveGuardEnforcement:
    """Test that live mode guards prevent unauthorized usage."""
    
    def test_live_guard_blocks_second_run(self):
        """Second live run should be blocked."""
        from prde.llm.live_guard import (
            get_live_mode_guard,
            reset_live_mode_guard,
            LiveModeViolation
        )
        
        # Reset guard for test
        reset_live_mode_guard()
        
        guard = get_live_mode_guard()
        
        # First run should succeed
        guard.acquire_run("test-run-1")
        
        # Second run should fail
        with pytest.raises(LiveModeViolation):
            guard.acquire_run("test-run-2")
        
        # Clean up
        reset_live_mode_guard()
    
    def test_validation_guard_blocks_second_run(self):
        """Second validation run should be blocked."""
        from prde.llm.live_guard import (
            enforce_validation_single_run,
            reset_validation_guard,
            ValidationModeExhaustedError
        )
        
        # Reset guard for test
        reset_validation_guard()
        
        # First run should succeed
        enforce_validation_single_run()
        
        # Second run should fail
        with pytest.raises(ValidationModeExhaustedError):
            enforce_validation_single_run()
        
        # Clean up
        reset_validation_guard()
    
    def test_is_live_mode_available_correct(self):
        """is_live_mode_available should reflect guard state."""
        from prde.llm.live_guard import (
            get_live_mode_guard,
            reset_live_mode_guard,
            is_live_mode_available
        )
        
        # Reset guard for test
        reset_live_mode_guard()
        
        # Should be available initially
        assert is_live_mode_available() is True
        
        # Acquire run
        guard = get_live_mode_guard()
        guard.acquire_run("test-run")
        
        # Should not be available now
        assert is_live_mode_available() is False
        
        # Clean up
        reset_live_mode_guard()


class TestQuotaEstimation:
    """Test pessimistic quota estimation."""
    
    def test_estimate_calls_is_correct(self):
        """Call estimation should be agents × rounds × 2 + 1."""
        from prde.llm.rate_limit import estimate_calls
        
        # 3 agents, 5 rounds = 3 × 5 × 2 + 1 = 31 calls
        result = estimate_calls(num_agents=3, rounds=5)
        
        assert result == 31  # Exact calculation
    
    def test_can_complete_run_checks_limits(self):
        """can_complete_run should respect model limits."""
        from prde.llm.rate_limit import can_complete_run
        
        # gemini-2.5-flash has 20/day limit
        # 3 agents, 2 rounds = ceil(3 * 2 * 2.5) = 15 calls
        assert can_complete_run("gemini-2.5-flash", 3, 2) is True
        
        # 3 agents, 10 rounds = ceil(3 * 10 * 2.5) = 75 calls
        assert can_complete_run("gemini-2.5-flash", 3, 10) is False
    
    def test_quota_status_includes_deficit(self):
        """get_quota_status should show deficit when over limit."""
        from prde.llm.rate_limit import get_quota_status
        
        # Request more than available
        status = get_quota_status("gemini-2.5-flash", num_agents=5, rounds=10)
        
        assert status["can_complete"] is False
        assert status["deficit"] > 0
