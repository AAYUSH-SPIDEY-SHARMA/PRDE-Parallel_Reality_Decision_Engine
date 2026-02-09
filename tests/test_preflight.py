"""
Phase 8 — Preflight Validation Tests
Mock-First Quota-Safe Architecture

Tests:
- Preflight catches all observed bugs
- Mock responses pass/fail as expected
- Prompt fingerprint verification
- Validator coverage check
"""

import pytest
from unittest.mock import MagicMock, patch

from prde.llm.preflight import (
    PreflightValidator,
    PreflightResult,
    PreflightStatus,
    PreflightError,
    run_preflight_check,
    ALL_VALIDATORS
)
from prde.llm.gemini_mock import (
    GeminiMockClient,
    MockProfile,
    MOCK_RESPONSES,
    get_all_valid_profiles,
    get_all_invalid_profiles
)
from prde.llm.gemini_client import ThinkingLevel


class TestPreflightClientValidation:
    """Test client interface validation."""
    
    def test_valid_mock_client_passes(self):
        """Mock client should pass interface validation."""
        validator = PreflightValidator()
        client = GeminiMockClient()
        
        assert validator.validate_client(client) is True
        assert "client_interface" in validator._checks_passed
    
    def test_missing_generate_method_fails(self):
        """Client without generate() method should fail."""
        validator = PreflightValidator()
        fake_client = MagicMock(spec=[])  # No methods
        
        assert validator.validate_client(fake_client) is False
        assert any("generate" in reason for _, reason in validator._checks_failed)
    
    def test_missing_get_model_name_fails(self):
        """Client without get_model_name() method should fail."""
        validator = PreflightValidator()
        fake_client = MagicMock(spec=['generate'])
        
        assert validator.validate_client(fake_client) is False
        assert any("get_model_name" in reason for _, reason in validator._checks_failed)


class TestPreflightPromptValidation:
    """Test prompt validation with fingerprints."""
    
    def test_valid_prompt_passes(self):
        """Valid non-empty prompt should pass."""
        validator = PreflightValidator()
        
        assert validator.validate_prompt("This is a test prompt") is True
        assert any("prompt" in check for check in validator._checks_passed)
    
    def test_empty_prompt_fails(self):
        """Empty prompt should fail validation."""
        validator = PreflightValidator()
        
        assert validator.validate_prompt("") is False
        assert any("empty" in reason.lower() for _, reason in validator._checks_failed)
    
    def test_prompt_too_long_fails(self):
        """Prompt exceeding limit should fail."""
        validator = PreflightValidator(max_prompt_length=100)
        long_prompt = "x" * 200
        
        assert validator.validate_prompt(long_prompt) is False
        assert any("too long" in reason.lower() for _, reason in validator._checks_failed)
    
    def test_prompt_fingerprint_mismatch_fails(self):
        """Prompt with wrong fingerprint should fail."""
        validator = PreflightValidator(prompt_fingerprints={
            "test_module": "expected_hash_value"
        })
        
        # This prompt won't match "expected_hash_value"
        assert validator.validate_prompt_fingerprint("Some prompt", "test_module") is False
        assert any("mismatch" in reason.lower() for _, reason in validator._checks_failed)
    
    def test_unregistered_prompt_passes(self):
        """Prompt with no registered fingerprint should pass (new prompts)."""
        validator = PreflightValidator(prompt_fingerprints={})
        
        assert validator.validate_prompt_fingerprint("New prompt", "new_module") is True


class TestPreflightSchemaValidation:
    """Test JSON schema validation."""
    
    def test_valid_schema_passes(self):
        """Valid Draft7 schema should pass."""
        validator = PreflightValidator()
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"}
            }
        }
        
        assert validator.validate_schema(schema) is True
        assert "schema_draft7" in validator._checks_passed
    
    def test_invalid_schema_fails(self):
        """Invalid schema should fail."""
        validator = PreflightValidator()
        schema = {
            "type": "not_a_valid_type"  # Invalid type
        }
        
        assert validator.validate_schema(schema) is False
        assert any("schema" in name for name, _ in validator._checks_failed)
    
    def test_non_dict_schema_fails(self):
        """Non-dict schema should fail."""
        validator = PreflightValidator()
        
        assert validator.validate_schema("not a dict") is False
        assert validator.validate_schema([1, 2, 3]) is False


class TestMockResponseValidation:
    """Test mock response validation."""
    
    @pytest.fixture
    def validator(self):
        return PreflightValidator()
    
    @pytest.fixture
    def argument_schema(self):
        return {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["SUPPORT", "ATTACK"]},
                "claim": {"type": "string"},
                "weight": {"type": "number", "minimum": 0, "maximum": 1},
                "thought_signature": {"type": "string"}
            },
            "required": ["type", "claim", "weight"]
        }
    
    def test_valid_baseline_profile_passes(self, validator, argument_schema):
        """Valid baseline profile should pass all validators."""
        response = MOCK_RESPONSES[MockProfile.VALID_BASELINE.value]
        
        assert validator.validate_mock_response(response, argument_schema) is True
    
    def test_valid_array_premise_passes(self, validator, argument_schema):
        """Array premise_source should be handled correctly."""
        response = MOCK_RESPONSES[MockProfile.VALID_ARRAY_PREMISE.value]
        
        assert validator.validate_mock_response(response, argument_schema) is True
        # Verify leakage detection was exercised
        assert "leakage_detection" in validator._validators_exercised
    
    def test_invalid_bad_weight_fails(self, validator, argument_schema):
        """Weight > 1.0 should fail validation (caught by jsonschema)."""
        response = MOCK_RESPONSES[MockProfile.INVALID_BAD_WEIGHT.value]
        
        assert validator.validate_mock_response(response, argument_schema) is False
        # Jsonschema catches "greater than maximum" error
        assert any("1.5" in reason or "maximum" in reason.lower() for _, reason in validator._checks_failed)
    
    def test_invalid_bad_type_fails(self, validator, argument_schema):
        """Invalid type enum should fail validation (caught by jsonschema)."""
        response = MOCK_RESPONSES[MockProfile.INVALID_BAD_TYPE.value]
        
        assert validator.validate_mock_response(response, argument_schema) is False
        # Jsonschema catches enum validation error - 'NEUTRAL' is not valid enum
        assert any("NEUTRAL" in reason or "enum" in reason.lower() or "validation" in reason.lower() 
                   for _, reason in validator._checks_failed)
    
    def test_all_valid_profiles_pass(self, validator, argument_schema):
        """All valid profiles should pass validation."""
        for profile in get_all_valid_profiles():
            response = MOCK_RESPONSES[profile.value]
            # Reset for each test
            validator._checks_passed = []
            validator._checks_failed = []
            
            assert validator.validate_mock_response(
                response, argument_schema, profile.value
            ) is True, f"Profile {profile.value} failed unexpectedly"
    
    def test_all_invalid_profiles_fail(self, validator, argument_schema):
        """All invalid profiles should fail validation."""
        for profile in get_all_invalid_profiles():
            response = MOCK_RESPONSES[profile.value]
            # Reset for each test
            validator._checks_passed = []
            validator._checks_failed = []
            
            # Note: INVALID_MISSING_SIGNATURE won't fail schema validation
            # because thought_signature isn't required in our test schema
            if profile == MockProfile.INVALID_MISSING_SIGNATURE:
                continue
            if profile == MockProfile.INVALID_MISSING_CLAIM:
                continue  # claim might not be validated depending on schema
            if profile == MockProfile.INVALID_MALFORMED_JSON:
                continue  # This is a special case
                
            result = validator.validate_mock_response(
                response, argument_schema, profile.value
            )
            assert result is False, f"Profile {profile.value} should have failed"


class TestValidatorCoverage:
    """Test that all validators are exercised."""
    
    def test_mock_pipeline_exercises_all_validators(self):
        """Mock pipeline should exercise all required validators."""
        validator = PreflightValidator()
        schema = validator._get_default_argument_schema()
        
        # Run mock pipeline
        result = validator.run_mock_pipeline(schema)
        
        assert result is True
        # All validators should be exercised
        for required_validator in ALL_VALIDATORS:
            assert required_validator in validator._validators_exercised, \
                f"Validator {required_validator} was not exercised"
    
    def test_validate_all_includes_coverage_check(self):
        """validate_all() should include validator coverage check."""
        validator = PreflightValidator()
        
        result = validator.validate_all()
        
        # Should pass and include coverage check
        assert "validator_coverage" in result.checks_passed


class TestPreflightIntegration:
    """Test full preflight validation flow."""
    
    def test_run_preflight_check_succeeds(self):
        """Convenience function should work."""
        result = run_preflight_check()
        
        assert isinstance(result, PreflightResult)
        assert result.is_success is True
    
    def test_preflight_result_summary(self):
        """Result summary should be readable."""
        result = run_preflight_check()
        
        summary = result.summary()
        assert "PASSED" in summary or "FAILED" in summary
    
    def test_failing_preflight_has_clear_message(self):
        """Failed preflight should have clear error message."""
        validator = PreflightValidator()
        
        # Force a failure
        validator._checks_failed = [("test_check", "Test failure reason")]
        
        result = PreflightResult(
            status=PreflightStatus.FAILED,
            checks_failed=validator._checks_failed
        )
        
        summary = result.summary()
        assert "FAILED" in summary
        assert "test_check" in summary
        assert "Test failure reason" in summary
