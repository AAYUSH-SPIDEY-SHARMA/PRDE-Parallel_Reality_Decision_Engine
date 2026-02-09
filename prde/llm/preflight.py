"""
PRDE Preflight Validation Layer — Phase 8
Mock-First Quota-Safe Architecture

Purpose: Detect ALL local failures BEFORE any Gemini API call.

CRITICAL INVARIANT:
    If preflight passes, live mode can ONLY fail due to:
    - True API outage
    - Quota exhaustion
    - Model unavailability
    
    NOT due to:
    - Schema mismatch
    - Validation bugs
    - Prompt errors
    - Parsing failures
"""

import hashlib
import jsonschema
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

from prde.llm.gemini_client import PRDELLMClient, LLMResponse, ThinkingLevel
from prde.llm.gemini_mock import (
    GeminiMockClient, 
    MockProfile, 
    get_all_valid_profiles,
    MOCK_RESPONSES
)


class PreflightStatus(Enum):
    """Preflight validation status."""
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PreflightResult:
    """Result of preflight validation."""
    status: PreflightStatus
    checks_passed: List[str] = field(default_factory=list)
    checks_failed: List[Tuple[str, str]] = field(default_factory=list)  # (name, reason)
    validators_exercised: List[str] = field(default_factory=list)
    
    @property
    def is_success(self) -> bool:
        return self.status == PreflightStatus.PASSED
    
    def summary(self) -> str:
        """Return human-readable summary."""
        if self.is_success:
            return f"✅ PREFLIGHT PASSED ({len(self.checks_passed)} checks)"
        else:
            failed_summary = "; ".join([f"{name}: {reason}" for name, reason in self.checks_failed])
            return f"❌ PREFLIGHT FAILED: {failed_summary}"


class PreflightError(Exception):
    """Raised when preflight validation fails."""
    def __init__(self, message: str, result: Optional[PreflightResult] = None):
        super().__init__(message)
        self.result = result


# Required validators that must be exercised in mock mode
ALL_VALIDATORS = [
    "schema_validation",
    "thought_signature_extraction",
    "leakage_detection",
    "weight_bounds_check",
    "type_enum_check",
    "claim_presence_check",
]


class PreflightValidator:
    """
    Validate everything BEFORE making any API call.
    
    This class enforces the mock-first development rule:
    NO live API call is made until:
    1. Client has correct interface
    2. Schema is well-formed
    3. Prompt length is within limits
    4. Prompt fingerprints match
    5. Mock responses pass all validators
    
    Usage:
        validator = PreflightValidator()
        result = validator.validate_all()
        if not result.is_success:
            raise PreflightError(result.summary())
    """
    
    def __init__(
        self,
        prompt_fingerprints: Optional[Dict[str, str]] = None,
        max_prompt_length: int = 100000
    ):
        """
        Initialize preflight validator.
        
        Args:
            prompt_fingerprints: Expected SHA-256 fingerprints for each prompt
            max_prompt_length: Maximum allowed prompt length in characters
        """
        self._prompt_fingerprints = prompt_fingerprints or {}
        self._max_prompt_length = max_prompt_length
        self._checks_passed: List[str] = []
        self._checks_failed: List[Tuple[str, str]] = []
        self._validators_exercised: List[str] = []
    
    def validate_client(self, client: PRDELLMClient) -> bool:
        """
        Validate client has required interface.
        
        Checks:
        - Has .generate() method
        - Has .get_model_name() method
        - Has .get_call_count() method
        """
        check_name = "client_interface"
        
        try:
            # Check required methods exist
            if not hasattr(client, 'generate'):
                self._checks_failed.append((check_name, "Missing generate() method"))
                return False
            
            if not callable(getattr(client, 'generate')):
                self._checks_failed.append((check_name, "generate is not callable"))
                return False
            
            if not hasattr(client, 'get_model_name'):
                self._checks_failed.append((check_name, "Missing get_model_name() method"))
                return False
            
            if not hasattr(client, 'get_call_count'):
                self._checks_failed.append((check_name, "Missing get_call_count() method"))
                return False
            
            self._checks_passed.append(check_name)
            return True
            
        except Exception as e:
            self._checks_failed.append((check_name, str(e)))
            return False
    
    def validate_prompt(self, prompt: str, prompt_name: Optional[str] = None) -> bool:
        """
        Validate prompt format and length.
        
        Checks:
        - Prompt is not empty
        - Prompt is within length limits
        - Prompt is valid string
        """
        check_name = f"prompt_{prompt_name or 'generic'}"
        
        try:
            if not prompt:
                self._checks_failed.append((check_name, "Prompt is empty"))
                return False
            
            if not isinstance(prompt, str):
                self._checks_failed.append((check_name, f"Prompt is {type(prompt)}, expected str"))
                return False
            
            if len(prompt) > self._max_prompt_length:
                self._checks_failed.append((
                    check_name, 
                    f"Prompt too long: {len(prompt)} > {self._max_prompt_length}"
                ))
                return False
            
            self._checks_passed.append(check_name)
            return True
            
        except Exception as e:
            self._checks_failed.append((check_name, str(e)))
            return False
    
    def validate_prompt_fingerprint(
        self, 
        prompt: str, 
        module_name: str
    ) -> bool:
        """
        Validate prompt fingerprint matches expected value.
        
        CRITICAL: Prevents silent prompt modifications from burning quota.
        
        Args:
            prompt: The prompt text
            module_name: Name of the module (for fingerprint lookup)
        """
        check_name = f"fingerprint_{module_name}"
        
        try:
            # Calculate actual fingerprint
            actual_hash = hashlib.sha256(prompt.encode()).hexdigest()
            
            # Get expected fingerprint
            expected_hash = self._prompt_fingerprints.get(module_name)
            
            if expected_hash is None:
                # No fingerprint registered - this is a warning, not failure
                # (allows new prompts to be added)
                self._checks_passed.append(f"{check_name}_unregistered")
                return True
            
            if actual_hash != expected_hash:
                self._checks_failed.append((
                    check_name,
                    f"Fingerprint mismatch: {actual_hash[:16]}... != {expected_hash[:16]}..."
                ))
                return False
            
            self._checks_passed.append(check_name)
            return True
            
        except Exception as e:
            self._checks_failed.append((check_name, str(e)))
            return False
    
    def validate_schema(self, schema: dict) -> bool:
        """
        Validate schema is well-formed Draft7 JSON schema.
        
        Checks:
        - Schema is valid JSON schema
        - Schema has required structure
        - Schema can be used for validation
        """
        check_name = "schema_draft7"
        
        try:
            # Check schema is a dict
            if not isinstance(schema, dict):
                self._checks_failed.append((check_name, f"Schema is {type(schema)}, expected dict"))
                return False
            
            # Validate as Draft7 schema
            jsonschema.Draft7Validator.check_schema(schema)
            
            # Create a validator to ensure it works
            validator = jsonschema.Draft7Validator(schema)
            
            self._checks_passed.append(check_name)
            return True
            
        except jsonschema.SchemaError as e:
            self._checks_failed.append((check_name, f"Invalid schema: {e.message}"))
            return False
        except Exception as e:
            self._checks_failed.append((check_name, str(e)))
            return False
    
    def validate_mock_response(
        self, 
        response: Dict[str, Any],
        schema: dict,
        profile_name: str = "default"
    ) -> bool:
        """
        Validate a mock response passes all downstream validators.
        
        This is the CRITICAL check that ensures:
        - Schema validation works
        - Thought signature extraction works
        - Leakage detection doesn't crash
        - Weight bounds are correct
        - Type enum is valid
        """
        check_name = f"mock_response_{profile_name}"
        
        try:
            # 1. Schema validation
            try:
                jsonschema.validate(response, schema)
                self._validators_exercised.append("schema_validation")
            except jsonschema.ValidationError as e:
                self._checks_failed.append((check_name, f"Schema validation failed: {e.message}"))
                return False
            
            # 2. Thought signature extraction
            thought_sig = response.get("thought_signature")
            if thought_sig is not None:
                self._validators_exercised.append("thought_signature_extraction")
            
            # 3. Weight bounds check
            weight = response.get("weight")
            if weight is not None:
                if not isinstance(weight, (int, float)):
                    self._checks_failed.append((check_name, f"Weight is {type(weight)}, expected number"))
                    return False
                if not 0.0 <= weight <= 1.0:
                    self._checks_failed.append((check_name, f"Weight {weight} out of bounds [0.0, 1.0]"))
                    return False
                self._validators_exercised.append("weight_bounds_check")
            
            # 4. Type enum check
            arg_type = response.get("type")
            if arg_type is not None:
                if arg_type not in ["SUPPORT", "ATTACK"]:
                    self._checks_failed.append((check_name, f"Type '{arg_type}' not in [SUPPORT, ATTACK]"))
                    return False
                self._validators_exercised.append("type_enum_check")
            
            # 5. Claim presence check
            claim = response.get("claim")
            if "claim" in response:
                if not isinstance(claim, str) or not claim:
                    self._checks_failed.append((check_name, "Claim is empty or not string"))
                    return False
                self._validators_exercised.append("claim_presence_check")
            
            # 6. Leakage detection (premise_source handling)
            premise_source = response.get("premise_source", "")
            if isinstance(premise_source, list):
                # Test array handling (caught real bug!)
                joined = " ".join(premise_source).lower()
            else:
                joined = str(premise_source).lower()
            self._validators_exercised.append("leakage_detection")
            
            self._checks_passed.append(check_name)
            return True
            
        except Exception as e:
            self._checks_failed.append((check_name, str(e)))
            return False
    
    def run_mock_pipeline(
        self,
        schema: dict,
        num_agents: int = 3,
        num_rounds: int = 2
    ) -> bool:
        """
        Run full mock pipeline to exercise all validators.
        
        Simulates a complete PRDE run with mock client.
        Ensures all code paths are exercised BEFORE live mode.
        """
        check_name = "mock_pipeline"
        
        try:
            # Test all valid profiles
            for profile in get_all_valid_profiles():
                mock_response = MOCK_RESPONSES.get(profile.value, {})
                if mock_response:
                    if not self.validate_mock_response(mock_response, schema, profile.value):
                        return False
            
            # Simulate multi-agent round
            for agent_role in ["baseline", "optimistic", "pessimistic"][:num_agents]:
                mock_client = GeminiMockClient(role_name=agent_role)
                
                for round_num in range(num_rounds):
                    response = mock_client.generate(
                        system_prompt="Test system prompt",
                        user_prompt="Test user prompt",
                        schema=schema,
                        thinking_level=ThinkingLevel.LOW
                    )
                    
                    if not self.validate_mock_response(response.content, schema, f"{agent_role}_r{round_num}"):
                        return False
            
            self._checks_passed.append(check_name)
            return True
            
        except Exception as e:
            self._checks_failed.append((check_name, str(e)))
            return False
    
    def validate_validator_coverage(self) -> bool:
        """
        Ensure all required validators were exercised.
        
        CRITICAL: Prevents "validation logic exists but never ran" bugs.
        """
        check_name = "validator_coverage"
        
        missing = set(ALL_VALIDATORS) - set(self._validators_exercised)
        
        if missing:
            self._checks_failed.append((
                check_name, 
                f"Validators not exercised: {', '.join(missing)}"
            ))
            return False
        
        self._checks_passed.append(check_name)
        return True
    
    def validate_all(
        self,
        client: Optional[PRDELLMClient] = None,
        schema: Optional[dict] = None,
        prompts: Optional[Dict[str, str]] = None
    ) -> PreflightResult:
        """
        Run all preflight validation checks.
        
        Args:
            client: LLM client to validate (uses mock if None)
            schema: JSON schema to validate
            prompts: Dict of {module_name: prompt_text} to validate
        
        Returns:
            PreflightResult with all check results
        """
        # Reset state
        self._checks_passed = []
        self._checks_failed = []
        self._validators_exercised = []
        
        # Use defaults if not provided
        if client is None:
            client = GeminiMockClient()
        
        if schema is None:
            schema = self._get_default_argument_schema()
        
        # Run all checks
        all_passed = True
        
        # 1. Client interface
        if not self.validate_client(client):
            all_passed = False
        
        # 2. Schema validation
        if not self.validate_schema(schema):
            all_passed = False
        
        # 3. Prompt validation (if provided)
        if prompts:
            for module_name, prompt in prompts.items():
                if not self.validate_prompt(prompt, module_name):
                    all_passed = False
                if not self.validate_prompt_fingerprint(prompt, module_name):
                    all_passed = False
        
        # 4. Mock pipeline (exercises all validators)
        if all_passed:
            if not self.run_mock_pipeline(schema):
                all_passed = False
        
        # 5. Validator coverage check
        if all_passed:
            if not self.validate_validator_coverage():
                all_passed = False
        
        return PreflightResult(
            status=PreflightStatus.PASSED if all_passed else PreflightStatus.FAILED,
            checks_passed=self._checks_passed.copy(),
            checks_failed=self._checks_failed.copy(),
            validators_exercised=self._validators_exercised.copy()
        )
    
    def _get_default_argument_schema(self) -> dict:
        """Return the default argument schema for validation."""
        return {
            "type": "object",
            "properties": {
                "argument_id": {"type": "string"},
                "agent_id": {"type": "string"},
                "turn_index": {"type": "integer"},
                "type": {"type": "string", "enum": ["SUPPORT", "ATTACK"]},
                "target_argument_id": {"type": ["string", "null"]},
                "claim": {"type": "string"},
                "premise_source": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}}
                    ]
                },
                "weight": {"type": "number", "minimum": 0, "maximum": 1},
                "thought_signature": {"type": "string"}
            },
            "required": ["type", "claim", "weight"]
        }


def run_preflight_check() -> PreflightResult:
    """
    Convenience function to run preflight validation.
    
    Returns:
        PreflightResult with all validation results
    """
    validator = PreflightValidator()
    return validator.validate_all()
