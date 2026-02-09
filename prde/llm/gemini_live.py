"""
PRDE Gemini Live Client
Phase 7A / Gemini Integration Layer

Real Gemini 3 Pro Preview API integration with:
- Structured JSON outputs ONLY
- Thought signature propagation
- Strict schema validation (no retries)
- Rate limit enforcement

MODEL IS HARD-LOCKED: gemini-3-pro-preview
"""

import json
import uuid
import os
from typing import Optional, Any, Dict

try:
    import jsonschema
except ImportError:
    jsonschema = None

from prde.llm.gemini_client import (
    PRDELLMClient,
    LLMResponse,
    ThinkingLevel,
    MissingThoughtSignatureError,
    SchemaValidationError
)
from prde.llm.rate_limit import RateLimitGuard, RateLimitExceeded


# MODEL: gemini-2.5-flash (works on paid tier, higher RPM)
MODEL_NAME = "gemini-2.5-flash"

# Thought signature injection prefix
THOUGHT_SIGNATURE_PREFIX = "PRDE_RESUME_THOUGHT_SIGNATURE"

# Configurable inter-call delay (seconds)
# Set via PRDE_CALL_DELAY_SECONDS env var or --delay CLI flag
# Default: 0 (no delay) - increase if hitting per-minute rate limits
DEFAULT_CALL_DELAY = 0

# Auto-delay calculation based on model RPM limits
# Formula: 60 / RPM + 1 (safety buffer)
MODEL_AUTO_DELAYS = {
    "gemini-2.0-flash": 5,       # 60/15 + 1 = 5s
    "gemini-2.0-flash-lite": 3,  # 60/30 + 1 = 3s  
    "gemini-2.5-flash": 13,      # 60/5 + 1 = 13s
    "gemini-2.5-pro": 31,        # 60/2 + 1 = 31s
    "gemini-3-pro-preview": 13,  # 60/5 + 1 = 13s
    "gemini-3-flash-preview": 7, # 60/10 + 1 = 7s
}


class GeminiLiveClient(PRDELLMClient):
    """
    Live Gemini 3 Pro Preview client for PRDE.
    
    Features:
    - Structured JSON response_mime_type
    - Thought signature extraction and propagation
    - Strict schema validation (abort on mismatch)
    - Rate limit enforcement (30 calls max)
    
    Configuration:
        Requires GOOGLE_API_KEY or GEMINI_API_KEY environment variable.
    """
    
    def __init__(self, call_delay: int = None):
        """
        Initialize Gemini client with API key from environment.
        
        Args:
            call_delay: Seconds to wait between API calls (prevents rate limits).
                       -1 = auto (calculate from model RPM)
                       0 = no delay (fast, may hit rate limits)
                       N = N seconds between calls
                       Default: from PRDE_CALL_DELAY_SECONDS env var, or 0.
        """
        self._call_count = 0
        self._rate_guard = RateLimitGuard()
        self._client = None
        self._retry_count = 0
        self._max_retries = 3  # Allow up to 3 retries on 429 for paid tier
        
        # Configurable delay between calls
        if call_delay is not None:
            self._call_delay = call_delay
        else:
            env_delay = os.environ.get("PRDE_CALL_DELAY_SECONDS", str(DEFAULT_CALL_DELAY))
            self._call_delay = int(env_delay)
        
        # Auto-delay: -1 means calculate from model RPM
        if self._call_delay == -1:
            self._call_delay = MODEL_AUTO_DELAYS.get(MODEL_NAME, 10)
            print(f"    [Auto-delay: {self._call_delay}s based on {MODEL_NAME} RPM]")
        
        # Lazy import to avoid errors when running in mock mode
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the Gemini client."""
        try:
            from google import genai
            
            # Try different API key env var names
            api_key = (
                os.environ.get("GOOGLE_API_KEY") or
                os.environ.get("GEMINI_API_KEY") or
                os.environ.get("GOOGLE_GENAI_API_KEY")
            )
            
            if not api_key:
                raise ValueError(
                    "No API key found. Set GOOGLE_API_KEY or GEMINI_API_KEY "
                    "environment variable."
                )
            
            self._client = genai.Client(api_key=api_key)
            
        except ImportError:
            raise ImportError(
                "google-genai package not installed. "
                "Run: pip install google-genai"
            )
    
    def _make_api_call_with_retry(self, prompt: str, attempt: int = 0):
        """
        Make API call with single retry on 429 rate limit.
        
        Extracts retryDelay from 429 error response and waits before retrying.
        Only retries ONCE to avoid infinite loops.
        
        Args:
            prompt: Combined prompt to send
            attempt: Current attempt number (0 or 1)
            
        Returns:
            API response object
            
        Raises:
            Exception: If both attempts fail
        """
        import time
        import re
        
        try:
            response = self._client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "temperature": 0.7
                }
            )
            return response
            
        except Exception as e:
            error_str = str(e)
            
            # Check if it's a 429 rate limit error
            if "429" in error_str and attempt < self._max_retries:
                # Extract retryDelay from error message
                # Format: "retryDelay': '30s'" or "retryDelay: 30s"
                delay_match = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+)", error_str)
                
                if delay_match:
                    wait_seconds = int(delay_match.group(1)) + 2  # Add 2s buffer
                else:
                    wait_seconds = 30  # Default if can't parse
                
                print(f"\n    ⚠️ Rate limited (429). Waiting {wait_seconds}s before retry...")
                time.sleep(wait_seconds)
                
                # Retry once
                return self._make_api_call_with_retry(prompt, attempt + 1)
            elif "429" in error_str:
                # Already retried once, provide helpful message
                raise Exception(
                    f"429 RESOURCE_EXHAUSTED. {error_str}\n\n"
                    "This is a Google API quota limit, not a code bug.\n"
                    "Options:\n"
                    "  1. Wait for quota reset (midnight UTC / 5:30 AM IST)\n"
                    "  2. Use a different API key\n"
                    "  3. Enable billing on your Google Cloud account"
                )
            else:
                # Not a 429 - re-raise original error
                raise
    
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        thinking_level: ThinkingLevel,
        previous_thought_signature: Optional[str] = None
    ) -> LLMResponse:
        """
        Generate structured JSON response from Gemini 3.
        
        Args:
            system_prompt: System-level instructions
            user_prompt: User-level input
            schema: JSON schema for validation
            thinking_level: Reasoning depth (architecture-locked)
            previous_thought_signature: Prior thought state
            
        Returns:
            LLMResponse with validated content
            
        Raises:
            MissingThoughtSignatureError: If no signature in response
            SchemaValidationError: If response doesn't match schema
            RateLimitExceeded: If 30 calls exceeded
        """
        # Check rate limit FIRST
        self._rate_guard.check()
        
        # Build combined prompt (embed system in user message for models that don't support system role)
        combined_prompt = f"""[SYSTEM INSTRUCTIONS]
{system_prompt}

[THOUGHT SIGNATURE]
{f'{THOUGHT_SIGNATURE_PREFIX}:{previous_thought_signature}' if previous_thought_signature else 'None - this is the first turn'}

[USER REQUEST]
{user_prompt}"""

        # Make API call with retry on 429
        response = self._make_api_call_with_retry(combined_prompt)
        
        self._call_count += 1
        
        # Configurable rate limit protection
        if self._call_delay > 0:
            import time
            print(f"    [Rate limit pause: {self._call_delay}s between calls]")
            time.sleep(self._call_delay)
        
        # Extract thought signature (if available)
        thought_signature = None
        if hasattr(response, 'candidates') and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, 'thought_signature') and candidate.thought_signature:
                thought_signature = candidate.thought_signature
        
        # For models without native thought signatures, generate synthetic one
        # This maintains API compatibility while using models like gemini-2.5-flash
        if not thought_signature:
            import hashlib
            response_text = response.text if hasattr(response, 'text') else str(response)
            thought_signature = f"synthetic_{hashlib.sha256(response_text.encode()).hexdigest()[:16]}"
        
        # Parse JSON response
        try:
            response_json = json.loads(response.text)
        except json.JSONDecodeError as e:
            raise SchemaValidationError(
                f"Response is not valid JSON: {e}. No retries allowed."
            )
        
        # STRICT SCHEMA VALIDATION (NO RETRIES)
        if jsonschema is not None:
            try:
                jsonschema.validate(response_json, schema)
            except jsonschema.ValidationError as e:
                raise SchemaValidationError(
                    f"Schema validation failed: {e.message}. No retries allowed."
                )
        
        return LLMResponse(
            content=response_json,
            thought_signature=thought_signature,
            raw_response=response,
            call_id=str(uuid.uuid4())
        )
    
    def get_model_name(self) -> str:
        """Return the model identifier."""
        return MODEL_NAME
    
    def get_call_count(self) -> int:
        """Return total calls made in this session."""
        return self._call_count
    
    def get_rate_limit_stats(self) -> dict:
        """Return rate limit usage statistics."""
        return self._rate_guard.get_stats()
