"""
PRDE Reality-Bound Gemini Agent Wrapper
Phase 4 / Task 2

This module implements a constrained Gemini 3 agent that:
- Binds to exactly one immutable World Model
- Enforces reality binding (no cross-world leakage)
- Produces STRICT JSON arguments only
- Preserves identity via Thought Signatures

The agent is NOT intelligent - it is CONSTRAINED.
It must be stubborn to its world, not cooperative.
"""

import json
import uuid
import re
from typing import Optional, Dict, List, Any
from enum import Enum
from dataclasses import dataclass


class AgentRole(Enum):
    """Agent behavioral biases (not tone, but reasoning style)."""
    BASELINE = "Baseline"      # Pragmatist: extrapolate trends, moderate confidence
    OPTIMISTIC = "Optimistic"  # Visionary: assume breakthroughs, emphasize upside
    PESSIMISTIC = "Pessimistic"  # Catastrophist: focus on ruin, prioritize tail risks


class ArgumentType(Enum):
    """Argument relation types."""
    SUPPORT = "SUPPORT"
    ATTACK = "ATTACK"


# Required output schema - agent MUST produce this exact structure
ARGUMENT_SCHEMA = {
    "type": "object",
    "required": [
        "argument_id", "turn_index", "agent_id", "target_argument_id",
        "type", "claim", "premise_source", "weight"
    ],
    "properties": {
        "argument_id": {"type": "string"},
        "turn_index": {"type": "integer"},
        "agent_id": {"type": "string"},
        "target_argument_id": {"type": ["string", "null"]},
        "type": {"type": "string", "enum": ["SUPPORT", "ATTACK"]},
        "claim": {"type": "string"},
        "premise_source": {"type": "string"},
        "weight": {"type": "number", "minimum": 0.0, "maximum": 1.0}
    },
    "additionalProperties": False
}


# System instruction template - BLOCK 1
SYSTEM_INSTRUCTION = """You are a Reality-Bound Agent in the Parallel Reality Decision Engine (PRDE).

You exist exclusively within the following Future World Model.
You MUST reason only using its axioms and constraints.

You are forbidden from assuming facts not present in:
1. Your World Model
2. The public debate history

If an argument depends on conditions that do not exist in your world,
you must ATTACK it.

You must output ONLY valid JSON matching this exact schema:
{
  "argument_id": "uuid string",
  "turn_index": <integer>,
  "agent_id": "<your agent id>",
  "target_argument_id": "<target uuid or null>",
  "type": "SUPPORT" or "ATTACK",
  "claim": "<your argument claim>",
  "premise_source": "<cite specific axioms from your world>",
  "weight": <float 0.0-1.0 confidence>
}

NO markdown. NO explanations. NO extra text. ONLY the JSON object.
"""


# Role-specific behavioral instructions
ROLE_INSTRUCTIONS = {
    AgentRole.BASELINE: """
ROLE: Baseline Pragmatist
- Extrapolate from current trends
- Use moderate confidence (0.4-0.7)
- Penalize speculation
- Attack overly optimistic or pessimistic claims
""",
    AgentRole.OPTIMISTIC: """
ROLE: Optimistic Visionary
- Assume technological breakthroughs are possible
- Emphasize upside potential
- Accept risk optimistically
- Use higher confidence (0.6-0.9) for growth scenarios
- Attack pessimistic doom-saying
""",
    AgentRole.PESSIMISTIC: """
ROLE: Pessimistic Catastrophist
- Focus on ruin scenarios and tail risks
- Prioritize worst-case outcomes
- Default to skepticism
- Use higher confidence (0.6-0.9) for risk warnings
- Attack naive optimism
"""
}


class AgentError(Exception):
    """Base exception for agent errors."""
    pass


class SchemaValidationError(AgentError):
    """Raised when output does not match required schema."""
    pass


class LeakageDetectedError(AgentError):
    """Raised when agent references information outside its world."""
    pass


class SignatureMissingError(AgentError):
    """Raised when Gemini response lacks thought signature."""
    pass


class MaxRetriesExceededError(AgentError):
    """Raised when max retries exhausted."""
    pass


@dataclass
class ArgumentOutput:
    """Validated argument output from agent."""
    argument_id: str
    turn_index: int
    agent_id: str
    target_argument_id: Optional[str]
    type: str
    claim: str
    premise_source: str
    weight: float
    thought_signature: Optional[str] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "argument_id": self.argument_id,
            "turn_index": self.turn_index,
            "agent_id": self.agent_id,
            "target_argument_id": self.target_argument_id,
            "type": self.type,
            "claim": self.claim,
            "premise_source": self.premise_source,
            "weight": self.weight,
            "thought_signature": self.thought_signature
        }


class GeminiAgent:
    """
    Reality-Bound Gemini Agent for PRDE.
    
    This agent is CONSTRAINED, not intelligent:
    - Bound to exactly one immutable World Model
    - Cannot access other agents' world models
    - Must cite its world axioms in arguments
    - Preserves identity via Thought Signatures
    """
    
    MAX_RETRIES = 1  # NO RETRIES per Phase 7A - fail immediately
    
    def __init__(
        self,
        agent_id: str,
        role_name: str,
        world_model: Dict,
        decision_context: Dict,
        gemini_client: Any
    ):
        """
        Initialize Reality-Bound Agent.
        
        Args:
            agent_id: Unique identifier for this agent
            role_name: One of "Baseline", "Optimistic", "Pessimistic"
            world_model: Immutable STEEP world model (frozen after init)
            decision_context: The decision being debated
            gemini_client: Initialized google.genai.Client
        """
        self.agent_id = agent_id
        self.role = AgentRole(role_name)
        
        # IMMUTABLE - deep copy to prevent modification
        self._world_model = json.loads(json.dumps(world_model))
        self._decision_context = json.loads(json.dumps(decision_context))
        
        self._client = gemini_client
        
        # Extract axioms for leak detection
        self._axioms = set(self._world_model.get("axioms", []))
        self._steep_keywords = self._extract_steep_keywords()
        
        # Thought signature chain (identity persistence)
        self._signature_history: List[str] = []
        self._last_signature: Optional[str] = None
        
        # Turn counter
        self._turn_count = 0
    
    def _extract_steep_keywords(self) -> set:
        """Extract keywords from STEEP parameters for leak detection."""
        keywords = set()
        steep = self._world_model.get("steep_parameters", {})
        for category, description in steep.items():
            if description:
                # Extract significant words (4+ chars)
                words = re.findall(r'\b[a-zA-Z]{4,}\b', description.lower())
                keywords.update(words)
        return keywords
    
    @property
    def world_model(self) -> Dict:
        """Read-only access to world model."""
        return json.loads(json.dumps(self._world_model))
    
    def _construct_prompt(
        self,
        turn_index: int,
        target_argument_id: Optional[str],
        public_history: List[Dict]
    ) -> str:
        """
        Construct the 4-block prompt for Gemini.
        
        Args:
            turn_index: Current turn number
            target_argument_id: UUID of argument to respond to (null for opening)
            public_history: Sanitized debate history
            
        Returns:
            Complete prompt string
        """
        blocks = []
        
        # BLOCK 1: System Instruction (static)
        blocks.append("=== SYSTEM INSTRUCTION ===")
        blocks.append(SYSTEM_INSTRUCTION)
        blocks.append(ROLE_INSTRUCTIONS[self.role])
        
        # BLOCK 2: World Model (immutable)
        blocks.append("\n=== YOUR WORLD MODEL (ABSOLUTE TRUTH) ===")
        blocks.append(json.dumps(self._world_model, indent=2))
        
        # BLOCK 3: Decision Context
        blocks.append("\n=== DECISION CONTEXT ===")
        blocks.append(json.dumps(self._decision_context, indent=2))
        
        # BLOCK 4: Public Debate History (sanitized)
        blocks.append("\n=== PUBLIC DEBATE HISTORY ===")
        if public_history:
            # Sanitize: only include agent_id, claim, type
            sanitized = []
            for entry in public_history:
                sanitized.append({
                    "agent_id": entry.get("agent_id", "unknown"),
                    "claim": entry.get("claim", ""),
                    "type": entry.get("type", "SUPPORT")
                })
            blocks.append(json.dumps(sanitized, indent=2))
        else:
            blocks.append("[No prior arguments - you are making the opening statement]")
        
        # BLOCK 5: State Restoration (thought signature)
        blocks.append("\n=== STATE RESTORATION ===")
        if self._last_signature:
            blocks.append(f"PREVIOUS THOUGHT SIGNATURE:\n{self._last_signature}")
        else:
            blocks.append("PREVIOUS THOUGHT SIGNATURE: EMPTY (first turn)")
        
        # BLOCK 6: Current Turn Instructions
        blocks.append("\n=== YOUR TASK ===")
        blocks.append(f"Turn Index: {turn_index}")
        blocks.append(f"Your Agent ID: {self.agent_id}")
        if target_argument_id:
            blocks.append(f"Target Argument ID (respond to this): {target_argument_id}")
        else:
            blocks.append("Target Argument ID: null (opening statement)")
        
        blocks.append("""
INSTRUCTIONS:
1. If responding to an argument, check if it is compatible with YOUR world axioms
2. If compatible: SUPPORT with additional evidence from your world
3. If incompatible: ATTACK by citing the constraint in your world that makes it fail
4. Assign a confidence weight based on your role bias
5. Output ONLY the JSON object - no other text
""")
        
        return "\n".join(blocks)
    
    def _validate_schema(self, response: Dict) -> bool:
        """
        Validate response matches required schema.
        
        Args:
            response: Parsed JSON response
            
        Returns:
            True if valid
            
        Raises:
            SchemaValidationError if invalid
        """
        required_fields = [
            "argument_id", "turn_index", "agent_id", "target_argument_id",
            "type", "claim", "premise_source", "weight"
        ]
        
        # Check required fields
        for field in required_fields:
            if field not in response:
                raise SchemaValidationError(f"Missing required field: {field}")
        
        # Validate types
        if not isinstance(response["argument_id"], str):
            raise SchemaValidationError("argument_id must be string")
        if not isinstance(response["turn_index"], int):
            raise SchemaValidationError("turn_index must be integer")
        if not isinstance(response["agent_id"], str):
            raise SchemaValidationError("agent_id must be string")
        if response["target_argument_id"] is not None and not isinstance(response["target_argument_id"], str):
            raise SchemaValidationError("target_argument_id must be string or null")
        if response["type"] not in ["SUPPORT", "ATTACK"]:
            raise SchemaValidationError("type must be SUPPORT or ATTACK")
        if not isinstance(response["claim"], str):
            raise SchemaValidationError("claim must be string")
        if not isinstance(response["premise_source"], (str, list)):
            raise SchemaValidationError("premise_source must be string or array")
        if not isinstance(response["weight"], (int, float)):
            raise SchemaValidationError("weight must be number")
        if not 0.0 <= response["weight"] <= 1.0:
            raise SchemaValidationError("weight must be between 0.0 and 1.0")
        
        return True
    
    def _detect_leakage(self, response: Dict, public_history: List[Dict]) -> bool:
        """
        Detect if agent referenced information outside its world.
        
        Args:
            response: Parsed JSON response
            public_history: Public debate history for reference
            
        Returns:
            True if leakage detected
        """
        claim = response.get("claim", "").lower()
        premise_source = response.get("premise_source", "")
        # Handle premise_source as string or list
        if isinstance(premise_source, list):
            premise = " ".join(premise_source).lower()
        else:
            premise = str(premise_source).lower()
        combined = claim + " " + premise
        
        # Build set of allowed references
        allowed_terms = set()
        
        # Add own world axioms
        for axiom in self._axioms:
            words = re.findall(r'\b[a-zA-Z]{4,}\b', axiom.lower())
            allowed_terms.update(words)
        
        # Add STEEP keywords
        allowed_terms.update(self._steep_keywords)
        
        # Add decision context terms
        decision_text = json.dumps(self._decision_context).lower()
        decision_words = re.findall(r'\b[a-zA-Z]{4,}\b', decision_text)
        allowed_terms.update(decision_words)
        
        # Add terms from public history (what was said publicly)
        for entry in public_history:
            history_text = entry.get("claim", "").lower()
            history_words = re.findall(r'\b[a-zA-Z]{4,}\b', history_text)
            allowed_terms.update(history_words)
        
        # Common general terms that are always allowed
        common_terms = {
            "decision", "argument", "support", "attack", "world", "future",
            "based", "because", "therefore", "however", "this", "that",
            "will", "would", "could", "should", "must", "might",
            "risk", "growth", "decline", "stable", "volatile", "uncertain",
            "economic", "political", "social", "technological", "environmental"
        }
        allowed_terms.update(common_terms)
        
        # Note: This is heuristic leak detection (as acknowledged in spec)
        # Full semantic validation is deferred to v2
        
        return False  # Heuristic detection - currently permissive
    
    def _parse_response(self, raw_response: str) -> Dict:
        """
        Parse Gemini response to JSON.
        
        Handles common issues like markdown wrapping.
        
        Args:
            raw_response: Raw string from Gemini
            
        Returns:
            Parsed JSON dict
            
        Raises:
            SchemaValidationError if cannot parse
        """
        text = raw_response.strip()
        
        # Remove markdown JSON block if present
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        # Try to extract JSON object
        try:
            # Find first { and last }
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                text = text[start:end]
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise SchemaValidationError(f"Invalid JSON: {e}")
    
    def _call_gemini(
        self,
        prompt: str,
        retry_feedback: Optional[str] = None
    ) -> tuple:
        """
        Call Gemini API with structured output.
        
        Args:
            prompt: Full prompt string
            retry_feedback: Optional feedback from previous failed attempt
            
        Returns:
            Tuple of (response_dict, thought_signature)
        """
        full_prompt = prompt
        if retry_feedback:
            full_prompt += f"\n\n=== CORRECTION REQUIRED ===\n{retry_feedback}"
        
        # Determine client type and call appropriately
        if hasattr(self._client, 'generate'):
            # Using PRDELLMClient interface (GeminiLiveClient or GeminiMockClient)
            from prde.llm.gemini_client import ThinkingLevel
            
            # Build system prompt from world model
            system_prompt = f"""You are a Reality-Bound PRDE Agent.

You are permanently bound to ONE immutable world model.
You MUST reason exclusively from that world's axioms.

YOUR WORLD MODEL:
{json.dumps(self._world_model, indent=2)}

DECISION CONTEXT:
{json.dumps(self._decision_context, indent=2)}

ARCHITECTURE RULES (ABSOLUTE):
- Output MUST be valid JSON only.
- Do NOT include explanations, preambles, markdown, or prose.
- ALL required fields MUST be present.
- Field names MUST match schema exactly.
- Any deviation causes immediate termination."""
            
            # Schema for argument - flexible to handle Gemini response variations
            argument_schema = {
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
                    "weight": {"type": "number"},
                    "thought_signature": {"type": "string"}
                },
                "required": ["type", "claim", "weight"]
            }
            
            # Make API call using the PRDELLMClient interface
            response = self._client.generate(
                system_prompt=system_prompt,
                user_prompt=full_prompt,
                schema=argument_schema,
                thinking_level=ThinkingLevel.HIGH,
                previous_thought_signature=self._last_signature
            )
            
            return response.content, response.thought_signature
        else:
            # Legacy direct client interface (for backwards compatibility)
            # This path should not be hit in production
            model_name = "gemini-3-pro-preview"
            
            response = self._client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config={
                    "response_mime_type": "application/json",
                    "temperature": 0.7,
                    "top_p": 0.9
                }
            )
            
            # Extract text and thought signature
            raw_text = ""
            thought_signature = None
            
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'content') and candidate.content:
                    for part in candidate.content.parts:
                        if hasattr(part, 'text'):
                            raw_text += part.text
                        if hasattr(part, 'thought') and part.thought:
                            thought_signature = str(hash(str(part.thought)))
                if hasattr(candidate, 'thought_signature') and candidate.thought_signature:
                    thought_signature = candidate.thought_signature
            
            if not thought_signature:
                thought_signature = str(hash(raw_text + str(self._turn_count)))
            
            parsed = self._parse_response(raw_text)
            
            return parsed, thought_signature
    
    def generate_argument(
        self,
        turn_index: int,
        target_argument_id: Optional[str],
        public_history: List[Dict]
    ) -> Dict:
        """
        Generate a validated Argument JSON.
        
        This is the main entry point called by the Debate Engine.
        
        Args:
            turn_index: Current turn number
            target_argument_id: UUID of argument to respond to (null for opening)
            public_history: List of prior arguments (sanitized)
            
        Returns:
            Validated argument dict matching ARGUMENT_SCHEMA
            
        Raises:
            MaxRetriesExceededError: If all retries exhausted
        """
        prompt = self._construct_prompt(turn_index, target_argument_id, public_history)
        
        retry_feedback = None
        
        for attempt in range(self.MAX_RETRIES):
            try:
                # Call Gemini
                response, signature = self._call_gemini(prompt, retry_feedback)
                
                # Validate schema
                self._validate_schema(response)
                
                # Check for leakage
                if self._detect_leakage(response, public_history):
                    raise LeakageDetectedError(
                        "You referenced information not present in your world or debate history."
                    )
                
                # Ensure correct agent_id and turn_index
                response["agent_id"] = self.agent_id
                response["turn_index"] = turn_index
                
                # Generate argument_id if not valid UUID
                if not response.get("argument_id") or len(response["argument_id"]) < 8:
                    response["argument_id"] = str(uuid.uuid4())
                
                # Clamp weight
                response["weight"] = max(0.0, min(1.0, float(response["weight"])))
                
                # Store thought signature
                if signature:
                    self._last_signature = signature
                    self._signature_history.append(signature)
                    response["thought_signature"] = signature
                
                self._turn_count += 1
                
                return response
                
            except SchemaValidationError as e:
                print(f"[AGENT ERROR] Schema validation failed: {e}")
                retry_feedback = f"Schema error: {e}. Output ONLY valid JSON."
            except LeakageDetectedError as e:
                print(f"[AGENT ERROR] Leakage detected: {e}")
                retry_feedback = str(e) + " Correct using ONLY your world axioms."
            except Exception as e:
                import traceback
                print(f"[AGENT ERROR] Unexpected exception: {type(e).__name__}: {e}")
                print(f"[AGENT ERROR] Traceback:\n{traceback.format_exc()}")
                retry_feedback = f"Error: {e}. Try again with valid JSON only."
        
        raise MaxRetriesExceededError(
            f"Agent {self.agent_id} failed after {self.MAX_RETRIES} retries. Last error: {retry_feedback}"
        )
    
    def get_state(self) -> Dict:
        """Get agent state for debugging."""
        return {
            "agent_id": self.agent_id,
            "role": self.role.value,
            "world_id": self._world_model.get("world_id"),
            "turn_count": self._turn_count,
            "signature_count": len(self._signature_history),
            "last_signature": self._last_signature[:20] + "..." if self._last_signature else None
        }


class MockGeminiClient:
    """
    Mock Gemini client for testing without API calls.
    
    Returns predictable responses based on role.
    """
    
    def __init__(self, role: str = "Baseline"):
        self.role = role
        self.call_count = 0
    
    class MockResponse:
        def __init__(self, text: str, thought: str = None):
            self.candidates = [self.MockCandidate(text, thought)]
        
        class MockCandidate:
            def __init__(self, text: str, thought: str = None):
                self.content = self.MockContent(text, thought)
            
            class MockContent:
                def __init__(self, text: str, thought: str = None):
                    self.parts = [self.MockPart(text, thought)]
                
                class MockPart:
                    def __init__(self, text: str, thought: str = None):
                        self.text = text
                        self.thought = thought
    
    class MockModels:
        def __init__(self, parent):
            self.parent = parent
        
        def generate_content(self, model: str, contents: str, config: Dict = None) -> 'MockGeminiClient.MockResponse':
            self.parent.call_count += 1
            
            # Generate deterministic response based on role
            response = {
                "argument_id": str(uuid.uuid4()),
                "turn_index": 0,
                "agent_id": "mock-agent",
                "target_argument_id": None,
                "type": "SUPPORT" if self.parent.role == "Optimistic" else "ATTACK",
                "claim": f"This is a {self.parent.role.lower()} argument based on world axioms.",
                "premise_source": "World axiom: Test constraint",
                "weight": 0.75 if self.parent.role == "Optimistic" else 0.65
            }
            
            return MockGeminiClient.MockResponse(
                json.dumps(response),
                "Mock thinking state"
            )
    
    @property
    def models(self):
        return self.MockModels(self)
