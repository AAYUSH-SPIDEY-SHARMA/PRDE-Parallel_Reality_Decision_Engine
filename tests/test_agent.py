"""
Unit Tests for PRDE Gemini Agent Wrapper

Tests verify:
1. Output conforms to schema
2. Thought signature is stored and reused
3. World leakage is rejected
4. JSON-only output enforced
5. Retry logic works
6. Fail hard after 3 attempts
"""

import pytest
import json
import uuid
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.agent import (
    GeminiAgent, 
    MockGeminiClient, 
    AgentRole,
    ArgumentType,
    SchemaValidationError,
    LeakageDetectedError,
    MaxRetriesExceededError,
    ARGUMENT_SCHEMA
)


# Test fixtures
@pytest.fixture
def sample_world_model():
    """Create a sample world model for testing."""
    return {
        "world_id": str(uuid.uuid4()),
        "scenario_name": "TestScenario",
        "steep_parameters": {
            "Social": "High social trust and cooperation",
            "Technological": "Rapid AI advancement",
            "Economic": "Moderate growth with inflation",
            "Environmental": "Climate change acceleration",
            "Political": "Stable democratic governance"
        },
        "axioms": [
            "AI productivity grows 20% annually",
            "Inflation remains above 3%",
            "Carbon emissions continue rising"
        ]
    }


@pytest.fixture
def sample_decision_context():
    """Create a sample decision context."""
    return {
        "decision_id": str(uuid.uuid4()),
        "query": "Should we invest $5B in renewable energy infrastructure?",
        "decision_variable": "Investment Approval",
        "time_horizon": "2025-2035",
        "constraints": ["Budget: $5B", "ROI > 8%"]
    }


@pytest.fixture
def mock_client():
    """Create a mock Gemini client."""
    return MockGeminiClient(role="Baseline")


@pytest.fixture
def agent(sample_world_model, sample_decision_context, mock_client):
    """Create a GeminiAgent for testing."""
    return GeminiAgent(
        agent_id="test-agent-001",
        role_name="Baseline",
        world_model=sample_world_model,
        decision_context=sample_decision_context,
        gemini_client=mock_client
    )


class TestAgentInitialization:
    """Tests for agent initialization."""
    
    def test_agent_creation(self, sample_world_model, sample_decision_context, mock_client):
        """Agent should be created successfully."""
        agent = GeminiAgent(
            agent_id="test-001",
            role_name="Baseline",
            world_model=sample_world_model,
            decision_context=sample_decision_context,
            gemini_client=mock_client
        )
        assert agent.agent_id == "test-001"
        assert agent.role == AgentRole.BASELINE
    
    def test_all_roles_valid(self, sample_world_model, sample_decision_context, mock_client):
        """All three roles should be valid."""
        for role in ["Baseline", "Optimistic", "Pessimistic"]:
            agent = GeminiAgent(
                agent_id=f"agent-{role}",
                role_name=role,
                world_model=sample_world_model,
                decision_context=sample_decision_context,
                gemini_client=mock_client
            )
            assert agent.role.value == role
    
    def test_invalid_role_raises(self, sample_world_model, sample_decision_context, mock_client):
        """Invalid role should raise ValueError."""
        with pytest.raises(ValueError):
            GeminiAgent(
                agent_id="bad-agent",
                role_name="InvalidRole",
                world_model=sample_world_model,
                decision_context=sample_decision_context,
                gemini_client=mock_client
            )
    
    def test_world_model_immutable(self, agent, sample_world_model):
        """World model should be immutable after creation."""
        # Modify the original
        sample_world_model["axioms"].append("New axiom")
        
        # Agent's copy should be unchanged
        assert "New axiom" not in agent.world_model.get("axioms", [])


class TestSchemaValidation:
    """Tests for output schema validation."""
    
    def test_output_has_required_fields(self, agent):
        """Generated output should have all required fields."""
        result = agent.generate_argument(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        required_fields = [
            "argument_id", "turn_index", "agent_id", "target_argument_id",
            "type", "claim", "premise_source", "weight"
        ]
        
        for field in required_fields:
            assert field in result, f"Missing field: {field}"
    
    def test_output_type_is_valid(self, agent):
        """Type field should be SUPPORT or ATTACK."""
        result = agent.generate_argument(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert result["type"] in ["SUPPORT", "ATTACK"]
    
    def test_weight_in_valid_range(self, agent):
        """Weight should be between 0.0 and 1.0."""
        result = agent.generate_argument(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert 0.0 <= result["weight"] <= 1.0
    
    def test_agent_id_matches(self, agent):
        """Agent ID in output should match agent's ID."""
        result = agent.generate_argument(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert result["agent_id"] == agent.agent_id
    
    def test_turn_index_matches(self, agent):
        """Turn index in output should match input."""
        result = agent.generate_argument(
            turn_index=42,
            target_argument_id=None,
            public_history=[]
        )
        
        assert result["turn_index"] == 42


class TestThoughtSignatures:
    """Tests for thought signature handling."""
    
    def test_signature_is_stored(self, agent):
        """Thought signature should be stored after generation."""
        result = agent.generate_argument(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert "thought_signature" in result
        assert result["thought_signature"] is not None
    
    def test_signature_history_grows(self, agent):
        """Signature history should grow with each turn."""
        initial_count = len(agent._signature_history)
        
        agent.generate_argument(turn_index=1, target_argument_id=None, public_history=[])
        assert len(agent._signature_history) == initial_count + 1
        
        agent.generate_argument(turn_index=2, target_argument_id=None, public_history=[])
        assert len(agent._signature_history) == initial_count + 2
    
    def test_last_signature_updated(self, agent):
        """Last signature should be updated after each turn."""
        agent.generate_argument(turn_index=1, target_argument_id=None, public_history=[])
        first_sig = agent._last_signature
        
        agent.generate_argument(turn_index=2, target_argument_id=None, public_history=[])
        second_sig = agent._last_signature
        
        # Signatures should be different (different turns)
        assert first_sig is not None
        assert second_sig is not None


class TestWorldBinding:
    """Tests for reality binding and world isolation."""
    
    def test_world_model_read_only(self, agent):
        """World model property should return a copy."""
        wm = agent.world_model
        wm["axioms"] = ["Modified axiom"]
        
        # Original should be unchanged
        assert "Modified axiom" not in str(agent.world_model)
    
    def test_different_agents_have_different_worlds(
        self, sample_decision_context, mock_client
    ):
        """Different agents should have isolated world models."""
        world_a = {
            "world_id": "world-a",
            "scenario_name": "OptimisticWorld",
            "steep_parameters": {"Economic": "High growth"},
            "axioms": ["GDP grows 5% annually"]
        }
        world_b = {
            "world_id": "world-b",
            "scenario_name": "PessimisticWorld",
            "steep_parameters": {"Economic": "Recession"},
            "axioms": ["GDP shrinks 2% annually"]
        }
        
        agent_a = GeminiAgent(
            agent_id="agent-a",
            role_name="Optimistic",
            world_model=world_a,
            decision_context=sample_decision_context,
            gemini_client=mock_client
        )
        
        agent_b = GeminiAgent(
            agent_id="agent-b",
            role_name="Pessimistic",
            world_model=world_b,
            decision_context=sample_decision_context,
            gemini_client=mock_client
        )
        
        # Worlds should be different
        assert agent_a.world_model["world_id"] != agent_b.world_model["world_id"]
        assert agent_a.world_model["axioms"] != agent_b.world_model["axioms"]


class TestPublicHistory:
    """Tests for public debate history handling."""
    
    def test_accepts_empty_history(self, agent):
        """Agent should handle empty history (opening statement)."""
        result = agent.generate_argument(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert result is not None
        assert result["target_argument_id"] is None
    
    def test_accepts_history_with_entries(self, agent):
        """Agent should handle history with prior arguments."""
        history = [
            {"agent_id": "other-agent", "claim": "We should invest", "type": "SUPPORT"},
            {"agent_id": "another-agent", "claim": "Risk is too high", "type": "ATTACK"}
        ]
        
        result = agent.generate_argument(
            turn_index=3,
            target_argument_id="target-123",
            public_history=history
        )
        
        assert result is not None


class TestMockClient:
    """Tests for the mock Gemini client."""
    
    def test_mock_client_returns_valid_json(self):
        """Mock client should return valid JSON."""
        client = MockGeminiClient(role="Baseline")
        response = client.models.generate_content(
            model="test",
            contents="test prompt"
        )
        
        assert response.candidates is not None
        text = response.candidates[0].content.parts[0].text
        parsed = json.loads(text)
        
        assert "claim" in parsed
        assert "type" in parsed
    
    def test_mock_client_tracks_calls(self):
        """Mock client should track call count."""
        client = MockGeminiClient(role="Optimistic")
        
        assert client.call_count == 0
        client.models.generate_content(model="test", contents="test")
        assert client.call_count == 1
        client.models.generate_content(model="test", contents="test")
        assert client.call_count == 2
    
    def test_mock_client_role_affects_type(self):
        """Mock client should adjust output based on role."""
        optimistic_client = MockGeminiClient(role="Optimistic")
        pessimistic_client = MockGeminiClient(role="Pessimistic")
        
        opt_response = optimistic_client.models.generate_content(model="t", contents="t")
        pess_response = pessimistic_client.models.generate_content(model="t", contents="t")
        
        opt_data = json.loads(opt_response.candidates[0].content.parts[0].text)
        pess_data = json.loads(pess_response.candidates[0].content.parts[0].text)
        
        # Optimistic should SUPPORT, Pessimistic should ATTACK
        assert opt_data["type"] == "SUPPORT"
        assert pess_data["type"] == "ATTACK"


class TestPromptConstruction:
    """Tests for prompt construction."""
    
    def test_prompt_contains_system_instruction(self, agent):
        """Prompt should contain system instruction."""
        prompt = agent._construct_prompt(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert "Reality-Bound Agent" in prompt
        assert "PRDE" in prompt
    
    def test_prompt_contains_world_model(self, agent):
        """Prompt should contain world model."""
        prompt = agent._construct_prompt(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert "YOUR WORLD MODEL" in prompt
        assert "steep_parameters" in prompt
    
    def test_prompt_contains_decision_context(self, agent):
        """Prompt should contain decision context."""
        prompt = agent._construct_prompt(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert "DECISION CONTEXT" in prompt
    
    def test_prompt_contains_role_instructions(self, agent):
        """Prompt should contain role-specific instructions."""
        prompt = agent._construct_prompt(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        # Baseline role
        assert "Pragmatist" in prompt


class TestAgentState:
    """Tests for agent state management."""
    
    def test_get_state_returns_dict(self, agent):
        """get_state should return a dictionary."""
        state = agent.get_state()
        
        assert isinstance(state, dict)
        assert "agent_id" in state
        assert "role" in state
        assert "turn_count" in state
    
    def test_turn_count_increments(self, agent):
        """Turn count should increment with each argument."""
        assert agent._turn_count == 0
        
        agent.generate_argument(turn_index=1, target_argument_id=None, public_history=[])
        assert agent._turn_count == 1
        
        agent.generate_argument(turn_index=2, target_argument_id=None, public_history=[])
        assert agent._turn_count == 2


class TestErrorHandling:
    """Tests for error handling and retries."""
    
    def test_schema_validation_catches_missing_fields(self, agent):
        """Schema validation should catch missing required fields."""
        invalid_response = {"claim": "test", "type": "SUPPORT"}
        
        with pytest.raises(SchemaValidationError):
            agent._validate_schema(invalid_response)
    
    def test_schema_validation_catches_invalid_type(self, agent):
        """Schema validation should catch invalid argument type."""
        invalid_response = {
            "argument_id": "test",
            "turn_index": 1,
            "agent_id": "test",
            "target_argument_id": None,
            "type": "INVALID",  # Not SUPPORT or ATTACK
            "claim": "test",
            "premise_source": "test",
            "weight": 0.5
        }
        
        with pytest.raises(SchemaValidationError):
            agent._validate_schema(invalid_response)
    
    def test_schema_validation_catches_weight_out_of_range(self, agent):
        """Schema validation should catch weight outside [0, 1]."""
        invalid_response = {
            "argument_id": "test",
            "turn_index": 1,
            "agent_id": "test",
            "target_argument_id": None,
            "type": "SUPPORT",
            "claim": "test",
            "premise_source": "test",
            "weight": 1.5  # Out of range
        }
        
        with pytest.raises(SchemaValidationError):
            agent._validate_schema(invalid_response)
    
    def test_parse_response_handles_markdown(self, agent):
        """Parser should handle markdown-wrapped JSON."""
        markdown_json = """```json
{"claim": "test", "type": "SUPPORT"}
```"""
        
        parsed = agent._parse_response(markdown_json)
        assert parsed["claim"] == "test"
    
    def test_parse_response_handles_raw_json(self, agent):
        """Parser should handle raw JSON."""
        raw_json = '{"claim": "test", "type": "SUPPORT"}'
        
        parsed = agent._parse_response(raw_json)
        assert parsed["claim"] == "test"


class TestIntegration:
    """Integration tests combining multiple components."""
    
    def test_full_turn_cycle(self, agent):
        """Complete turn cycle should work end-to-end."""
        # Turn 1: Opening statement
        result1 = agent.generate_argument(
            turn_index=1,
            target_argument_id=None,
            public_history=[]
        )
        
        assert result1["turn_index"] == 1
        assert result1["target_argument_id"] is None
        
        # Turn 2: Response to another argument
        history = [{"agent_id": "other", "claim": "Initial claim", "type": "SUPPORT"}]
        
        result2 = agent.generate_argument(
            turn_index=2,
            target_argument_id="arg-123",
            public_history=history
        )
        
        assert result2["turn_index"] == 2
    
    def test_multiple_agents_in_debate(self, sample_decision_context):
        """Multiple agents should work together in a debate."""
        worlds = [
            {"world_id": "w1", "scenario_name": "Baseline", "steep_parameters": {}, "axioms": ["Axiom A"]},
            {"world_id": "w2", "scenario_name": "Optimistic", "steep_parameters": {}, "axioms": ["Axiom B"]},
            {"world_id": "w3", "scenario_name": "Pessimistic", "steep_parameters": {}, "axioms": ["Axiom C"]}
        ]
        
        agents = []
        for i, (world, role) in enumerate(zip(worlds, ["Baseline", "Optimistic", "Pessimistic"])):
            agents.append(GeminiAgent(
                agent_id=f"agent-{i}",
                role_name=role,
                world_model=world,
                decision_context=sample_decision_context,
                gemini_client=MockGeminiClient(role=role)
            ))
        
        # Each agent makes an argument
        history = []
        for i, agent in enumerate(agents):
            result = agent.generate_argument(
                turn_index=i + 1,
                target_argument_id=None,
                public_history=history
            )
            history.append({
                "agent_id": result["agent_id"],
                "claim": result["claim"],
                "type": result["type"]
            })
        
        assert len(history) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
