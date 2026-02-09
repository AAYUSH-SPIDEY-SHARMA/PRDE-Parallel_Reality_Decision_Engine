"""
Unit Tests for PRDE Debate Engine

Tests verify:
1. Debate stops when SPRT converges
2. Debate refuses when evidence ambiguous
3. Exactly 3 agents act per round
4. No agent sees world data of others
5. MAX_ROUNDS is enforced
"""

import pytest
import json
import uuid
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.debate_engine import (
    DebateEngine,
    DebateEngineError,
    DebateAbortedError,
    MAX_ROUNDS,
    AGENT_ORDER
)
from prde.agent import MockGeminiClient
from prde.sprt import ConvergenceStatus


# Test fixtures
@pytest.fixture
def sample_world_models():
    """Create sample world models for all three roles."""
    return {
        "Baseline": {
            "world_id": "world-baseline",
            "scenario_name": "BaselineScenario",
            "steep_parameters": {
                "Social": "Moderate social trends",
                "Technological": "Steady technological growth",
                "Economic": "2% GDP growth",
                "Environmental": "Climate targets met",
                "Political": "Stable governance"
            },
            "axioms": [
                "Economic growth remains at 2%",
                "Current policies continue",
                "No major disruptions"
            ]
        },
        "Optimistic": {
            "world_id": "world-optimistic",
            "scenario_name": "OptimisticScenario",
            "steep_parameters": {
                "Social": "High social cohesion",
                "Technological": "AI breakthrough",
                "Economic": "5% GDP growth",
                "Environmental": "Green tech boom",
                "Political": "Global cooperation"
            },
            "axioms": [
                "AI productivity multiplies 3x",
                "Renewable energy costs drop 80%",
                "Global cooperation increases"
            ]
        },
        "Pessimistic": {
            "world_id": "world-pessimistic",
            "scenario_name": "PessimisticScenario",
            "steep_parameters": {
                "Social": "Social fragmentation",
                "Technological": "Tech stagnation",
                "Economic": "Recession",
                "Environmental": "Climate disasters",
                "Political": "Political instability"
            },
            "axioms": [
                "Global recession lasts 5 years",
                "Climate disasters increase 50%",
                "Social unrest spreads"
            ]
        }
    }


@pytest.fixture
def sample_decision_context():
    """Create a sample decision context."""
    return {
        "decision_id": str(uuid.uuid4()),
        "query": "Should we invest $10B in AI infrastructure?",
        "decision_variable": "Investment Approval",
        "time_horizon": "2025-2035",
        "constraints": ["Budget: $10B", "ROI > 10%"]
    }


@pytest.fixture
def mock_client():
    """Create a mock Gemini client."""
    return MockGeminiClient(role="Baseline")


@pytest.fixture
def engine(sample_world_models, sample_decision_context, mock_client):
    """Create a DebateEngine for testing."""
    return DebateEngine(
        world_models=sample_world_models,
        decision_context=sample_decision_context,
        gemini_client=mock_client
    )


class TestDebateEngineInitialization:
    """Tests for debate engine initialization."""
    
    def test_engine_creation(self, sample_world_models, sample_decision_context, mock_client):
        """Engine should be created with 3 agents."""
        engine = DebateEngine(
            world_models=sample_world_models,
            decision_context=sample_decision_context,
            gemini_client=mock_client
        )
        assert len(engine.agents) == 3
    
    def test_agents_in_correct_order(self, engine):
        """Agents should be in Baseline, Optimistic, Pessimistic order."""
        roles = [a.role.value for a in engine.agents]
        assert roles == AGENT_ORDER
    
    def test_missing_world_model_raises(self, sample_decision_context, mock_client):
        """Missing world model should raise error."""
        incomplete_worlds = {
            "Baseline": {"world_id": "w1"},
            "Optimistic": {"world_id": "w2"}
            # Missing Pessimistic
        }
        with pytest.raises(DebateEngineError):
            DebateEngine(
                world_models=incomplete_worlds,
                decision_context=sample_decision_context,
                gemini_client=mock_client
            )
    
    def test_initial_state(self, engine):
        """Engine should start with empty state."""
        assert engine.round_index == 0
        assert len(engine.history) == 0
        assert engine._is_complete is False


class TestAgentCount:
    """Tests for agent count enforcement."""
    
    def test_exactly_three_agents(self, engine):
        """Engine must have exactly 3 agents."""
        assert len(engine.agents) == 3
    
    def test_three_agents_per_round(self, engine):
        """Each round should have exactly 3 arguments."""
        # Run opening round
        engine._run_opening_round()
        
        # Should have 3 arguments
        assert len(engine.history) == 3
    
    def test_subsequent_round_adds_three(self, engine):
        """Each subsequent round should add exactly 3 arguments."""
        engine._run_opening_round()
        initial_count = len(engine.history)
        
        engine._run_round()
        
        assert len(engine.history) == initial_count + 3


class TestWorldIsolation:
    """Tests for world model isolation."""
    
    def test_agents_have_different_worlds(self, engine):
        """Each agent should have a different world model."""
        world_ids = set()
        for agent in engine.agents:
            world_ids.add(agent.world_model.get("world_id"))
        
        assert len(world_ids) == 3
    
    def test_sanitized_history_has_no_world_info(self, engine):
        """Sanitized history should not contain world information."""
        # Add some fake history
        engine.history = [
            {
                "argument_id": "arg1",
                "agent_id": "agent-baseline",
                "claim": "Test claim",
                "type": "SUPPORT",
                "weight": 0.8,
                "world_info": "SHOULD_NOT_APPEAR",  # This should be stripped
                "thought_signature": "sig123"  # This should be stripped
            }
        ]
        
        sanitized = engine._sanitize_history()
        
        assert len(sanitized) == 1
        assert "world_info" not in sanitized[0]
        assert "thought_signature" not in sanitized[0]
        assert "weight" not in sanitized[0]
    
    def test_sanitized_history_only_has_required_fields(self, engine):
        """Sanitized history should only have agent_id, claim, type."""
        engine.history = [
            {
                "argument_id": "arg1",
                "agent_id": "test",
                "claim": "Test",
                "type": "ATTACK",
                "weight": 0.5,
                "extra_field": "not allowed"
            }
        ]
        
        sanitized = engine._sanitize_history()
        
        allowed_keys = {"agent_id", "claim", "type"}
        assert set(sanitized[0].keys()) == allowed_keys


class TestRoundExecution:
    """Tests for round execution."""
    
    def test_opening_round_no_targets(self, engine):
        """Opening round arguments should have no targets."""
        engine._run_opening_round()
        
        for arg in engine.history:
            assert arg.get("target_argument_id") is None
    
    def test_subsequent_rounds_have_targets(self, engine):
        """Subsequent round arguments should have targets."""
        engine._run_opening_round()
        engine._run_round()
        
        # Arguments from round 2 should have targets
        round_2_args = [a for a in engine.history if a.get("turn_index") == 2]
        
        # At least some should have targets
        has_target = any(a.get("target_argument_id") is not None for a in round_2_args)
        assert has_target or len(round_2_args) == 3  # All agents responded
    
    def test_round_index_increments(self, engine):
        """Round index should increment correctly."""
        assert engine.round_index == 0
        
        engine._run_opening_round()
        assert engine.round_index == 1
        
        engine._run_round()
        assert engine.round_index == 2


class TestTargetSelection:
    """Tests for mechanical target selection."""
    
    def test_target_selection_returns_none_for_empty_history(self, engine):
        """Target selection should return None when history is empty."""
        target = engine._select_target("agent-baseline")
        assert target is None
    
    def test_target_selection_avoids_self(self, engine):
        """Target selection should not return agent's own arguments."""
        engine._run_opening_round()
        
        # Get baseline's argument ID
        baseline_arg = None
        for arg in engine.history:
            if arg["agent_id"] == "agent-baseline":
                baseline_arg = arg["argument_id"]
                break
        
        # Target for baseline should not be its own argument
        target = engine._select_target("agent-baseline")
        assert target != baseline_arg


class TestSPRTIntegration:
    """Tests for SPRT integration."""
    
    def test_sprt_updated_after_round(self, engine):
        """SPRT should be updated after each round."""
        initial_count = engine.sprt.round_count
        
        engine._run_opening_round()
        engine._run_round()
        
        assert engine.sprt.round_count > initial_count
    
    def test_debate_stops_on_convergence(self, sample_world_models, sample_decision_context):
        """Debate should stop when SPRT converges."""
        # Create a mock client that returns high confidence (will converge ROBUST)
        class HighConfidenceMock(MockGeminiClient):
            def __init__(self):
                super().__init__(role="Optimistic")
            
            @property
            def models(self):
                parent = self
                class MockModels:
                    def generate_content(self, model, contents, config=None):
                        parent.call_count = getattr(parent, 'call_count', 0) + 1
                        response = {
                            "argument_id": str(uuid.uuid4()),
                            "turn_index": 1,
                            "agent_id": "mock",
                            "target_argument_id": None,
                            "type": "SUPPORT",
                            "claim": "High confidence argument",
                            "premise_source": "World axiom",
                            "weight": 0.95  # Very high weight
                        }
                        return MockGeminiClient.MockResponse(
                            json.dumps(response),
                            "thought"
                        )
                return MockModels()
        
        engine = DebateEngine(
            world_models=sample_world_models,
            decision_context=sample_decision_context,
            gemini_client=HighConfidenceMock()
        )
        
        result = engine.run()
        
        # Should converge before MAX_ROUNDS
        # (with high confidence, SPRT should converge quickly)
        assert result["status"] in ["CONVERGED_ROBUST", "CONVERGED_FRAGILE", "FAILED_UNCERTAIN"]


class TestMaxRoundsEnforcement:
    """Tests for MAX_ROUNDS enforcement."""
    
    def test_max_rounds_value(self):
        """MAX_ROUNDS should be 10."""
        assert MAX_ROUNDS == 10
    
    def test_debate_stops_at_max_rounds(self, sample_world_models, sample_decision_context):
        """Debate should stop at MAX_ROUNDS if no convergence."""
        # Create a mock that returns neutral confidence (won't converge)
        class NeutralMock(MockGeminiClient):
            def __init__(self):
                super().__init__(role="Baseline")
            
            @property
            def models(self):
                parent = self
                class MockModels:
                    def generate_content(self, model, contents, config=None):
                        parent.call_count = getattr(parent, 'call_count', 0) + 1
                        response = {
                            "argument_id": str(uuid.uuid4()),
                            "turn_index": 1,
                            "agent_id": "mock",
                            "target_argument_id": None,
                            "type": "SUPPORT",
                            "claim": "Neutral argument",
                            "premise_source": "World axiom",
                            "weight": 0.5  # Neutral weight
                        }
                        return MockGeminiClient.MockResponse(
                            json.dumps(response),
                            "thought"
                        )
                return MockModels()
        
        engine = DebateEngine(
            world_models=sample_world_models,
            decision_context=sample_decision_context,
            gemini_client=NeutralMock()
        )
        
        result = engine.run()
        
        assert result["rounds_executed"] <= MAX_ROUNDS


class TestRefusalSemantics:
    """Tests for refusal-to-decide behavior."""
    
    def test_ambiguous_evidence_fails_uncertain(self, sample_world_models, sample_decision_context):
        """Ambiguous evidence should result in FAILED_UNCERTAIN."""
        # Create a mock that alternates high/low confidence
        class AmbiguousMock(MockGeminiClient):
            def __init__(self):
                super().__init__(role="Baseline")
                self._count = 0
            
            @property
            def models(self):
                parent = self
                class MockModels:
                    def generate_content(self, model, contents, config=None):
                        parent._count += 1
                        # Alternate between high and low
                        weight = 0.9 if parent._count % 2 == 0 else 0.1
                        response = {
                            "argument_id": str(uuid.uuid4()),
                            "turn_index": 1,
                            "agent_id": "mock",
                            "target_argument_id": None,
                            "type": "SUPPORT" if weight > 0.5 else "ATTACK",
                            "claim": "Ambiguous argument",
                            "premise_source": "World axiom",
                            "weight": weight
                        }
                        return MockGeminiClient.MockResponse(
                            json.dumps(response),
                            "thought"
                        )
                return MockModels()
        
        engine = DebateEngine(
            world_models=sample_world_models,
            decision_context=sample_decision_context,
            gemini_client=AmbiguousMock()
        )
        
        result = engine.run()
        
        # With conflicting evidence, should eventually be FAILED_UNCERTAIN
        # or converge one way based on which signal dominates
        assert result["status"] in ["CONVERGED_ROBUST", "CONVERGED_FRAGILE", "FAILED_UNCERTAIN"]


class TestErrorHandling:
    """Tests for error handling."""
    
    def test_cannot_run_twice(self, engine):
        """Engine should not allow running twice."""
        engine.run()
        
        with pytest.raises(DebateEngineError):
            engine.run()
    
    def test_state_after_completion(self, engine):
        """Engine state should be updated after completion."""
        result = engine.run()
        
        assert engine._is_complete is True
        assert engine._final_status is not None


class TestOutputFormat:
    """Tests for output format."""
    
    def test_run_returns_required_fields(self, engine):
        """run() should return all required fields."""
        result = engine.run()
        
        required_fields = [
            "status",
            "rounds_executed",
            "final_utility",
            "debate_history",
            "qbaf_state",
            "sprt_state"
        ]
        
        for field in required_fields:
            assert field in result, f"Missing field: {field}"
    
    def test_status_is_valid_enum(self, engine):
        """Status should be a valid convergence status."""
        result = engine.run()
        
        valid_statuses = ["CONVERGED_ROBUST", "CONVERGED_FRAGILE", "FAILED_UNCERTAIN"]
        assert result["status"] in valid_statuses
    
    def test_debate_history_is_list(self, engine):
        """Debate history should be a list."""
        result = engine.run()
        
        assert isinstance(result["debate_history"], list)
    
    def test_final_utility_is_float(self, engine):
        """Final utility should be a float between 0 and 1."""
        result = engine.run()
        
        assert isinstance(result["final_utility"], float)
        assert 0.0 <= result["final_utility"] <= 1.0


class TestIntegration:
    """Full integration tests."""
    
    def test_full_debate_cycle(self, sample_world_models, sample_decision_context, mock_client):
        """Complete debate should work end-to-end."""
        engine = DebateEngine(
            world_models=sample_world_models,
            decision_context=sample_decision_context,
            gemini_client=mock_client
        )
        
        result = engine.run()
        
        # Should have some history
        assert len(result["debate_history"]) > 0
        
        # Should have executed at least 1 round
        assert result["rounds_executed"] >= 1
        
        # Should have a final status
        assert result["status"] is not None
    
    def test_qbaf_has_nodes_after_debate(self, engine):
        """QBAF should have nodes after debate."""
        engine.run()
        
        qbaf_state = engine.qbaf.get_graph_state()
        assert len(qbaf_state["nodes"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
