"""
Unit Tests for PRDE Orchestrator
Phase 5 / Task 3

Tests verify:
1. End-to-end success (ROBUST)
2. End-to-end failure (FRAGILE)
3. End-to-end refusal (FAILED_UNCERTAIN)
4. Ambiguous input rejection
5. Determinism (same input → same output)
6. World disagreement preserved
7. Refusal explanation correctness
8. Correct call order
9. No component skipped
10. Output schema integrity
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch, MagicMock

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.orchestrator import PRDEOrchestrator, run_prde
from prde.exceptions import (
    DecisionCompilationError,
    WorldGenerationError,
    AgentExecutionError,
    DebateExecutionError
)
from prde.sprt import ConvergenceStatus


@pytest.fixture
def orchestrator():
    """Create a PRDEOrchestrator instance."""
    return PRDEOrchestrator()


@pytest.fixture
def mock_robust_debate_result():
    """Mock debate result with CONVERGED_ROBUST status."""
    return {
        "status": "CONVERGED_ROBUST",
        "rounds_executed": 5,
        "final_utility": 0.85,
        "debate_history": [{"agent_id": "Optimistic", "claim": "Test"}],
        "qbaf_state": {"nodes": 3},
        "sprt_state": {"status": "CONVERGED_ROBUST"}
    }


@pytest.fixture
def mock_fragile_debate_result():
    """Mock debate result with CONVERGED_FRAGILE status."""
    return {
        "status": "CONVERGED_FRAGILE",
        "rounds_executed": 7,
        "final_utility": 0.55,
        "debate_history": [{"agent_id": "Baseline", "claim": "Test"}],
        "qbaf_state": {"nodes": 6},
        "sprt_state": {"status": "CONVERGED_FRAGILE"}
    }


@pytest.fixture
def mock_uncertain_debate_result():
    """Mock debate result with FAILED_UNCERTAIN status."""
    return {
        "status": "FAILED_UNCERTAIN",
        "rounds_executed": 10,
        "final_utility": 0.45,
        "debate_history": [{"agent_id": "Pessimistic", "claim": "Test"}],
        "qbaf_state": {"nodes": 9},
        "sprt_state": {"status": "FAILED_UNCERTAIN"}
    }


class TestBasicExecution:
    """Basic execution tests."""
    
    def test_run_returns_dict(self, orchestrator):
        """Run should return a dictionary."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            result = orchestrator.run("Should we invest in solar energy?")
            assert isinstance(result, dict)
    
    def test_run_has_all_required_fields(self, orchestrator):
        """Result should have all required schema fields."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            result = orchestrator.run("Should we invest in solar energy?")
            
            required_fields = [
                "status", "decision_context", "worlds", "rounds_executed",
                "final_utility", "qbaf_state", "sprt_state", "debate_history",
                "refusal_reason"
            ]
            
            for field in required_fields:
                assert field in result, f"Missing field: {field}"


class TestRobustConvergence:
    """Tests for CONVERGED_ROBUST status."""
    
    def test_robust_status_preserved(self, orchestrator, mock_robust_debate_result):
        """ROBUST status should be preserved in output."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_robust_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            assert result["status"] == "CONVERGED_ROBUST"
    
    def test_robust_no_refusal(self, orchestrator, mock_robust_debate_result):
        """ROBUST result should not have refusal reason."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_robust_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            assert result["refusal_reason"] is None
    
    def test_robust_has_positive_utility(self, orchestrator, mock_robust_debate_result):
        """ROBUST result should have positive utility."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_robust_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            assert result["final_utility"] > 0


class TestFragileConvergence:
    """Tests for CONVERGED_FRAGILE status."""
    
    def test_fragile_status_preserved(self, orchestrator, mock_fragile_debate_result):
        """FRAGILE status should be preserved in output."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_fragile_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            assert result["status"] == "CONVERGED_FRAGILE"
    
    def test_fragile_no_refusal(self, orchestrator, mock_fragile_debate_result):
        """FRAGILE result should not have refusal reason."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_fragile_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            assert result["refusal_reason"] is None


class TestUncertainRefusal:
    """Tests for FAILED_UNCERTAIN status (refusal)."""
    
    def test_uncertain_status_preserved(self, orchestrator, mock_uncertain_debate_result):
        """UNCERTAIN status should be preserved in output."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_uncertain_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            assert result["status"] == "FAILED_UNCERTAIN"
    
    def test_uncertain_has_refusal_reason(self, orchestrator, mock_uncertain_debate_result):
        """UNCERTAIN result MUST have refusal reason."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_uncertain_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            assert result["refusal_reason"] is not None
            assert len(result["refusal_reason"]) > 0
    
    def test_refusal_mentions_world_conflict(self, orchestrator, mock_uncertain_debate_result):
        """Refusal reason should mention world disagreement."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_uncertain_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            refusal = result["refusal_reason"].lower()
            assert "conflict" in refusal or "unresolved" in refusal or \
                   "parallel" in refusal or "realities" in refusal
    
    def test_refusal_not_human_like(self, orchestrator, mock_uncertain_debate_result):
        """Refusal reason should be machine-generated, not apologetic."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_uncertain_debate_result
            result = orchestrator.run("Should we invest in solar energy?")
            
            refusal = result["refusal_reason"].lower()
            # Should NOT contain apologetic language
            assert "sorry" not in refusal
            assert "unfortunately" not in refusal
            assert "cannot help" not in refusal
    
    def test_refusal_is_deterministic(self, orchestrator, mock_uncertain_debate_result):
        """Refusal reason should be identical for same input."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = mock_uncertain_debate_result
            
            result1 = orchestrator.run("Should we invest in solar energy?")
            result2 = orchestrator.run("Should we invest in solar energy?")
            
            assert result1["refusal_reason"] == result2["refusal_reason"]


class TestAmbiguousInputRejection:
    """Tests for ambiguous input handling."""
    
    def test_empty_query_rejected(self, orchestrator):
        """Empty query should raise DecisionCompilationError."""
        with pytest.raises(DecisionCompilationError):
            orchestrator.run("")
    
    def test_whitespace_query_rejected(self, orchestrator):
        """Whitespace-only query should raise DecisionCompilationError."""
        with pytest.raises(DecisionCompilationError):
            orchestrator.run("   \n\t  ")
    
    def test_too_short_query_rejected(self, orchestrator):
        """Too short query should raise DecisionCompilationError."""
        with pytest.raises(DecisionCompilationError):
            orchestrator.run("Yes")
    
    def test_non_decision_rejected(self, orchestrator):
        """Non-decision statement should raise DecisionCompilationError."""
        with pytest.raises(DecisionCompilationError):
            orchestrator.run("The weather is nice today")


class TestDeterminism:
    """Tests for deterministic output."""
    
    def test_same_input_same_decision_context(self, orchestrator):
        """Same input should produce same decision context."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            
            result1 = orchestrator.run("Should we invest in AI?")
            result2 = orchestrator.run("Should we invest in AI?")
            
            # Decision context should be identical (except decision_id)
            ctx1 = {k: v for k, v in result1["decision_context"].items() 
                    if k != "decision_id"}
            ctx2 = {k: v for k, v in result2["decision_context"].items() 
                    if k != "decision_id"}
            
            assert ctx1 == ctx2
    
    def test_same_input_same_worlds(self, orchestrator):
        """Same input should produce same worlds (excluding dynamic IDs)."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            
            result1 = orchestrator.run("Should we invest in AI?")
            result2 = orchestrator.run("Should we invest in AI?")
            
            # Worlds should be identical except for world_id (which derives from decision_id)
            for w1, w2 in zip(result1["worlds"], result2["worlds"]):
                w1_without_id = {k: v for k, v in w1.items() if k != "world_id"}
                w2_without_id = {k: v for k, v in w2.items() if k != "world_id"}
                assert w1_without_id == w2_without_id


class TestWorldDisagreement:
    """Tests to verify world disagreement is preserved."""
    
    def test_three_worlds_generated(self, orchestrator):
        """Should generate exactly 3 worlds."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            result = orchestrator.run("Should we invest in solar energy?")
            
            assert len(result["worlds"]) == 3
    
    def test_worlds_have_different_types(self, orchestrator):
        """Worlds should have different types."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            result = orchestrator.run("Should we invest in solar energy?")
            
            world_types = [w["world_type"] for w in result["worlds"]]
            assert "OPTIMISTIC" in world_types
            assert "BASELINE" in world_types
            assert "PESSIMISTIC" in world_types
    
    def test_worlds_have_different_stances(self, orchestrator):
        """Worlds should have different decision stances."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            result = orchestrator.run("Should we invest in solar energy?")
            
            stances = [w["decision_stance"] for w in result["worlds"]]
            assert "FAVORS" in stances
            assert "CONDITIONAL" in stances
            assert "OPPOSES" in stances


class TestPipelineOrder:
    """Tests to verify correct pipeline order."""
    
    def test_compile_called_first(self, orchestrator):
        """Decision compilation should be called first."""
        call_order = []
        
        original_compile = orchestrator._compile_decision
        original_generate = orchestrator._generate_worlds
        
        def mock_compile(query):
            call_order.append("compile")
            return original_compile(query)
        
        def mock_generate(ctx):
            call_order.append("generate")
            return original_generate(ctx)
        
        with patch.object(orchestrator, '_compile_decision', mock_compile):
            with patch.object(orchestrator, '_generate_worlds', mock_generate):
                with patch.object(orchestrator, '_run_debate') as mock_debate:
                    mock_debate.return_value = {
                        "status": "CONVERGED_ROBUST",
                        "rounds_executed": 3,
                        "final_utility": 0.8,
                        "debate_history": [],
                        "qbaf_state": {},
                        "sprt_state": {}
                    }
                    orchestrator.run("Should we invest in solar energy?")
        
        assert call_order[0] == "compile"
        assert call_order[1] == "generate"
    
    def test_all_pipeline_stages_executed(self, orchestrator):
        """All pipeline stages should be executed."""
        stages = []
        
        with patch.object(orchestrator, '_compile_decision') as mock1:
            mock1.return_value = {"decision_id": "test", "query": "test"}
            with patch.object(orchestrator, '_generate_worlds') as mock2:
                mock2.return_value = [
                    {"world_type": "OPTIMISTIC", "decision_stance": "FAVORS"},
                    {"world_type": "BASELINE", "decision_stance": "CONDITIONAL"},
                    {"world_type": "PESSIMISTIC", "decision_stance": "OPPOSES"}
                ]
                with patch.object(orchestrator, '_init_agents') as mock3:
                    mock3.return_value = [Mock(), Mock(), Mock()]
                    with patch.object(orchestrator, '_run_debate') as mock4:
                        mock4.return_value = {
                            "status": "CONVERGED_ROBUST",
                            "rounds_executed": 3,
                            "final_utility": 0.8,
                            "debate_history": [],
                            "qbaf_state": {},
                            "sprt_state": {}
                        }
                        orchestrator.run("test query")
        
        mock1.assert_called_once()
        mock2.assert_called_once()
        mock3.assert_called_once()
        mock4.assert_called_once()


class TestErrorHandling:
    """Tests for error handling."""
    
    def test_compilation_error_propagates(self, orchestrator):
        """DecisionCompilationError should propagate."""
        with patch.object(orchestrator.decision_compiler, 'compile') as mock:
            mock.side_effect = DecisionCompilationError("Test error")
            
            with pytest.raises(DecisionCompilationError):
                orchestrator.run("test")
    
    def test_world_generation_error_propagates(self, orchestrator):
        """WorldGenerationError should propagate."""
        with patch.object(orchestrator.world_generator, 'generate') as mock:
            mock.side_effect = WorldGenerationError("Test error")
            
            with pytest.raises(WorldGenerationError):
                orchestrator.run("Should we invest in AI?")
    
    def test_errors_not_swallowed(self, orchestrator):
        """Errors should never be silently swallowed."""
        with patch.object(orchestrator, '_compile_decision') as mock:
            mock.side_effect = Exception("Unexpected error")
            
            with pytest.raises(Exception):
                orchestrator.run("test")


class TestOutputSchema:
    """Tests for output schema integrity."""
    
    def test_decision_context_included(self, orchestrator):
        """Decision context should be included in output."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            result = orchestrator.run("Should we invest in AI?")
            
            assert "decision_context" in result
            assert "query" in result["decision_context"]
    
    def test_worlds_included(self, orchestrator):
        """Worlds should be included in output."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {}
            }
            result = orchestrator.run("Should we invest in AI?")
            
            assert "worlds" in result
            assert len(result["worlds"]) == 3
    
    def test_qbaf_state_included(self, orchestrator):
        """QBAF state should be included in output."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {"test": "value"},
                "sprt_state": {}
            }
            result = orchestrator.run("Should we invest in AI?")
            
            assert "qbaf_state" in result
    
    def test_sprt_state_included(self, orchestrator):
        """SPRT state should be included in output."""
        with patch.object(orchestrator, '_run_debate') as mock_debate:
            mock_debate.return_value = {
                "status": "CONVERGED_ROBUST",
                "rounds_executed": 3,
                "final_utility": 0.8,
                "debate_history": [],
                "qbaf_state": {},
                "sprt_state": {"test": "value"}
            }
            result = orchestrator.run("Should we invest in AI?")
            
            assert "sprt_state" in result


class TestConvenienceFunction:
    """Tests for run_prde convenience function."""
    
    def test_run_prde_works(self):
        """run_prde should work like orchestrator.run."""
        with patch('prde.orchestrator.PRDEOrchestrator') as mock_class:
            mock_instance = Mock()
            mock_instance.run.return_value = {"status": "CONVERGED_ROBUST"}
            mock_class.return_value = mock_instance
            
            result = run_prde("Should we invest?")
            
            assert isinstance(result, dict)


class TestAgentInitialization:
    """Tests for agent initialization."""
    
    def test_three_agents_created(self, orchestrator):
        """Should create exactly 3 agents."""
        worlds = [
            {"world_type": "OPTIMISTIC", "world_id": "1"},
            {"world_type": "BASELINE", "world_id": "2"},
            {"world_type": "PESSIMISTIC", "world_id": "3"}
        ]
        decision_context = {"decision_id": "test", "query": "test"}
        
        agents = orchestrator._init_agents(worlds, decision_context)
        
        assert len(agents) == 3
    
    def test_agents_have_correct_ids(self, orchestrator):
        """Agents should have correct role IDs."""
        worlds = [
            {"world_type": "OPTIMISTIC", "world_id": "1"},
            {"world_type": "BASELINE", "world_id": "2"},
            {"world_type": "PESSIMISTIC", "world_id": "3"}
        ]
        decision_context = {"decision_id": "test", "query": "test"}
        
        agents = orchestrator._init_agents(worlds, decision_context)
        
        agent_ids = [a.agent_id for a in agents]
        assert "agent-optimistic" in agent_ids
        assert "agent-baseline" in agent_ids
        assert "agent-pessimistic" in agent_ids


class TestRefusalReasonGeneration:
    """Tests for refusal reason generation."""
    
    def test_refusal_includes_decision_variable(self, orchestrator):
        """Refusal should include the decision variable."""
        decision_context = {
            "decision_variable": "Nuclear Energy Investment",
            "query": "test"
        }
        worlds = [
            {"world_type": "OPTIMISTIC", "decision_stance": "FAVORS", "axioms": ["A"]},
            {"world_type": "BASELINE", "decision_stance": "CONDITIONAL", "axioms": ["B"]},
            {"world_type": "PESSIMISTIC", "decision_stance": "OPPOSES", "axioms": ["C"]}
        ]
        debate_result = {
            "rounds_executed": 10,
            "final_utility": 0.45
        }
        
        refusal = orchestrator._generate_refusal_reason(
            decision_context, worlds, debate_result
        )
        
        assert "Nuclear Energy Investment" in refusal
    
    def test_refusal_includes_rounds(self, orchestrator):
        """Refusal should include number of debate rounds."""
        decision_context = {"decision_variable": "Test", "query": "test"}
        worlds = [
            {"world_type": "OPTIMISTIC", "decision_stance": "FAVORS", "axioms": ["A"]},
            {"world_type": "BASELINE", "decision_stance": "CONDITIONAL", "axioms": ["B"]},
            {"world_type": "PESSIMISTIC", "decision_stance": "OPPOSES", "axioms": ["C"]}
        ]
        debate_result = {"rounds_executed": 10, "final_utility": 0.45}
        
        refusal = orchestrator._generate_refusal_reason(
            decision_context, worlds, debate_result
        )
        
        assert "10" in refusal
    
    def test_refusal_ends_with_refuse_to_decide(self, orchestrator):
        """Refusal should end with REFUSE_TO_DECIDE."""
        decision_context = {"decision_variable": "Test", "query": "test"}
        worlds = [
            {"world_type": "OPTIMISTIC", "decision_stance": "FAVORS", "axioms": ["A"]},
            {"world_type": "BASELINE", "decision_stance": "CONDITIONAL", "axioms": ["B"]},
            {"world_type": "PESSIMISTIC", "decision_stance": "OPPOSES", "axioms": ["C"]}
        ]
        debate_result = {"rounds_executed": 10, "final_utility": 0.45}
        
        refusal = orchestrator._generate_refusal_reason(
            decision_context, worlds, debate_result
        )
        
        assert refusal.endswith("REFUSE_TO_DECIDE.")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
