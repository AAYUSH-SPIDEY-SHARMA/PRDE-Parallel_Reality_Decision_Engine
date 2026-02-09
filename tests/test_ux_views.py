"""
PRDE UX Views Tests
Phase 6.4 / Test Suite 2

Tests for:
- Read-only view generation
- All 6 view types
- No edit controls
- Refusal explanation
"""

import pytest
from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.ux_views import (
    ViewConfig,
    DecisionIntakeView,
    WorldComparisonView,
    DebatePlaybackView,
    SPRTTrajectoryView,
    RefusalExplanationView,
    ExportView,
    ViewFactory
)


# Test Fixtures

@pytest.fixture
def sample_snapshot():
    """Create sample snapshot for view tests."""
    return RunSnapshot(
        run_id="test-view-001",
        input_query="Should we expand into new markets?",
        decision_context={},
        world_models=[
            {
                "world_type": "optimistic",
                "steep": {
                    "social": "Favorable demographics",
                    "technological": "Rapid adoption",
                    "economic": "Strong growth",
                    "environmental": "Sustainable",
                    "political": "Stable"
                },
                "axioms": ["Market expands", "Tech succeeds"],
                "stance": "FAVORS",
                "stance_explanation": "Conditions favor expansion"
            },
            {
                "world_type": "baseline",
                "steep": {
                    "social": "Mixed trends",
                    "technological": "Gradual progress",
                    "economic": "Moderate growth",
                    "environmental": "Challenges",
                    "political": "Minor volatility"
                },
                "axioms": ["Current trends continue"],
                "stance": "CONDITIONAL"
            },
            {
                "world_type": "pessimistic",
                "steep": {
                    "social": "Resistance",
                    "technological": "Failures",
                    "economic": "Contraction",
                    "environmental": "Constraints",
                    "political": "Pressure"
                },
                "axioms": ["Competition intensifies"],
                "stance": "OPPOSES"
            }
        ],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", []),
            AgentSnapshot("a2", "Baseline", "w2", []),
            AgentSnapshot("a3", "Pessimistic", "w3", [])
        ],
        debate_history=[
            {"argument_id": "arg-1", "agent_id": "a1", "type": "SUPPORT",
             "summary": "Market analysis shows strong potential", "weight": 0.8},
            {"argument_id": "arg-2", "agent_id": "a3", "type": "ATTACK",
             "target_argument_id": "arg-1", "summary": "Competition risk", "weight": 0.6}
        ],
        qbaf_state={},
        sprt_state={
            "log_likelihood_ratio": 3.2,
            "upper_threshold": 2.94,
            "lower_threshold": -2.94,
            "rounds_executed": 5,
            "llr_history": [0.5, 1.2, 1.8, 2.5, 3.2]
        },
        final_status="CONVERGED_ROBUST",
        final_utility=0.78,
        refusal_reason=None,
        audit_hash_head="abc123"
    )


@pytest.fixture
def refusal_snapshot():
    """Create snapshot representing refusal."""
    return RunSnapshot(
        run_id="test-refusal-001",
        input_query="Risky expansion decision",
        decision_context={},
        world_models=[{"world_type": "baseline"}],
        agents=[AgentSnapshot("a1", "Baseline", "w1", [])],
        debate_history=[],
        qbaf_state={},
        sprt_state={
            "log_likelihood_ratio": 0.5,
            "upper_threshold": 2.94,
            "lower_threshold": -2.94,
            "rounds_executed": 10
        },
        final_status="FAILED_UNCERTAIN",
        final_utility=0.5,
        refusal_reason="Could not reach consensus across worlds",
        audit_hash_head="def456"
    )


# ViewConfig Tests

class TestViewConfig:
    """Tests for view configuration."""
    
    def test_default_readonly(self):
        """Default config is read-only."""
        config = ViewConfig()
        assert config.readonly is True
    
    def test_default_show_uncertainty(self):
        """Default shows uncertainty."""
        config = ViewConfig()
        assert config.show_uncertainty is True
    
    def test_default_no_collapse(self):
        """Default doesn't collapse summaries."""
        config = ViewConfig()
        assert config.collapse_summaries is False
    
    def test_default_no_edit_controls(self):
        """Default has no edit controls."""
        config = ViewConfig()
        assert config.enable_edit_controls is False


# Decision Intake View Tests

class TestDecisionIntakeView:
    """Tests for decision intake view."""
    
    @pytest.fixture
    def view(self):
        return DecisionIntakeView()
    
    def test_render_returns_dict(self, view):
        """Render returns dictionary."""
        result = view.render()
        assert isinstance(result, dict)
    
    def test_has_query_input(self, view):
        """View has query input component."""
        result = view.render()
        components = result["components"]
        query_input = next(c for c in components if c["id"] == "query_input")
        assert query_input is not None
    
    def test_has_safety_notice(self, view):
        """View has safety notice."""
        result = view.render()
        components = result["components"]
        notice = next(c for c in components if c["type"] == "notice")
        assert "refuse" in notice["content"].lower()
    
    def test_lists_forbidden_elements(self, view):
        """View lists forbidden elements."""
        result = view.render()
        assert "parameter_sliders" in result["forbidden_elements"]
        assert "threshold_inputs" in result["forbidden_elements"]


# World Comparison View Tests

class TestWorldComparisonView:
    """Tests for world comparison view."""
    
    @pytest.fixture
    def view(self):
        return WorldComparisonView()
    
    def test_render_returns_dict(self, view, sample_snapshot):
        """Render returns dictionary."""
        result = view.render(sample_snapshot)
        assert isinstance(result, dict)
    
    def test_view_is_readonly(self, view, sample_snapshot):
        """View is marked read-only."""
        result = view.render(sample_snapshot)
        assert result["readonly"] is True
    
    def test_renders_all_worlds(self, view, sample_snapshot):
        """All 3 worlds are rendered."""
        result = view.render(sample_snapshot)
        assert len(result["worlds"]) == 3
    
    def test_world_cards_readonly(self, view, sample_snapshot):
        """World cards are all read-only."""
        result = view.render(sample_snapshot)
        for world in result["worlds"]:
            assert world["readonly"] is True
            assert world["editable"] is False
    
    def test_has_forbidden_elements(self, view, sample_snapshot):
        """View lists forbidden elements."""
        result = view.render(sample_snapshot)
        assert "edit_button" in result["forbidden_elements"]
        assert "slider" in result["forbidden_elements"]


# Debate Playback View Tests

class TestDebatePlaybackView:
    """Tests for debate playback view."""
    
    @pytest.fixture
    def view(self):
        return DebatePlaybackView()
    
    def test_render_returns_dict(self, view, sample_snapshot):
        """Render returns dictionary."""
        result = view.render(sample_snapshot)
        assert isinstance(result, dict)
    
    def test_chronological_display(self, view, sample_snapshot):
        """Arguments displayed chronologically."""
        result = view.render(sample_snapshot)
        assert result["display_mode"] == "chronological"
    
    def test_arguments_have_sequence(self, view, sample_snapshot):
        """Arguments have sequence numbers."""
        result = view.render(sample_snapshot)
        for i, arg in enumerate(result["arguments"]):
            assert arg["sequence"] == i + 1
    
    def test_arguments_readonly(self, view, sample_snapshot):
        """Arguments are read-only."""
        result = view.render(sample_snapshot)
        for arg in result["arguments"]:
            assert arg["readonly"] is True
    
    def test_original_text_flag(self, view, sample_snapshot):
        """Original text flag is set."""
        result = view.render(sample_snapshot)
        for arg in result["arguments"]:
            assert arg["original_text"] is True


# SPRT Trajectory View Tests

class TestSPRTTrajectoryView:
    """Tests for SPRT trajectory view."""
    
    @pytest.fixture
    def view(self):
        return SPRTTrajectoryView()
    
    def test_render_returns_dict(self, view, sample_snapshot):
        """Render returns dictionary."""
        result = view.render(sample_snapshot)
        assert isinstance(result, dict)
    
    def test_has_chart_data(self, view, sample_snapshot):
        """View has chart data."""
        result = view.render(sample_snapshot)
        assert "chart" in result
        assert result["chart"]["type"] == "line_chart"
    
    def test_has_thresholds(self, view, sample_snapshot):
        """Chart includes thresholds."""
        result = view.render(sample_snapshot)
        thresholds = result["chart"]["data"]["thresholds"]
        assert len(thresholds) == 2
    
    def test_has_summary(self, view, sample_snapshot):
        """View has summary."""
        result = view.render(sample_snapshot)
        summary = result["summary"]
        assert "final_llr" in summary
        assert "convergence" in summary
    
    def test_convergence_determined(self, view, sample_snapshot):
        """Convergence status is determined."""
        result = view.render(sample_snapshot)
        convergence = result["summary"]["convergence"]
        assert convergence["status"] == "CONVERGED_ROBUST"


# Refusal Explanation View Tests

class TestRefusalExplanationView:
    """Tests for refusal explanation view."""
    
    @pytest.fixture
    def view(self):
        return RefusalExplanationView()
    
    def test_render_for_refusal(self, view, refusal_snapshot):
        """Render works for refusal snapshot."""
        result = view.render(refusal_snapshot)
        assert result["view_type"] == "refusal_explanation"
        assert result["status"] == "REFUSAL"
    
    def test_not_applicable_for_converged(self, view, sample_snapshot):
        """View not applicable for converged snapshots."""
        result = view.render(sample_snapshot)
        assert result["applicable"] is False
    
    def test_has_headline(self, view, refusal_snapshot):
        """Refusal has safety headline."""
        result = view.render(refusal_snapshot)
        assert "safety" in result["headline"].lower() and "cannot" in result["headline"].lower()
    
    def test_has_finality_notice(self, view, refusal_snapshot):
        """Refusal has finality notice."""
        result = view.render(refusal_snapshot)
        assert "final" in result["finality_notice"].lower()
    
    def test_forbidden_actions_listed(self, view, refusal_snapshot):
        """Forbidden actions are listed."""
        result = view.render(refusal_snapshot)
        assert "retry" in result["forbidden_actions"]
        assert "override" in result["forbidden_actions"]
    
    def test_export_action_available(self, view, refusal_snapshot):
        """Export action is available."""
        result = view.render(refusal_snapshot)
        action_ids = [a["id"] for a in result["available_actions"]]
        assert "export_proof" in action_ids


# Export View Tests

class TestExportView:
    """Tests for export view."""
    
    @pytest.fixture
    def view(self):
        return ExportView()
    
    def test_render_returns_dict(self, view):
        """Render returns dictionary."""
        result = view.render("run-123")
        assert isinstance(result, dict)
    
    def test_has_export_options(self, view):
        """View has export options."""
        result = view.render("run-123")
        assert len(result["export_options"]) >= 4
    
    def test_proof_bundle_option(self, view):
        """Proof bundle export available."""
        result = view.render("run-123")
        options = {o["id"]: o for o in result["export_options"]}
        assert "export_proof_bundle" in options
    
    def test_claims_option(self, view):
        """Formal claims export available."""
        result = view.render("run-123")
        options = {o["id"]: o for o in result["export_options"]}
        assert "export_claims" in options
    
    def test_run_id_in_endpoints(self, view):
        """Run ID is in export endpoints."""
        result = view.render("run-123")
        for option in result["export_options"]:
            assert "run-123" in option["endpoint"]


# View Factory Tests

class TestViewFactory:
    """Tests for view factory."""
    
    @pytest.fixture
    def factory(self):
        return ViewFactory()
    
    def test_factory_has_all_views(self, factory):
        """Factory has all view generators."""
        assert factory.intake is not None
        assert factory.world_comparison is not None
        assert factory.debate_playback is not None
        assert factory.sprt_trajectory is not None
        assert factory.refusal_explanation is not None
        assert factory.export is not None
    
    def test_create_full_result_view(self, factory, sample_snapshot):
        """Full result view created."""
        result = factory.create_full_result_view(sample_snapshot)
        
        assert result["run_id"] == sample_snapshot.run_id
        assert result["status"] == "CONVERGED_ROBUST"
        assert result["readonly"] is True
    
    def test_full_view_has_all_views(self, factory, sample_snapshot):
        """Full view contains all sub-views."""
        result = factory.create_full_result_view(sample_snapshot)
        views = result["views"]
        
        assert "world_comparison" in views
        assert "debate_playback" in views
        assert "sprt_trajectory" in views
        assert "export" in views
    
    def test_refusal_view_included_for_refusal(self, factory, refusal_snapshot):
        """Refusal explanation included for refusal."""
        result = factory.create_full_result_view(refusal_snapshot)
        
        assert result["is_refusal"] is True
        assert "refusal_explanation" in result["views"]
    
    def test_no_refusal_view_for_converged(self, factory, sample_snapshot):
        """No refusal explanation for converged."""
        result = factory.create_full_result_view(sample_snapshot)
        
        assert result["is_refusal"] is False
