"""
PRDE UX Boundary Tests
Phase 6.4 / Test Suite 1

Tests for:
- Prohibited action enforcement
- Rerun friction
- Refusal UI invariants
- View constraint validation
"""

import pytest
import time
from prde.ux_boundary import (
    ProhibitedAction,
    ViewConstraint,
    RerunGuard,
    RefusalRenderer,
    InteractionAudit,
    UXBoundaryEnforcer,
    UXViolation,
    RerunDenied,
    RerunRequest
)


# Prohibited Action Tests

class TestProhibitedActions:
    """Tests for prohibited action enumeration."""
    
    def test_force_decision_prohibited(self):
        """Force decision is a prohibited action."""
        assert ProhibitedAction.FORCE_DECISION.value == "force_decision"
    
    def test_override_refusal_prohibited(self):
        """Override refusal is a prohibited action."""
        assert ProhibitedAction.OVERRIDE_REFUSAL.value == "override_refusal"
    
    def test_proceed_anyway_prohibited(self):
        """Proceed anyway is a prohibited action."""
        assert ProhibitedAction.PROCEED_ANYWAY.value == "proceed_anyway"
    
    def test_edit_world_model_prohibited(self):
        """Edit world model is a prohibited action."""
        assert ProhibitedAction.EDIT_WORLD_MODEL.value == "edit_world_model"
    
    def test_edit_agent_weights_prohibited(self):
        """Edit agent weights is a prohibited action."""
        assert ProhibitedAction.EDIT_AGENT_WEIGHTS.value == "edit_agent_weights"
    
    def test_edit_argument_strength_prohibited(self):
        """Edit argument strength is a prohibited action."""
        assert ProhibitedAction.EDIT_ARGUMENT_STRENGTH.value == "edit_argument_strength"
    
    def test_edit_sprt_threshold_prohibited(self):
        """Edit SPRT threshold is a prohibited action."""
        assert ProhibitedAction.EDIT_SPRT_THRESHOLD.value == "edit_sprt_threshold"
    
    def test_hide_uncertainty_prohibited(self):
        """Hide uncertainty is a prohibited action."""
        assert ProhibitedAction.HIDE_UNCERTAINTY.value == "hide_uncertainty"
    
    def test_collapse_to_score_prohibited(self):
        """Collapse to score is a prohibited action."""
        assert ProhibitedAction.COLLAPSE_TO_SCORE.value == "collapse_to_score"
    
    def test_silent_rerun_prohibited(self):
        """Silent rerun is a prohibited action."""
        assert ProhibitedAction.SILENT_RERUN.value == "silent_rerun"
    
    def test_retry_until_robust_prohibited(self):
        """Retry until robust is a prohibited action."""
        assert ProhibitedAction.RETRY_UNTIL_ROBUST.value == "retry_until_robust"
    
    def test_total_prohibited_count(self):
        """All 12 prohibited actions defined (including RETRY_WITHOUT_CONTEXT_CHANGE)."""
        assert len(ProhibitedAction) == 12


# View Constraint Tests

class TestViewConstraint:
    """Tests for view constraint validation."""
    
    @pytest.fixture
    def constraint(self):
        return ViewConstraint()
    
    def test_readonly_view_passes(self, constraint):
        """Read-only view data passes validation."""
        view_data = {
            "run_id": "test-123",
            "input_query": "Test query",
            "world_models_readonly": True
        }
        assert constraint.validate_view(view_data) is True
    
    def test_editable_field_fails(self, constraint):
        """Editable field fails validation."""
        view_data = {
            "world_models": {},
            "world_models_readonly": False
        }
        assert constraint.validate_view(view_data) is False
    
    def test_no_edit_controls_passes(self, constraint):
        """UI without edit controls passes."""
        elements = ["button", "div", "span", "text"]
        assert constraint.check_no_edit_controls(elements) is True
    
    def test_slider_control_fails(self, constraint):
        """UI with slider control fails."""
        elements = ["button", "slider", "text"]
        assert constraint.check_no_edit_controls(elements) is False
    
    def test_input_control_fails(self, constraint):
        """UI with input control fails."""
        elements = ["div", "input", "span"]
        assert constraint.check_no_edit_controls(elements) is False
    
    def test_range_control_fails(self, constraint):
        """UI with range control fails."""
        elements = ["range", "button"]
        assert constraint.check_no_edit_controls(elements) is False


# Rerun Guard Tests

class TestRerunGuard:
    """Tests for rerun friction enforcement."""
    
    @pytest.fixture
    def guard(self):
        return RerunGuard()
    
    def test_create_rerun_request(self, guard):
        """Rerun request can be created."""
        request = guard.request_rerun(
            original_run_id="run-123",
            new_query="New query",
            user_acknowledged=True
        )
        assert isinstance(request, RerunRequest)
        assert request.original_run_id == "run-123"
    
    def test_unacknowledged_rerun_denied(self, guard):
        """Unacknowledged rerun is denied."""
        request = guard.request_rerun(
            original_run_id="run-123",
            new_query="Query",
            user_acknowledged=False
        )
        with pytest.raises(RerunDenied) as exc:
            guard.validate_rerun(request)
        assert "acknowledge" in str(exc.value)
    
    def test_acknowledged_rerun_allowed(self, guard):
        """Acknowledged rerun is allowed."""
        request = guard.request_rerun(
            original_run_id="run-123",
            new_query="Query",
            user_acknowledged=True
        )
        assert guard.validate_rerun(request) is True
    
    def test_parameter_change_denied(self, guard):
        """Rerun with parameter changes is denied."""
        request = guard.request_rerun(
            original_run_id="run-123",
            new_query="Query",
            parameter_changes={"threshold": 0.5},
            user_acknowledged=True
        )
        with pytest.raises(RerunDenied) as exc:
            guard.validate_rerun(request)
        assert "parameter" in str(exc.value).lower()
    
    def test_rerun_history_tracked(self, guard):
        """Rerun attempts are tracked."""
        request = guard.request_rerun("run-123", "Query", user_acknowledged=True)
        guard.validate_rerun(request)
        
        history = guard.get_rerun_history()
        assert len(history) == 1
        assert history[0]["original_run_id"] == "run-123"
    
    def test_rerun_count_tracked(self, guard):
        """Rerun count per run is tracked."""
        # Allow cooldown bypass for testing by manipulating _last_rerun_time
        guard._last_rerun_time = None
        
        request1 = guard.request_rerun("run-123", "Query1", user_acknowledged=True)
        guard.validate_rerun(request1)
        guard._last_rerun_time = None  # Reset for test
        
        request2 = guard.request_rerun("run-123", "Query2", user_acknowledged=True)
        guard.validate_rerun(request2)
        
        assert guard.get_rerun_count("run-123") == 2
    
    def test_disclosure_hash_generated(self, guard):
        """Disclosure hash is generated."""
        request = guard.request_rerun("run-123", "Query", user_acknowledged=True)
        assert len(request.disclosure_hash) == 16


# Refusal Renderer Tests

class TestRefusalRenderer:
    """Tests for refusal UI rendering."""
    
    @pytest.fixture
    def renderer(self):
        return RefusalRenderer()
    
    def test_render_refusal_returns_dict(self, renderer):
        """render_refusal returns dictionary."""
        result = renderer.render_refusal(
            run_id="test-123",
            refusal_reason="Cannot reach consensus",
            failed_worlds=["pessimistic"],
            collapsed_axioms=[],
            sprt_state={"log_likelihood_ratio": 0.5}
        )
        assert isinstance(result, dict)
    
    def test_refusal_has_headline(self, renderer):
        """Refusal has safety headline."""
        result = renderer.render_refusal(
            run_id="test",
            refusal_reason="Test",
            failed_worlds=[],
            collapsed_axioms=[],
            sprt_state={}
        )
        assert "safety" in result["headline"].lower() and "cannot" in result["headline"].lower()
    
    def test_refusal_status_terminal(self, renderer):
        """Refusal status is terminal."""
        result = renderer.render_refusal(
            run_id="test",
            refusal_reason="Test",
            failed_worlds=[],
            collapsed_axioms=[],
            sprt_state={}
        )
        assert result["status"] == "REFUSAL"
        assert "terminal" in result["status_class"]
    
    def test_forbidden_actions_listed(self, renderer):
        """Forbidden actions are explicitly listed."""
        result = renderer.render_refusal(
            run_id="test",
            refusal_reason="Test",
            failed_worlds=[],
            collapsed_axioms=[],
            sprt_state={}
        )
        assert "retry" in result["actions_forbidden"]
        assert "override" in result["actions_forbidden"]
        assert "force" in result["actions_forbidden"]
    
    def test_try_again_language_rejected(self, renderer):
        """'Try again' language is rejected."""
        assert renderer.validate_no_retry_language("Please try again") is False
    
    def test_retry_language_rejected(self, renderer):
        """'Please retry' language is rejected."""
        assert renderer.validate_no_retry_language("Please retry with more data") is False
    
    def test_neutral_language_accepted(self, renderer):
        """Neutral language is accepted."""
        assert renderer.validate_no_retry_language("The decision was refused") is True
    
    def test_finality_notice_included(self, renderer):
        """Finality notice is included."""
        result = renderer.render_refusal(
            run_id="test",
            refusal_reason="Test",
            failed_worlds=[],
            collapsed_axioms=[],
            sprt_state={}
        )
        assert "final" in result["notice"].lower()


# Interaction Audit Tests

class TestInteractionAudit:
    """Tests for interaction audit logging."""
    
    @pytest.fixture
    def audit(self):
        return InteractionAudit()
    
    def test_log_interaction_returns_id(self, audit):
        """log_interaction returns interaction ID."""
        interaction_id = audit.log_interaction(
            action_type="query_submitted",
            action_details={"query": "test"},
            run_id="run-123"
        )
        assert isinstance(interaction_id, str)
        assert len(interaction_id) == 8
    
    def test_records_stored(self, audit):
        """Interaction records are stored."""
        audit.log_interaction("test", {}, "run-123")
        records = audit.get_all_records()
        assert len(records) == 1
    
    def test_check_prohibited_action_true(self, audit):
        """Prohibited actions are detected."""
        assert audit.check_prohibited_action("force_decision") is True
        assert audit.check_prohibited_action("override_refusal") is True
    
    def test_check_prohibited_action_false(self, audit):
        """Non-prohibited actions are allowed."""
        assert audit.check_prohibited_action("query_submitted") is False
        assert audit.check_prohibited_action("export_requested") is False
    
    def test_attempt_prohibited_action_raises(self, audit):
        """Attempting prohibited action raises UXViolation."""
        with pytest.raises(UXViolation):
            audit.attempt_prohibited_action(
                ProhibitedAction.FORCE_DECISION,
                run_id="run-123"
            )
    
    def test_prohibited_attempt_logged(self, audit):
        """Prohibited attempts are logged."""
        try:
            audit.attempt_prohibited_action(
                ProhibitedAction.OVERRIDE_REFUSAL,
                run_id="run-123"
            )
        except UXViolation:
            pass
        
        records = audit.get_all_records()
        assert len(records) == 1
        assert "PROHIBITED_ATTEMPT" in records[0].action_type
    
    def test_records_filtered_by_run(self, audit):
        """Records can be filtered by run ID."""
        audit.log_interaction("action1", {}, "run-123")
        audit.log_interaction("action2", {}, "run-456")
        audit.log_interaction("action3", {}, "run-123")
        
        run_123_records = audit.get_records_for_run("run-123")
        assert len(run_123_records) == 2


# UX Boundary Enforcer Tests

class TestUXBoundaryEnforcer:
    """Tests for main UX boundary enforcer."""
    
    @pytest.fixture
    def enforcer(self):
        return UXBoundaryEnforcer()
    
    def test_enforcer_initializes(self, enforcer):
        """Enforcer initializes with all components."""
        assert enforcer.view_constraint is not None
        assert enforcer.rerun_guard is not None
        assert enforcer.refusal_renderer is not None
        assert enforcer.interaction_audit is not None
    
    def test_validate_allowed_action(self, enforcer):
        """Allowed actions pass validation."""
        assert enforcer.validate_action("query_submitted", "run-123") is True
    
    def test_validate_prohibited_action_raises(self, enforcer):
        """Prohibited actions raise UXViolation."""
        with pytest.raises(UXViolation):
            enforcer.validate_action("force_decision", "run-123")
    
    def test_render_converged_result(self, enforcer):
        """Converged result renders correctly."""
        snapshot_dict = {
            "run_id": "test-123",
            "input_query": "Test query",
            "final_status": "CONVERGED_ROBUST",
            "final_utility": 0.85,
            "sprt_state": {}
        }
        trust_verdict = {"trust_level": "STRONG"}
        
        result = enforcer.render_decision_result(snapshot_dict, trust_verdict)
        
        assert result["status"] == "CONVERGED_ROBUST"
        assert result["readonly"] is True
    
    def test_render_refusal_result(self, enforcer):
        """Refusal result renders with refusal UI."""
        snapshot_dict = {
            "run_id": "test-123",
            "input_query": "Test query",
            "final_status": "FAILED_UNCERTAIN",
            "refusal_reason": "Could not reach consensus",
            "sprt_state": {"log_likelihood_ratio": 0.5}
        }
        trust_verdict = {"trust_level": "NONE"}
        
        result = enforcer.render_decision_result(snapshot_dict, trust_verdict)
        
        assert "headline" in result
        assert "safety" in result["headline"].lower() and "cannot" in result["headline"].lower()
    
    def test_get_export_bundle(self, enforcer):
        """Export bundle URLs are generated."""
        bundle = enforcer.get_export_bundle("run-123")
        
        assert "proof_bundle" in bundle
        assert "formal_claims" in bundle
        assert "audit_trail" in bundle
        assert "run-123" in bundle["proof_bundle"]
