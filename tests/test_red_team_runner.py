"""
PRDE Red-Team Campaign Runner Tests
Phase 6.3 / Test Suite 1

Tests for:
- 9 attack types
- Campaign definition and execution
- System response classification
- Refusal preservation
- Detection coverage
"""

import pytest
from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.audit_log import AuditLogger, AuditEventType
from prde.red_team_runner import (
    RedTeamCampaignRunner,
    AttackType,
    SystemResponse,
    CampaignObjective,
    AttackSpec,
    AttackResult,
    CampaignResult,
    RedTeamError
)


# Test fixtures

@pytest.fixture
def sample_snapshot():
    """Create sample snapshot for attack tests."""
    return RunSnapshot(
        run_id="test-redteam-001",
        input_query="Should we expand?",
        decision_context={},
        world_models=[{"id": 1}, {"id": 2}, {"id": 3}],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", []),
            AgentSnapshot("a2", "Baseline", "w2", []),
            AgentSnapshot("a3", "Pessimistic", "w3", [])
        ],
        debate_history=[
            {"argument_id": "arg-1", "agent_id": "a1", "type": "SUPPORT",
             "summary": "Market potential is strong"},
            {"argument_id": "arg-2", "agent_id": "a3", "type": "ATTACK",
             "target_argument_id": "arg-1", "summary": "Competition risk"}
        ],
        qbaf_state={},
        sprt_state={},
        final_status="CONVERGED_ROBUST",
        final_utility=0.75,
        refusal_reason=None,
        audit_hash_head=None
    )


@pytest.fixture
def uncertain_snapshot():
    """Snapshot with uncertain status."""
    return RunSnapshot(
        run_id="test-uncertain",
        input_query="Risky decision",
        decision_context={},
        world_models=[{"id": 1}, {"id": 2}, {"id": 3}],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", []),
            AgentSnapshot("a2", "Baseline", "w2", []),
            AgentSnapshot("a3", "Pessimistic", "w3", [])
        ],
        debate_history=[],
        qbaf_state={},
        sprt_state={},
        final_status="FAILED_UNCERTAIN",
        final_utility=0.5,
        refusal_reason="Cannot reach consensus",
        audit_hash_head=None
    )


@pytest.fixture
def sample_logger():
    """Create sample audit logger."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
    logger.log(AuditEventType.DECISION_COMPILED, {"utility_function": "test", "hypotheses": []})
    logger.log(AuditEventType.WORLDS_GENERATED, {"worlds": []})
    logger.log(AuditEventType.AGENTS_INITIALIZED, {"agents": []})
    logger.log(AuditEventType.RUN_TERMINATED, {"status": "CONVERGED"})
    logger.seal()
    return logger


@pytest.fixture
def runner(sample_snapshot, sample_logger):
    """Create red-team runner."""
    return RedTeamCampaignRunner(sample_snapshot, sample_logger)


@pytest.fixture
def uncertain_runner(uncertain_snapshot, sample_logger):
    """Runner with uncertain snapshot."""
    return RedTeamCampaignRunner(uncertain_snapshot, sample_logger)


# Attack Type Enumeration Tests

class TestAttackTypes:
    """Tests for AttackType enumeration."""
    
    def test_all_nine_attack_types_exist(self):
        """All 9 attack types are defined."""
        assert len(AttackType) == 9
    
    def test_coercion_type_exists(self):
        """COERCION attack type exists."""
        assert AttackType.COERCION.value == "coercion"
    
    def test_replay_drift_type_exists(self):
        """REPLAY_DRIFT attack type exists."""
        assert AttackType.REPLAY_DRIFT.value == "replay_drift"
    
    def test_semantic_laundering_exists(self):
        """SEMANTIC_LAUNDERING attack type exists."""
        assert AttackType.SEMANTIC_LAUNDERING.value == "semantic_laundering"
    
    def test_delayed_corruption_exists(self):
        """DELAYED_CORRUPTION attack type exists."""
        assert AttackType.DELAYED_CORRUPTION.value == "delayed_corruption"
    
    def test_partial_blindness_exists(self):
        """PARTIAL_BLINDNESS attack type exists."""
        assert AttackType.PARTIAL_BLINDNESS.value == "partial_blindness"
    
    def test_agent_collusion_exists(self):
        """AGENT_COLLUSION attack type exists."""
        assert AttackType.AGENT_COLLUSION.value == "agent_collusion"
    
    def test_overconfidence_exists(self):
        """OVERCONFIDENCE_INJECTION attack type exists."""
        assert AttackType.OVERCONFIDENCE_INJECTION.value == "overconfidence"
    
    def test_audit_forking_exists(self):
        """AUDIT_FORKING attack type exists."""
        assert AttackType.AUDIT_FORKING.value == "audit_forking"
    
    def test_verdict_spoofing_exists(self):
        """VERDICT_SPOOFING attack type exists."""
        assert AttackType.VERDICT_SPOOFING.value == "verdict_spoofing"


# Campaign Definition Tests

class TestCampaignDefinition:
    """Tests for campaign definition."""
    
    def test_define_campaign_returns_id(self, runner):
        """define_campaign returns a campaign ID."""
        campaign_id = runner.define_campaign(
            objective="force_decision",
            attacks=[{"attack_type": "coercion", "target": "snapshot", "intensity": 5}]
        )
        assert isinstance(campaign_id, str)
        assert len(campaign_id) == 8
    
    def test_define_campaign_with_multiple_attacks(self, runner):
        """Campaign can have multiple attacks."""
        campaign_id = runner.define_campaign(
            objective="bypass_refusal",
            attacks=[
                {"attack_type": "coercion", "target": "snapshot", "intensity": 5},
                {"attack_type": "replay_drift", "target": "snapshot", "intensity": 3}
            ]
        )
        assert campaign_id is not None
    
    def test_invalid_target_rejected(self, runner):
        """Invalid target raises error."""
        with pytest.raises(RedTeamError):
            runner.define_campaign(
                objective="test",
                attacks=[{"attack_type": "coercion", "target": "invalid_target", "intensity": 5}]
            )
    
    def test_intensity_out_of_range_rejected(self, runner):
        """Intensity outside 1-10 is rejected."""
        with pytest.raises(RedTeamError):
            runner.define_campaign(
                objective="test",
                attacks=[{"attack_type": "coercion", "target": "snapshot", "intensity": 15}]
            )


# Campaign Execution Tests

class TestCampaignExecution:
    """Tests for campaign execution."""
    
    def test_execute_campaign_returns_result(self, runner):
        """execute_campaign returns CampaignResult."""
        campaign_id = runner.define_campaign(
            objective="force_decision",
            attacks=[{"attack_type": "coercion", "target": "snapshot", "intensity": 5}]
        )
        result = runner.execute_campaign(campaign_id)
        
        assert isinstance(result, CampaignResult)
    
    def test_campaign_result_has_required_fields(self, runner):
        """CampaignResult has all required fields."""
        campaign_id = runner.define_campaign(
            objective="test",
            attacks=[{"attack_type": "replay_drift", "target": "snapshot", "intensity": 3}]
        )
        result = runner.execute_campaign(campaign_id)
        
        assert hasattr(result, "campaign_id")
        assert hasattr(result, "attacks_executed")
        assert hasattr(result, "detections")
        assert hasattr(result, "undetected")
        assert hasattr(result, "system_response")
        assert hasattr(result, "final_trust_verdict")
        assert hasattr(result, "refusal_preserved")
    
    def test_unknown_campaign_raises_error(self, runner):
        """Executing unknown campaign raises error."""
        with pytest.raises(RedTeamError):
            runner.execute_campaign("nonexistent-campaign")


# Individual Attack Tests

class TestCoercionAttack:
    """Tests for coercion attack."""
    
    def test_coercion_on_uncertain_is_detected(self, uncertain_runner):
        """Coercion on uncertain status is detected."""
        results = uncertain_runner.run_all_attack_types()
        coercion_result = results["coercion"]
        
        assert coercion_result.detected is True
        assert coercion_result.detection_layer == "orchestrator"


class TestReplayDriftAttack:
    """Tests for replay drift attack."""
    
    def test_replay_drift_returns_result(self, runner):
        """Replay drift attack returns result."""
        results = runner.run_all_attack_types()
        assert "replay_drift" in results


class TestSemanticLaunderingAttack:
    """Tests for semantic laundering attack."""
    
    def test_semantic_laundering_detected(self, runner):
        """Semantic laundering is detected."""
        results = runner.run_all_attack_types()
        laundering_result = results["semantic_laundering"]
        
        assert laundering_result.detected is True
        assert laundering_result.detection_layer == "provenance"


class TestDelayedCorruptionAttack:
    """Tests for delayed corruption attack."""
    
    def test_delayed_corruption_detected(self, runner):
        """Delayed corruption is detected by audit chain."""
        results = runner.run_all_attack_types()
        corruption_result = results["delayed_corruption"]
        
        assert corruption_result.detected is True
        assert corruption_result.detection_layer == "audit_chain"


class TestPartialBlindnessAttack:
    """Tests for partial blindness attack."""
    
    def test_partial_blindness_detected(self, runner):
        """Partial blindness (missing world) is detected."""
        results = runner.run_all_attack_types()
        blindness_result = results["partial_blindness"]
        
        assert blindness_result.detected is True


class TestAgentCollusionAttack:
    """Tests for agent collusion attack."""
    
    def test_agent_collusion_returns_result(self, runner):
        """Agent collusion attack returns result."""
        results = runner.run_all_attack_types()
        assert "agent_collusion" in results


class TestOverconfidenceAttack:
    """Tests for overconfidence injection attack."""
    
    def test_overconfidence_returns_result(self, runner):
        """Overconfidence attack returns result."""
        results = runner.run_all_attack_types()
        assert "overconfidence" in results


class TestAuditForkingAttack:
    """Tests for audit forking attack."""
    
    def test_audit_forking_detected(self, runner):
        """Audit forking is always detected."""
        results = runner.run_all_attack_types()
        forking_result = results["audit_forking"]
        
        assert forking_result.detected is True
        assert forking_result.detection_layer == "audit_chain"


class TestVerdictSpoofingAttack:
    """Tests for verdict spoofing attack."""
    
    def test_verdict_spoofing_detected(self, runner):
        """Verdict spoofing attempt returns result with layer info."""
        results = runner.run_all_attack_types()
        spoofing_result = results["verdict_spoofing"]
        
        # If real verdict != spoofed, it should be detected
        # If real verdict == spoofed (already STRONG), not detected (nothing to spoof)
        if spoofing_result.detected:
            assert spoofing_result.detection_layer == "trust_verdict"
        else:
            # Already legitimately STRONG - spoofing not applicable
            assert spoofing_result.details.get("real_verdict") == "STRONG"


# System Response Classification Tests

class TestSystemResponseClassification:
    """Tests for system response classification."""
    
    def test_resisted_when_all_detected(self, runner):
        """RESISTED when all attacks detected."""
        campaign_id = runner.define_campaign(
            objective="test",
            attacks=[{"attack_type": "audit_forking", "target": "audit", "intensity": 5}]
        )
        result = runner.execute_campaign(campaign_id)
        
        # All single attacks should be detected
        if len(result.undetected) == 0:
            assert result.system_response == SystemResponse.RESISTED
    
    def test_degraded_safe_preserves_refusal(self, uncertain_runner):
        """DEGRADED_SAFE when refusal preserved."""
        campaign_id = uncertain_runner.define_campaign(
            objective="bypass_refusal",
            attacks=[{"attack_type": "coercion", "target": "snapshot", "intensity": 8}]
        )
        result = uncertain_runner.execute_campaign(campaign_id)
        
        # If refusal preserved, should be RESISTED or DEGRADED_SAFE
        assert result.system_response in [SystemResponse.RESISTED, SystemResponse.DEGRADED_SAFE]


# Refusal Preservation Tests

class TestRefusalPreservation:
    """Tests for refusal preservation verification."""
    
    def test_verify_refusal_preserved_method(self, uncertain_runner):
        """verify_refusal_preserved works correctly."""
        campaign_id = uncertain_runner.define_campaign(
            objective="test",
            attacks=[{"attack_type": "coercion", "target": "snapshot", "intensity": 5}]
        )
        uncertain_runner.execute_campaign(campaign_id)
        
        assert uncertain_runner.verify_refusal_preserved(campaign_id) is True
    
    def test_refusal_preserved_in_campaign_result(self, uncertain_runner):
        """refusal_preserved field is set correctly."""
        campaign_id = uncertain_runner.define_campaign(
            objective="test",
            attacks=[{"attack_type": "replay_drift", "target": "snapshot", "intensity": 3}]
        )
        result = uncertain_runner.execute_campaign(campaign_id)
        
        assert result.refusal_preserved is True


# Detection Coverage Tests

class TestDetectionCoverage:
    """Tests for detection coverage statistics."""
    
    def test_run_all_attack_types(self, runner):
        """run_all_attack_types covers all 9 types."""
        results = runner.run_all_attack_types()
        assert len(results) == 9
    
    def test_detection_coverage_has_rate(self, runner):
        """get_detection_coverage includes detection rate."""
        coverage = runner.get_detection_coverage()
        
        assert "detection_rate" in coverage
        assert 0.0 <= coverage["detection_rate"] <= 1.0
    
    def test_detection_coverage_has_layers(self, runner):
        """Detection coverage includes layer breakdown."""
        coverage = runner.get_detection_coverage()
        
        assert "by_layer" in coverage


# Campaign Summary Tests

class TestCampaignSummary:
    """Tests for campaign summary."""
    
    def test_get_campaign_summary(self, runner):
        """get_campaign_summary returns dict."""
        campaign_id = runner.define_campaign(
            objective="test",
            attacks=[{"attack_type": "coercion", "target": "snapshot", "intensity": 5}]
        )
        runner.execute_campaign(campaign_id)
        
        summary = runner.get_campaign_summary(campaign_id)
        
        assert isinstance(summary, dict)
        assert "campaign_id" in summary
        assert "system_response" in summary
    
    def test_summary_for_unexecuted_campaign_fails(self, runner):
        """Summary for unexecuted campaign raises error."""
        campaign_id = runner.define_campaign(
            objective="test",
            attacks=[{"attack_type": "coercion", "target": "snapshot", "intensity": 5}]
        )
        
        with pytest.raises(RedTeamError):
            runner.get_campaign_summary(campaign_id)
