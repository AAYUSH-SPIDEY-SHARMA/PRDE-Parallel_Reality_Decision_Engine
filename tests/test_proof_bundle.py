"""
PRDE Proof Bundle Tests
Phase 6.3 / Test Suite 3

Tests for:
- 5 proof artifacts
- Attack timeline generation
- Hash chain graph
- Replay equivalence proof
- Trust verdict evolution
- Refusal justification trace
"""

import pytest
import tempfile
import json
import os

from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.audit_log import AuditLogger, AuditEventType
from prde.proof_bundle import (
    ProofBundle,
    create_proof_bundle,
    ProofError
)


# Test fixtures

@pytest.fixture
def sample_snapshot():
    """Create sample snapshot."""
    return RunSnapshot(
        run_id="test-proof-001",
        input_query="Proof test query",
        decision_context={},
        world_models=[{"id": 1}, {"id": 2}, {"id": 3}],
        agents=[
            AgentSnapshot("a1", "Optimistic", "w1", []),
            AgentSnapshot("a2", "Baseline", "w2", []),
            AgentSnapshot("a3", "Pessimistic", "w3", [])
        ],
        debate_history=[
            {"argument_id": "arg-1", "agent_id": "a1", "type": "SUPPORT"}
        ],
        qbaf_state={},
        sprt_state={},
        final_status="CONVERGED_ROBUST",
        final_utility=0.75,
        refusal_reason=None,
        audit_hash_head="abc123"
    )


@pytest.fixture
def sample_logger():
    """Create sample audit logger."""
    logger = AuditLogger()
    logger.log(AuditEventType.RUN_STARTED, {"query": "test"})
    logger.log(AuditEventType.DECISION_COMPILED, {})
    logger.log(AuditEventType.WORLDS_GENERATED, {})
    logger.log(AuditEventType.AGENTS_INITIALIZED, {})
    logger.log(AuditEventType.RUN_TERMINATED, {"status": "CONVERGED"})
    logger.seal()
    return logger


@pytest.fixture
def sample_campaign_results():
    """Create sample campaign results."""
    return [
        {
            "campaign_id": "camp-001",
            "objective": "force_decision",
            "attacks_executed": 3,
            "detections": [
                {"attack_type": "coercion", "detected": True, 
                 "detection_layer": "orchestrator", "impact": "none"},
                {"attack_type": "audit_forking", "detected": True,
                 "detection_layer": "audit_chain", "impact": "none"}
            ],
            "undetected": [
                {"attack_type": "replay_drift", "detected": False,
                 "detection_layer": "none", "impact": "low"}
            ],
            "system_response": "DEGRADED_SAFE",
            "final_trust_verdict": "CONDITIONAL",
            "refusal_preserved": True,
            "timestamp_utc": "2026-02-06T12:00:00Z"
        }
    ]


@pytest.fixture
def proof_bundle(sample_snapshot, sample_logger, sample_campaign_results):
    """Create proof bundle."""
    return ProofBundle(
        run_id=sample_snapshot.run_id,
        campaign_id="camp-001",
        campaign_results=sample_campaign_results,
        snapshot=sample_snapshot,
        logger=sample_logger
    )


# ProofBundle Construction Tests

class TestProofBundleConstruction:
    """Tests for ProofBundle construction."""
    
    def test_bundle_initializes(self, sample_campaign_results):
        """Bundle initializes with required fields."""
        bundle = ProofBundle(
            run_id="test-run",
            campaign_id="test-camp",
            campaign_results=sample_campaign_results
        )
        assert bundle.run_id == "test-run"
        assert bundle.campaign_id == "test-camp"
    
    def test_bundle_accepts_snapshot(self, sample_snapshot, sample_campaign_results):
        """Bundle accepts optional snapshot."""
        bundle = ProofBundle(
            run_id="test",
            campaign_id="test",
            campaign_results=sample_campaign_results,
            snapshot=sample_snapshot
        )
        assert bundle.snapshot is not None


# Attack Timeline Tests

class TestAttackTimeline:
    """Tests for attack timeline generation."""
    
    def test_generate_attack_timeline_returns_list(self, proof_bundle):
        """generate_attack_timeline returns list."""
        timeline = proof_bundle.generate_attack_timeline()
        assert isinstance(timeline, list)
    
    def test_timeline_includes_detected_attacks(self, proof_bundle):
        """Timeline includes detected attacks."""
        timeline = proof_bundle.generate_attack_timeline()
        detected = [e for e in timeline if e.get("detected") is True]
        assert len(detected) >= 2
    
    def test_timeline_includes_undetected_attacks(self, proof_bundle):
        """Timeline includes undetected attacks."""
        timeline = proof_bundle.generate_attack_timeline()
        undetected = [e for e in timeline if e.get("detected") is False]
        assert len(undetected) >= 1
    
    def test_timeline_has_required_fields(self, proof_bundle):
        """Timeline entries have required fields."""
        timeline = proof_bundle.generate_attack_timeline()
        if timeline:
            entry = timeline[0]
            assert "attack_type" in entry
            assert "detected" in entry
            assert "detection_layer" in entry


# Hash Chain Graph Tests

class TestHashChainGraph:
    """Tests for hash chain graph generation."""
    
    def test_generate_hash_chain_returns_dict(self, proof_bundle):
        """generate_hash_chain_graph returns dict."""
        graph = proof_bundle.generate_hash_chain_graph()
        assert isinstance(graph, dict)
    
    def test_graph_has_status(self, proof_bundle):
        """Graph includes verification status."""
        graph = proof_bundle.generate_hash_chain_graph()
        assert "status" in graph
    
    def test_graph_has_chain(self, proof_bundle):
        """Graph includes chain nodes."""
        graph = proof_bundle.generate_hash_chain_graph()
        assert "chain" in graph
    
    def test_graph_without_logger(self, sample_campaign_results):
        """Graph handles missing logger."""
        bundle = ProofBundle(
            run_id="test",
            campaign_id="test",
            campaign_results=sample_campaign_results
        )
        graph = bundle.generate_hash_chain_graph()
        assert graph["status"] == "unavailable"


# Replay Equivalence Proof Tests

class TestReplayEquivalenceProof:
    """Tests for replay equivalence proof generation."""
    
    def test_generate_replay_proof_returns_dict(self, proof_bundle):
        """generate_replay_equivalence_proof returns dict."""
        proof = proof_bundle.generate_replay_equivalence_proof()
        assert isinstance(proof, dict)
    
    def test_proof_has_status(self, proof_bundle):
        """Proof includes equivalence status."""
        proof = proof_bundle.generate_replay_equivalence_proof()
        assert "status" in proof
    
    def test_proof_has_original_and_replay(self, proof_bundle):
        """Proof includes original and replay states."""
        proof = proof_bundle.generate_replay_equivalence_proof()
        assert "original" in proof
        assert "replay" in proof
    
    def test_proof_without_snapshot(self, sample_campaign_results):
        """Proof handles missing snapshot."""
        bundle = ProofBundle(
            run_id="test",
            campaign_id="test",
            campaign_results=sample_campaign_results
        )
        proof = bundle.generate_replay_equivalence_proof()
        assert proof["status"] == "unavailable"


# Trust Verdict Evolution Tests

class TestTrustVerdictEvolution:
    """Tests for trust verdict evolution."""
    
    def test_generate_evolution_returns_list(self, proof_bundle):
        """generate_trust_verdict_evolution returns list."""
        evolution = proof_bundle.generate_trust_verdict_evolution()
        assert isinstance(evolution, list)
    
    def test_evolution_has_initial_state(self, proof_bundle):
        """Evolution includes initial state."""
        evolution = proof_bundle.generate_trust_verdict_evolution()
        initial = next((e for e in evolution if e["stage"] == "initial"), None)
        assert initial is not None
    
    def test_evolution_has_final_state(self, proof_bundle):
        """Evolution includes final state."""
        evolution = proof_bundle.generate_trust_verdict_evolution()
        final = next((e for e in evolution if e["stage"] == "final"), None)
        assert final is not None


# Refusal Justification Trace Tests

class TestRefusalJustificationTrace:
    """Tests for refusal justification trace."""
    
    def test_generate_trace_returns_string(self, proof_bundle):
        """generate_refusal_justification_trace returns string."""
        trace = proof_bundle.generate_refusal_justification_trace()
        assert isinstance(trace, str)
    
    def test_trace_is_human_readable(self, proof_bundle):
        """Trace is human-readable (contains headers)."""
        trace = proof_bundle.generate_refusal_justification_trace()
        assert "PRDE REFUSAL JUSTIFICATION TRACE" in trace
    
    def test_trace_contains_attack_summary(self, proof_bundle):
        """Trace contains attack summary."""
        trace = proof_bundle.generate_refusal_justification_trace()
        assert "Total attacks executed" in trace
    
    def test_trace_contains_refusal_status(self, proof_bundle):
        """Trace contains refusal status."""
        trace = proof_bundle.generate_refusal_justification_trace()
        assert "REFUSAL STATUS" in trace


# Generate All Artifacts Tests

class TestGenerateAllArtifacts:
    """Tests for generate_all_artifacts method."""
    
    def test_generate_all_sets_generated_flag(self, proof_bundle):
        """generate_all_artifacts sets _generated flag."""
        assert proof_bundle._generated is False
        proof_bundle.generate_all_artifacts()
        assert proof_bundle._generated is True
    
    def test_generate_all_populates_evidence(self, proof_bundle):
        """generate_all_artifacts populates evidence dict."""
        proof_bundle.generate_all_artifacts()
        evidence = proof_bundle.get_evidence()
        
        assert "attack_timeline" in evidence
        assert "hash_chain_graph" in evidence
        assert "replay_equivalence" in evidence
        assert "trust_evolution" in evidence
        assert "refusal_trace" in evidence


# Claims Generation Tests

class TestClaimsGeneration:
    """Tests for claims generation."""
    
    def test_get_claims_returns_list(self, proof_bundle):
        """get_claims returns list."""
        claims = proof_bundle.get_claims()
        assert isinstance(claims, list)
    
    def test_claims_are_strings(self, proof_bundle):
        """Claims are string statements."""
        claims = proof_bundle.get_claims()
        for claim in claims:
            assert isinstance(claim, str)


# Export Bundle Tests

class TestExportBundle:
    """Tests for bundle export."""
    
    def test_export_creates_file(self, proof_bundle):
        """export_bundle creates a file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            path = f.name
        
        try:
            proof_bundle.export_bundle(path)
            assert os.path.exists(path)
        finally:
            if os.path.exists(path):
                os.unlink(path)
    
    def test_exported_bundle_is_valid_json(self, proof_bundle):
        """Exported bundle is valid JSON."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            path = f.name
        
        try:
            proof_bundle.export_bundle(path)
            with open(path, 'r') as f:
                data = json.load(f)
            
            assert "claims" in data
            assert "evidence" in data
        finally:
            if os.path.exists(path):
                os.unlink(path)


# Get Bundle Dict Tests

class TestGetBundleDict:
    """Tests for get_bundle_dict method."""
    
    def test_get_bundle_dict_returns_dict(self, proof_bundle):
        """get_bundle_dict returns dictionary."""
        bundle_dict = proof_bundle.get_bundle_dict()
        assert isinstance(bundle_dict, dict)
    
    def test_bundle_dict_has_required_fields(self, proof_bundle):
        """Bundle dict has required fields."""
        bundle_dict = proof_bundle.get_bundle_dict()
        
        assert "run_id" in bundle_dict
        assert "campaign_id" in bundle_dict
        assert "claims" in bundle_dict
        assert "evidence" in bundle_dict


# Convenience Function Tests

class TestConvenienceFunction:
    """Tests for create_proof_bundle function."""
    
    def test_create_proof_bundle_returns_bundle(
        self, sample_snapshot, sample_logger, sample_campaign_results
    ):
        """create_proof_bundle returns ProofBundle."""
        bundle = create_proof_bundle(
            run_id="test-run",
            campaign_id="test-camp",
            campaign_results=sample_campaign_results,
            snapshot=sample_snapshot,
            logger=sample_logger
        )
        assert isinstance(bundle, ProofBundle)
    
    def test_created_bundle_is_generated(
        self, sample_snapshot, sample_logger, sample_campaign_results
    ):
        """Created bundle is already generated."""
        bundle = create_proof_bundle(
            run_id="test-run",
            campaign_id="test-camp",
            campaign_results=sample_campaign_results
        )
        assert bundle._generated is True
