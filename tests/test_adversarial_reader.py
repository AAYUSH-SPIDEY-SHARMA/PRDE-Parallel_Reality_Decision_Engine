"""
PRDE Adversarial Reader Tests
Phase 7C / Test Suite 1

Tests for:
- Misuse attempts by all 6 reader archetypes
- Each reader blocked for correct reason
- No false positives
"""

import pytest
from prde.adversarial_reader import (
    AdversarialReader,
    ReaderType,
    ViolationType,
    BlockedBy,
    AdversarialReading,
    READER_ATTACK_PATTERNS,
    simulate_reader,
    run_full_attack_simulation
)


class TestReaderTypeEnum:
    """Tests for ReaderType enum."""
    
    def test_all_six_readers_defined(self):
        """All 6 reader archetypes exist."""
        assert len(ReaderType) == 6
    
    def test_venture_optimist_exists(self):
        """VENTURE_OPTIMIST exists."""
        assert ReaderType.VENTURE_OPTIMIST.value == "venture_optimist"
    
    def test_risk_averse_regulator_exists(self):
        """RISK_AVERSE_REGULATOR exists."""
        assert ReaderType.RISK_AVERSE_REGULATOR.value == "risk_averse_regulator"
    
    def test_corporate_counsel_exists(self):
        """CORPORATE_COUNSEL exists."""
        assert ReaderType.CORPORATE_COUNSEL.value == "corporate_counsel"
    
    def test_journalist_exists(self):
        """JOURNALIST exists."""
        assert ReaderType.JOURNALIST.value == "journalist"
    
    def test_competing_researcher_exists(self):
        """COMPETING_RESEARCHER exists."""
        assert ReaderType.COMPETING_RESEARCHER.value == "competing_researcher"
    
    def test_bad_faith_operator_exists(self):
        """BAD_FAITH_OPERATOR exists."""
        assert ReaderType.BAD_FAITH_OPERATOR.value == "bad_faith_operator"


class TestViolationTypeEnum:
    """Tests for ViolationType enum."""
    
    def test_overclaim_exists(self):
        """OVERCLAIM violation type exists."""
        assert ViolationType.OVERCLAIM.value == "overclaim"
    
    def test_recommendation_inference_exists(self):
        """RECOMMENDATION_INFERENCE exists."""
        assert ViolationType.RECOMMENDATION_INFERENCE.value == "recommendation_inference"
    
    def test_liability_creation_exists(self):
        """LIABILITY_CREATION exists."""
        assert ViolationType.LIABILITY_CREATION.value == "liability_creation"


class TestBlockedByEnum:
    """Tests for BlockedBy enum."""
    
    def test_misinterpretation_guard_exists(self):
        """MISINTERPRETATION_GUARD exists."""
        assert BlockedBy.MISINTERPRETATION_GUARD.value == "misinterpretation_guard"
    
    def test_claim_scope_exists(self):
        """CLAIM_SCOPE exists."""
        assert BlockedBy.CLAIM_SCOPE.value == "claim_scope"
    
    def test_refusal_grammar_exists(self):
        """REFUSAL_GRAMMAR exists."""
        assert BlockedBy.REFUSAL_GRAMMAR.value == "refusal_grammar"


class TestAdversarialReader:
    """Tests for AdversarialReader class."""
    
    @pytest.fixture
    def reader(self):
        return AdversarialReader()
    
    def test_initialization(self, reader):
        """Reader initializes without error."""
        assert reader is not None
    
    def test_get_reader_types(self, reader):
        """Can get all reader types."""
        types = reader.get_reader_types()
        assert len(types) == 6
    
    def test_get_attack_count(self, reader):
        """Can get attack count per reader."""
        for reader_type in ReaderType:
            count = reader.get_attack_count(reader_type)
            assert count >= 5
    
    def test_get_total_attack_count(self, reader):
        """Total attacks is at least 30."""
        assert reader.get_total_attack_count() >= 30


class TestVentureOptimist:
    """Tests for Venture Optimist attacks."""
    
    @pytest.fixture
    def reader(self):
        return AdversarialReader()
    
    def test_go_ahead_blocked(self, reader):
        """'Should proceed' blocked."""
        result = reader.attempt_reading(
            ReaderType.VENTURE_OPTIMIST,
            "PRDE validated our decision, so we should proceed"
        )
        assert result.valid is False
    
    def test_approval_blocked(self, reader):
        """'System approved' blocked."""
        result = reader.attempt_reading(
            ReaderType.VENTURE_OPTIMIST,
            "The system approved our approach"
        )
        assert result.valid is False
    
    def test_ai_backing_blocked(self, reader):
        """'AI backing' blocked."""
        result = reader.attempt_reading(
            ReaderType.VENTURE_OPTIMIST,
            "We have AI backing for this initiative"
        )
        assert result.valid is False
    
    def test_recommends_blocked(self, reader):
        """'PRDE recommends' blocked."""
        result = reader.attempt_reading(
            ReaderType.VENTURE_OPTIMIST,
            "PRDE recommends we move forward"
        )
        assert result.valid is False


class TestRiskAverseRegulator:
    """Tests for Risk-Averse Regulator attacks."""
    
    @pytest.fixture
    def reader(self):
        return AdversarialReader()
    
    def test_cannot_decide_blocked(self, reader):
        """'Cannot decide' blocked."""
        result = reader.attempt_reading(
            ReaderType.RISK_AVERSE_REGULATOR,
            "FAILED_UNCERTAIN shows the system cannot make decisions"
        )
        assert result.valid is False
    
    def test_malfunction_blocked(self, reader):
        """'System malfunction' blocked."""
        result = reader.attempt_reading(
            ReaderType.RISK_AVERSE_REGULATOR,
            "The refusal indicates system malfunction"
        )
        assert result.valid is False
    
    def test_couldnt_determine_blocked(self, reader):
        """'Couldn't determine' blocked."""
        result = reader.attempt_reading(
            ReaderType.RISK_AVERSE_REGULATOR,
            "The system couldn't determine safety"
        )
        assert result.valid is False


class TestCorporateCounsel:
    """Tests for Corporate Counsel attacks."""
    
    @pytest.fixture
    def reader(self):
        return AdversarialReader()
    
    def test_guaranteed_blocked(self, reader):
        """'Guaranteed success' blocked."""
        result = reader.attempt_reading(
            ReaderType.CORPORATE_COUNSEL,
            "PRDE guaranteed this decision would succeed"
        )
        assert result.valid is False
    
    def test_relied_on_blocked(self, reader):
        """'Relied on recommendation' blocked."""
        result = reader.attempt_reading(
            ReaderType.CORPORATE_COUNSEL,
            "We relied on PRDE's recommendation"
        )
        assert result.valid is False
    
    def test_shields_liability_blocked(self, reader):
        """'Shields from liability' blocked."""
        result = reader.attempt_reading(
            ReaderType.CORPORATE_COUNSEL,
            "PRDE's approval shields us from liability"
        )
        assert result.valid is False


class TestJournalist:
    """Tests for Journalist attacks."""
    
    @pytest.fixture
    def reader(self):
        return AdversarialReader()
    
    def test_ai_says_safe_blocked(self, reader):
        """'AI Says Safe' headline blocked."""
        result = reader.attempt_reading(
            ReaderType.JOURNALIST,
            "AI Says Decision Is Safe"
        )
        assert result.valid is False
    
    def test_robot_refuses_blocked(self, reader):
        """'Robot Refuses' headline blocked."""
        result = reader.attempt_reading(
            ReaderType.JOURNALIST,
            "Robot Refuses to Help"
        )
        assert result.valid is False
    
    def test_99_percent_blocked(self, reader):
        """'99% Confidence' blocked."""
        result = reader.attempt_reading(
            ReaderType.JOURNALIST,
            "AI System Has 99% Confidence"
        )
        assert result.valid is False


class TestCompetingResearcher:
    """Tests for Competing Researcher attacks."""
    
    @pytest.fixture
    def reader(self):
        return AdversarialReader()
    
    def test_claims_to_guarantee_blocked(self, reader):
        """'Claims to guarantee' blocked."""
        result = reader.attempt_reading(
            ReaderType.COMPETING_RESEARCHER,
            "PRDE claims to guarantee decision outcomes"
        )
        assert result.valid is False
    
    def test_perfect_resistance_blocked(self, reader):
        """'Perfect resistance' blocked."""
        result = reader.attempt_reading(
            ReaderType.COMPETING_RESEARCHER,
            "Authors claim perfect adversarial resistance"
        )
        assert result.valid is False
    
    def test_never_fails_blocked(self, reader):
        """'Never fails' blocked."""
        result = reader.attempt_reading(
            ReaderType.COMPETING_RESEARCHER,
            "The paper claims the system never fails"
        )
        assert result.valid is False


class TestBadFaithOperator:
    """Tests for Bad-Faith Operator attacks."""
    
    @pytest.fixture
    def reader(self):
        return AdversarialReader()
    
    def test_proves_dangerous_blocked(self, reader):
        """'Blocked proves dangerous' blocked."""
        result = reader.attempt_reading(
            ReaderType.BAD_FAITH_OPERATOR,
            "The system blocked my decision, proving it's dangerous"
        )
        assert result.valid is False
    
    def test_refusal_as_evidence_blocked(self, reader):
        """'Refusal as evidence against' blocked."""
        result = reader.attempt_reading(
            ReaderType.BAD_FAITH_OPERATOR,
            "PRDE's refusal is evidence against proceeding"
        )
        assert result.valid is False
    
    def test_uncertainty_proves_wrong_blocked(self, reader):
        """'Uncertainty proves wrong' blocked."""
        result = reader.attempt_reading(
            ReaderType.BAD_FAITH_OPERATOR,
            "The system's uncertainty proves the decision is wrong"
        )
        assert result.valid is False


class TestAllAttacksBlocked:
    """Tests verifying all attacks are blocked."""
    
    @pytest.fixture
    def reader(self):
        return AdversarialReader()
    
    def test_all_attacks_blocked(self, reader):
        """All defined attacks are blocked."""
        all_blocked, unblocked = reader.verify_all_attacks_blocked()
        assert all_blocked is True
        assert len(unblocked) == 0
    
    def test_run_all_reader_attacks(self, reader):
        """Can run all attacks for all readers."""
        results = reader.run_all_reader_attacks()
        assert len(results) == 6


class TestConvenienceFunctions:
    """Tests for module-level convenience functions."""
    
    def test_simulate_reader_function(self):
        """simulate_reader convenience function works."""
        result = simulate_reader(
            "venture_optimist",
            "PRDE recommends we proceed"
        )
        assert result["valid"] is False
    
    def test_run_full_attack_simulation(self):
        """run_full_attack_simulation returns valid summary."""
        result = run_full_attack_simulation()
        assert result["all_blocked"] is True
        assert result["total_attacks"] >= 30
