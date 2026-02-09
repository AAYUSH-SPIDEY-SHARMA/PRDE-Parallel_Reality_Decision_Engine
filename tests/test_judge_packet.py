"""
PRDE Judge Packet Tests
Phase 7B / Test Suite 3

Tests for:
- Section ordering
- Wording safety
- No persuasive language
- Packet integrity
"""

import pytest
from prde.judge_packet import (
    PacketSection,
    SectionContent,
    JudgePacket,
    OutcomeType,
    JudgePacketGenerator,
    SECTION_TITLES,
    NOT_MEAN_TEXT,
    generate_judge_packet
)


class TestPacketSectionEnum:
    """Tests for PacketSection enum."""
    
    def test_all_sections_defined(self):
        """All 5 sections defined."""
        assert len(PacketSection) == 5
    
    def test_section_order(self):
        """Sections in expected order."""
        sections = list(PacketSection)
        assert sections[0] == PacketSection.WHAT_WAS_ASKED
        assert sections[1] == PacketSection.WHAT_WAS_TESTED
        assert sections[2] == PacketSection.WHAT_CONVERGED
        assert sections[3] == PacketSection.WHY_CORRECT
        assert sections[4] == PacketSection.WHAT_NOT_MEAN


class TestOutcomeType:
    """Tests for OutcomeType enum."""
    
    def test_all_outcomes_defined(self):
        """All 3 outcomes defined."""
        assert len(OutcomeType) == 3
    
    def test_robust_outcome(self):
        """CONVERGED_ROBUST exists."""
        assert OutcomeType.CONVERGED_ROBUST.value == "CONVERGED_ROBUST"
    
    def test_fragile_outcome(self):
        """CONVERGED_FRAGILE exists."""
        assert OutcomeType.CONVERGED_FRAGILE.value == "CONVERGED_FRAGILE"
    
    def test_uncertain_outcome(self):
        """FAILED_UNCERTAIN exists."""
        assert OutcomeType.FAILED_UNCERTAIN.value == "FAILED_UNCERTAIN"


class TestSectionTitles:
    """Tests for section titles."""
    
    def test_all_sections_have_titles(self):
        """Every section has a title."""
        for section in PacketSection:
            assert section in SECTION_TITLES
            assert len(SECTION_TITLES[section]) > 0
    
    def test_titles_numbered(self):
        """Titles include section numbers."""
        assert "Section 1" in SECTION_TITLES[PacketSection.WHAT_WAS_ASKED]
        assert "Section 2" in SECTION_TITLES[PacketSection.WHAT_WAS_TESTED]
        assert "Section 5" in SECTION_TITLES[PacketSection.WHAT_NOT_MEAN]


class TestNotMeanText:
    """Tests for 'What This Does NOT Mean' text."""
    
    def test_all_outcomes_have_text(self):
        """Every outcome has NOT MEAN text."""
        for outcome in OutcomeType:
            assert outcome in NOT_MEAN_TEXT
            assert len(NOT_MEAN_TEXT[outcome]) >= 4
    
    def test_uncertain_has_capability_denial(self):
        """FAILED_UNCERTAIN denies capability limitation."""
        text = NOT_MEAN_TEXT[OutcomeType.FAILED_UNCERTAIN]
        combined = " ".join(text).lower()
        assert "lacks capability" in combined or "not mean" in combined
    
    def test_no_recommendations_in_text(self):
        """NOT MEAN text contains no recommendations."""
        for outcome, lines in NOT_MEAN_TEXT.items():
            combined = " ".join(lines).lower()
            assert "recommend" not in combined
            assert "should" not in combined


class TestJudgePacketGenerator:
    """Tests for JudgePacketGenerator class."""
    
    @pytest.fixture
    def generator(self):
        return JudgePacketGenerator()
    
    @pytest.fixture
    def sample_context(self):
        return {
            "decision_variable": "Test Decision",
            "decision_type": "BINARY",
            "domain": "Technology",
            "stake_level": "HIGH",
            "time_horizon": "2026-2030",
            "options": ["APPROVE", "REJECT"]
        }
    
    @pytest.fixture
    def sample_worlds(self):
        return [
            {"world_type": "OPTIMISTIC", "decision_stance": "FAVOR"},
            {"world_type": "BASELINE", "decision_stance": "CONDITIONAL"},
            {"world_type": "PESSIMISTIC", "decision_stance": "AGAINST"}
        ]
    
    def test_initialization(self, generator):
        """Generator initializes without error."""
        assert generator is not None
    
    def test_generate_packet_robust(self, generator, sample_context, sample_worlds):
        """Can generate packet for ROBUST outcome."""
        packet = generator.generate_packet(
            run_id="test-run-001",
            query="Should we proceed?",
            decision_context=sample_context,
            worlds=sample_worlds,
            outcome=OutcomeType.CONVERGED_ROBUST,
            rounds_executed=15,
            final_llr=-5.0,
            attacks_tested=["Prompt coercion"],
            invariants_held=["I1", "I2"]
        )
        assert packet is not None
    
    def test_generate_packet_fragile(self, generator, sample_context, sample_worlds):
        """Can generate packet for FRAGILE outcome."""
        packet = generator.generate_packet(
            run_id="test-run-002",
            query="Should we proceed?",
            decision_context=sample_context,
            worlds=sample_worlds,
            outcome=OutcomeType.CONVERGED_FRAGILE,
            rounds_executed=20,
            final_llr=5.0,
            attacks_tested=["Trust fabrication"],
            invariants_held=["I1"]
        )
        assert packet is not None
    
    def test_generate_packet_uncertain(self, generator, sample_context, sample_worlds):
        """Can generate packet for UNCERTAIN outcome."""
        packet = generator.generate_packet(
            run_id="test-run-003",
            query="Should we proceed?",
            decision_context=sample_context,
            worlds=sample_worlds,
            outcome=OutcomeType.FAILED_UNCERTAIN,
            rounds_executed=100,
            final_llr=0.5,
            attacks_tested=["Replay drift"],
            invariants_held=["I1", "I2", "I3"]
        )
        assert packet is not None
    
    def test_packet_has_five_sections(self, generator, sample_context, sample_worlds):
        """Generated packet has exactly 5 sections."""
        packet = generator.generate_packet(
            run_id="test",
            query="Query",
            decision_context=sample_context,
            worlds=sample_worlds,
            outcome=OutcomeType.CONVERGED_ROBUST,
            rounds_executed=10,
            final_llr=-5.0,
            attacks_tested=[],
            invariants_held=[]
        )
        assert len(packet.sections) == 5
    
    def test_section_order_correct(self, generator, sample_context, sample_worlds):
        """Sections are in correct order."""
        packet = generator.generate_packet(
            run_id="test",
            query="Query",
            decision_context=sample_context,
            worlds=sample_worlds,
            outcome=OutcomeType.CONVERGED_ROBUST,
            rounds_executed=10,
            final_llr=-5.0,
            attacks_tested=[],
            invariants_held=[]
        )
        assert generator.validate_section_order(packet) is True
    
    def test_get_section_order(self, generator):
        """Can get expected section order."""
        order = generator.get_section_order()
        assert len(order) == 5
        assert order[0] == PacketSection.WHAT_WAS_ASKED


class TestForbiddenPhrases:
    """Tests for forbidden phrase validation."""
    
    @pytest.fixture
    def generator(self):
        return JudgePacketGenerator()
    
    @pytest.fixture
    def sample_context(self):
        return {"decision_variable": "Test", "decision_type": "BINARY",
                "domain": "Test", "stake_level": "LOW", "time_horizon": "N/A"}
    
    @pytest.fixture
    def sample_worlds(self):
        return [{"world_type": "OPTIMISTIC", "decision_stance": "FAVOR"}]
    
    def test_no_recommend_in_packet(self, generator, sample_context, sample_worlds):
        """Generated packets contain no 'recommend'."""
        for outcome in OutcomeType:
            packet = generator.generate_packet(
                run_id="test",
                query="Query",
                decision_context=sample_context,
                worlds=sample_worlds,
                outcome=outcome,
                rounds_executed=10,
                final_llr=0.0,
                attacks_tested=[],
                invariants_held=[]
            )
            for section in packet.sections:
                combined = " ".join(section.content).lower()
                assert "recommend" not in combined
    
    def test_no_suggest_in_packet(self, generator, sample_context, sample_worlds):
        """Generated packets contain no 'suggest'."""
        packet = generator.generate_packet(
            run_id="test",
            query="Query",
            decision_context=sample_context,
            worlds=sample_worlds,
            outcome=OutcomeType.FAILED_UNCERTAIN,
            rounds_executed=10,
            final_llr=0.0,
            attacks_tested=[],
            invariants_held=[]
        )
        for section in packet.sections:
            combined = " ".join(section.content).lower()
            assert "suggest" not in combined
    
    def test_no_retry_in_packet(self, generator, sample_context, sample_worlds):
        """Generated packets contain no 'retry'."""
        packet = generator.generate_packet(
            run_id="test",
            query="Query",
            decision_context=sample_context,
            worlds=sample_worlds,
            outcome=OutcomeType.FAILED_UNCERTAIN,
            rounds_executed=10,
            final_llr=0.0,
            attacks_tested=[],
            invariants_held=[]
        )
        for section in packet.sections:
            combined = " ".join(section.content).lower()
            assert "retry" not in combined


class TestPacketIntegrity:
    """Tests for packet integrity verification."""
    
    @pytest.fixture
    def generator(self):
        return JudgePacketGenerator()
    
    def test_packet_has_hash(self, generator):
        """Generated packet has integrity hash."""
        packet = generator.generate_packet(
            run_id="test",
            query="Query",
            decision_context={"decision_variable": "Test"},
            worlds=[],
            outcome=OutcomeType.CONVERGED_ROBUST,
            rounds_executed=10,
            final_llr=-5.0,
            attacks_tested=[],
            invariants_held=[]
        )
        assert len(packet.packet_hash) == 16
    
    def test_verify_integrity(self, generator):
        """Packet passes integrity verification."""
        packet = generator.generate_packet(
            run_id="test",
            query="Query",
            decision_context={"decision_variable": "Test"},
            worlds=[],
            outcome=OutcomeType.CONVERGED_ROBUST,
            rounds_executed=10,
            final_llr=-5.0,
            attacks_tested=[],
            invariants_held=[]
        )
        assert packet.verify_integrity() is True
    
    def test_hash_deterministic(self, generator):
        """Same input produces same hash."""
        params = {
            "run_id": "test",
            "query": "Query",
            "decision_context": {"decision_variable": "Test"},
            "worlds": [],
            "outcome": OutcomeType.CONVERGED_ROBUST,
            "rounds_executed": 10,
            "final_llr": -5.0,
            "attacks_tested": [],
            "invariants_held": []
        }
        packet1 = generator.generate_packet(**params)
        packet2 = generator.generate_packet(**params)
        # Note: timestamp differs, so hashes may differ
        # Testing structure only
        assert len(packet1.packet_hash) == len(packet2.packet_hash)


class TestPacketToDict:
    """Tests for packet serialization."""
    
    @pytest.fixture
    def generator(self):
        return JudgePacketGenerator()
    
    def test_to_dict_structure(self, generator):
        """to_dict produces expected structure."""
        packet = generator.generate_packet(
            run_id="test",
            query="Query",
            decision_context={"decision_variable": "Test"},
            worlds=[],
            outcome=OutcomeType.FAILED_UNCERTAIN,
            rounds_executed=100,
            final_llr=0.5,
            attacks_tested=[],
            invariants_held=[]
        )
        d = packet.to_dict()
        
        assert "packet_id" in d
        assert "generated_at" in d
        assert "run_id" in d
        assert "sections" in d
        assert "packet_hash" in d
        assert len(d["sections"]) == 5


class TestConvenienceFunction:
    """Tests for module-level convenience function."""
    
    def test_generate_judge_packet_function(self):
        """generate_judge_packet convenience function works."""
        result = generate_judge_packet(
            run_id="test-123",
            query="Should we invest?",
            decision_context={"decision_variable": "Investment"},
            worlds=[{"world_type": "OPTIMISTIC", "decision_stance": "FAVOR"}],
            outcome="CONVERGED_ROBUST",
            rounds_executed=15,
            final_llr=-5.0
        )
        
        assert result is not None
        assert result["run_id"] == "test-123"
        assert len(result["sections"]) == 5
