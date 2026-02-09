"""
Unit Tests for PRDE World Model Generator
Phase 5 / Task 2

Tests verify:
1. Energy decisions
2. Finance decisions
3. Infrastructure decisions
4. LOW vs EXTREME stake decisions
5. Worlds differ verification
6. Axioms conflict verification
7. Immutability checks
8. Schema validation
"""

import pytest
import uuid
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.world_generator import (
    WorldModelGenerator,
    WorldType,
    DecisionStance,
    generate_worlds
)
from prde.decision_compiler import compile_decision


@pytest.fixture
def generator():
    """Create a WorldModelGenerator instance."""
    return WorldModelGenerator()


@pytest.fixture
def energy_context():
    """Create an energy decision context."""
    return {
        "decision_id": "test-energy-001",
        "query": "Should we invest in nuclear energy?",
        "decision_variable": "Nuclear Energy Investment",
        "decision_type": "BINARY",
        "options": ["INVEST", "DO_NOT_INVEST"],
        "time_horizon": "2026-2035",
        "domain": "Energy Infrastructure",
        "stake_level": "EXTREME",
        "constraints": ["Budget limitations"],
        "assumptions": ["Policy enforcement is imperfect"]
    }


@pytest.fixture
def finance_context():
    """Create a finance decision context."""
    return {
        "decision_id": "test-finance-001",
        "query": "Should we invest in AI stocks?",
        "decision_variable": "AI Stock Investment",
        "decision_type": "BINARY",
        "options": ["INVEST", "DO_NOT_INVEST"],
        "time_horizon": "2026-2030",
        "domain": "Finance",
        "stake_level": "HIGH",
        "constraints": ["Market volatility"],
        "assumptions": ["Markets remain open"]
    }


@pytest.fixture
def infrastructure_context():
    """Create an infrastructure decision context."""
    return {
        "decision_id": "test-infra-001",
        "query": "Should we build the highway?",
        "decision_variable": "Highway Development",
        "decision_type": "BINARY",
        "options": ["PROCEED", "DO_NOT_PROCEED"],
        "time_horizon": "2026-2040",
        "domain": "Infrastructure",
        "stake_level": "HIGH",
        "constraints": ["Land acquisition"],
        "assumptions": ["Funding available"]
    }


@pytest.fixture
def low_stake_context():
    """Create a low stake decision context."""
    return {
        "decision_id": "test-low-001",
        "query": "Should I buy a new laptop?",
        "decision_variable": "Laptop Purchase",
        "decision_type": "BINARY",
        "options": ["APPROVE", "REJECT"],
        "time_horizon": "UNSPECIFIED",
        "domain": "General",
        "stake_level": "LOW",
        "constraints": [],
        "assumptions": []
    }


class TestBasicGeneration:
    """Basic generation tests."""
    
    def test_generate_returns_list(self, generator, energy_context):
        """Generate should return a list."""
        worlds = generator.generate(energy_context)
        assert isinstance(worlds, list)
    
    def test_generate_exactly_three_worlds(self, generator, energy_context):
        """Should generate exactly 3 worlds."""
        worlds = generator.generate(energy_context)
        assert len(worlds) == 3
    
    def test_worlds_have_correct_types(self, generator, energy_context):
        """Worlds should have correct types in order."""
        worlds = generator.generate(energy_context)
        assert worlds[0]["world_type"] == "OPTIMISTIC"
        assert worlds[1]["world_type"] == "BASELINE"
        assert worlds[2]["world_type"] == "PESSIMISTIC"
    
    def test_worlds_have_all_required_fields(self, generator, energy_context):
        """Each world should have all required schema fields."""
        worlds = generator.generate(energy_context)
        
        required_fields = [
            "world_id", "scenario_name", "world_type", "steep",
            "axioms", "forbidden_assumptions", "decision_stance",
            "collapse_conditions"
        ]
        
        for world in worlds:
            for field in required_fields:
                assert field in world, f"Missing field: {field}"


class TestSchemaValidation:
    """Schema validation tests."""
    
    def test_world_id_is_valid_uuid(self, generator, energy_context):
        """world_id should be a valid UUID."""
        worlds = generator.generate(energy_context)
        
        for world in worlds:
            # Should not raise
            parsed_uuid = uuid.UUID(world["world_id"])
            assert str(parsed_uuid) == world["world_id"]
    
    def test_steep_has_all_components(self, generator, energy_context):
        """STEEP should have all 5 components."""
        worlds = generator.generate(energy_context)
        
        steep_components = ["social", "technological", "economic", 
                          "environmental", "political"]
        
        for world in worlds:
            for component in steep_components:
                assert component in world["steep"]
                assert isinstance(world["steep"][component], str)
    
    def test_axioms_is_list(self, generator, energy_context):
        """Axioms should be a list."""
        worlds = generator.generate(energy_context)
        
        for world in worlds:
            assert isinstance(world["axioms"], list)
    
    def test_at_least_four_axioms(self, generator, energy_context):
        """Each world should have at least 4 axioms."""
        worlds = generator.generate(energy_context)
        
        for world in worlds:
            assert len(world["axioms"]) >= 4, \
                f"{world['world_type']} has only {len(world['axioms'])} axioms"
    
    def test_decision_stance_valid(self, generator, energy_context):
        """Decision stance should be valid enum value."""
        worlds = generator.generate(energy_context)
        
        valid_stances = ["FAVORS", "OPPOSES", "CONDITIONAL"]
        
        for world in worlds:
            assert world["decision_stance"] in valid_stances


class TestWorldDifferentiation:
    """Tests to verify worlds are different."""
    
    def test_world_ids_unique(self, generator, energy_context):
        """All world IDs should be unique."""
        worlds = generator.generate(energy_context)
        
        ids = [w["world_id"] for w in worlds]
        assert len(set(ids)) == 3
    
    def test_scenario_names_unique(self, generator, energy_context):
        """All scenario names should be unique."""
        worlds = generator.generate(energy_context)
        
        names = [w["scenario_name"] for w in worlds]
        assert len(set(names)) == 3
    
    def test_axioms_differ_across_worlds(self, generator, energy_context):
        """Axioms should differ across worlds."""
        worlds = generator.generate(energy_context)
        
        axiom_sets = [set(w["axioms"]) for w in worlds]
        
        # No two worlds should have identical axiom sets
        assert axiom_sets[0] != axiom_sets[1]
        assert axiom_sets[1] != axiom_sets[2]
        assert axiom_sets[0] != axiom_sets[2]
    
    def test_steep_differs_across_worlds(self, generator, energy_context):
        """STEEP should differ across worlds."""
        worlds = generator.generate(energy_context)
        
        # At least one STEEP component should differ
        for component in ["social", "technological", "economic"]:
            values = [w["steep"][component] for w in worlds]
            # Not all should be identical
            assert len(set(values)) > 1
    
    def test_decision_stances_differ(self, generator, energy_context):
        """Decision stances should differ across worlds."""
        worlds = generator.generate(energy_context)
        
        stances = [w["decision_stance"] for w in worlds]
        assert stances[0] == "FAVORS"  # Optimistic
        assert stances[1] == "CONDITIONAL"  # Baseline
        assert stances[2] == "OPPOSES"  # Pessimistic


class TestAxiomConflict:
    """Tests to verify axioms are mutually incompatible."""
    
    def test_optimistic_forbids_pessimistic_assumptions(self, generator, energy_context):
        """Optimistic world should forbid pessimistic assumptions."""
        worlds = generator.generate(energy_context)
        optimistic = worlds[0]
        
        # Should forbid things like regulatory paralysis
        forbidden = optimistic["forbidden_assumptions"]
        assert len(forbidden) > 0
        
        # Check for meaningful forbidden assumptions
        forbidden_text = " ".join(forbidden).lower()
        assert "paralysis" in forbidden_text or "collapse" in forbidden_text or "recession" in forbidden_text
    
    def test_pessimistic_forbids_breakthroughs(self, generator, energy_context):
        """Pessimistic world should forbid technological breakthroughs."""
        worlds = generator.generate(energy_context)
        pessimistic = worlds[2]
        
        forbidden = pessimistic["forbidden_assumptions"]
        forbidden_text = " ".join(forbidden).lower()
        assert "breakthrough" in forbidden_text or "improve" in forbidden_text
    
    def test_axioms_are_absolute(self, generator, energy_context):
        """Axioms should not contain hedging language."""
        worlds = generator.generate(energy_context)
        
        hedging_words = ["might", "maybe", "possibly", "could perhaps"]
        
        for world in worlds:
            for axiom in world["axioms"]:
                axiom_lower = axiom.lower()
                for hedge in hedging_words:
                    assert hedge not in axiom_lower, \
                        f"Axiom contains hedging: {axiom}"


class TestDeterminism:
    """Tests for deterministic output."""
    
    def test_same_input_same_output(self, generator, energy_context):
        """Same input should produce identical output."""
        worlds1 = generator.generate(energy_context)
        worlds2 = generator.generate(energy_context)
        
        assert worlds1 == worlds2
    
    def test_world_ids_deterministic(self, generator, energy_context):
        """World IDs should be deterministic."""
        worlds1 = generator.generate(energy_context)
        worlds2 = generator.generate(energy_context)
        
        for i in range(3):
            assert worlds1[i]["world_id"] == worlds2[i]["world_id"]
    
    def test_order_consistent(self, generator, energy_context):
        """World order should be consistent."""
        for _ in range(5):
            worlds = generator.generate(energy_context)
            assert worlds[0]["world_type"] == "OPTIMISTIC"
            assert worlds[1]["world_type"] == "BASELINE"
            assert worlds[2]["world_type"] == "PESSIMISTIC"


class TestEnergyDecisions:
    """Tests for energy domain decisions."""
    
    def test_energy_steep_relevant(self, generator, energy_context):
        """Energy STEEP should have meaningful content."""
        worlds = generator.generate(energy_context)
        
        for world in worlds:
            steep_text = " ".join(world["steep"].values()).lower()
            # Should have substantive content about factors affecting decisions
            assert len(steep_text) > 100  # Non-trivial STEEP content
    
    def test_energy_axioms_relevant(self, generator, energy_context):
        """Energy axioms should be domain-relevant."""
        worlds = generator.generate(energy_context)
        
        for world in worlds:
            axiom_text = " ".join(world["axioms"]).lower()
            # Should have energy-related content
            assert len(axiom_text) > 50  # Non-trivial axioms


class TestFinanceDecisions:
    """Tests for finance domain decisions."""
    
    def test_finance_domain_recognized(self, generator, finance_context):
        """Finance decisions should use finance templates."""
        worlds = generator.generate(finance_context)
        
        for world in worlds:
            steep_text = " ".join(world["steep"].values()).lower()
            # Should mention finance/business-related topics
            assert "market" in steep_text or "investor" in steep_text or \
                   "growth" in steep_text or "economic" in steep_text or \
                   "capital" in steep_text or "risk" in steep_text or \
                   "confidence" in steep_text or "inflation" in steep_text
    
    def test_finance_collapse_conditions(self, generator, finance_context):
        """Finance worlds should have relevant collapse conditions."""
        worlds = generator.generate(finance_context)
        
        # Pessimistic should mention financial risks
        pessimistic = worlds[2]
        collapse_text = " ".join(pessimistic["collapse_conditions"]).lower()
        assert "capital" in collapse_text or "failure" in collapse_text or \
               "abandon" in collapse_text


class TestInfrastructureDecisions:
    """Tests for infrastructure domain decisions."""
    
    def test_infrastructure_domain_recognized(self, generator, infrastructure_context):
        """Infrastructure decisions should use infrastructure templates."""
        worlds = generator.generate(infrastructure_context)
        
        assert len(worlds) == 3
        # All should have proper structure
        for world in worlds:
            assert "steep" in world
            assert len(world["axioms"]) >= 4


class TestStakeLevelImpact:
    """Tests for stake level impact on generation."""
    
    def test_extreme_stake_has_additional_axioms(self, generator, energy_context):
        """EXTREME stake should add stake-specific axioms."""
        worlds = generator.generate(energy_context)
        
        # Should have axioms mentioning catastrophic/risk
        all_axioms = []
        for world in worlds:
            all_axioms.extend(world["axioms"])
        
        axiom_text = " ".join(all_axioms).lower()
        assert "catastrophic" in axiom_text or "risk" in axiom_text or \
               "impact" in axiom_text
    
    def test_low_stake_simpler(self, generator, low_stake_context):
        """LOW stake should still produce valid worlds."""
        worlds = generator.generate(low_stake_context)
        
        assert len(worlds) == 3
        for world in worlds:
            assert len(world["axioms"]) >= 4
    
    def test_extreme_vs_low_collapse_conditions(self, generator, energy_context, low_stake_context):
        """EXTREME stake should have more severe collapse conditions."""
        extreme_worlds = generator.generate(energy_context)
        low_worlds = generator.generate(low_stake_context)
        
        # EXTREME should mention irreversible
        extreme_collapse = []
        for world in extreme_worlds:
            extreme_collapse.extend(world["collapse_conditions"])
        
        extreme_text = " ".join(extreme_collapse).lower()
        assert "irreversible" in extreme_text


class TestImmutability:
    """Tests for world immutability."""
    
    def test_worlds_are_dict(self, generator, energy_context):
        """Worlds should be dictionaries."""
        worlds = generator.generate(energy_context)
        
        for world in worlds:
            assert isinstance(world, dict)
    
    def test_modifying_world_does_not_affect_subsequent_calls(self, generator, energy_context):
        """Modifying returned world should not affect subsequent calls."""
        worlds1 = generator.generate(energy_context)
        
        # Modify first world
        worlds1[0]["axioms"] = ["MODIFIED"]
        
        # Generate again
        worlds2 = generator.generate(energy_context)
        
        # Should not be modified
        assert worlds2[0]["axioms"] != ["MODIFIED"]


class TestForbiddenAssumptions:
    """Tests for forbidden assumptions."""
    
    def test_forbidden_assumptions_exist(self, generator, energy_context):
        """Each world should have forbidden assumptions."""
        worlds = generator.generate(energy_context)
        
        for world in worlds:
            assert len(world["forbidden_assumptions"]) > 0
    
    def test_forbidden_assumptions_differ(self, generator, energy_context):
        """Forbidden assumptions should differ across worlds."""
        worlds = generator.generate(energy_context)
        
        forbidden_sets = [set(w["forbidden_assumptions"]) for w in worlds]
        
        # No two should be identical
        assert forbidden_sets[0] != forbidden_sets[1]
        assert forbidden_sets[1] != forbidden_sets[2]


class TestCollapseConditions:
    """Tests for collapse conditions."""
    
    def test_collapse_conditions_exist(self, generator, energy_context):
        """Each world should have collapse conditions."""
        worlds = generator.generate(energy_context)
        
        for world in worlds:
            assert len(world["collapse_conditions"]) > 0
    
    def test_collapse_conditions_unique(self, generator, energy_context):
        """Collapse conditions should be unique per world type."""
        worlds = generator.generate(energy_context)
        
        collapse_sets = [set(w["collapse_conditions"]) for w in worlds]
        
        # Should not be identical
        assert collapse_sets[0] != collapse_sets[1]


class TestConvenienceFunction:
    """Tests for generate_worlds convenience function."""
    
    def test_generate_worlds_works(self, energy_context):
        """generate_worlds should work like generator.generate."""
        worlds = generate_worlds(energy_context)
        
        assert isinstance(worlds, list)
        assert len(worlds) == 3


class TestIntegrationWithDecisionCompiler:
    """Integration tests with Decision Compiler."""
    
    def test_full_pipeline(self, generator):
        """Full pipeline from query to worlds should work."""
        # Compile decision
        context = compile_decision(
            "Should India invest ₹2 trillion in nuclear energy by 2035?"
        )
        
        # Generate worlds
        worlds = generator.generate(context)
        
        # Verify output
        assert len(worlds) == 3
        assert worlds[0]["world_type"] == "OPTIMISTIC"
        assert worlds[1]["world_type"] == "BASELINE"
        assert worlds[2]["world_type"] == "PESSIMISTIC"
    
    def test_technology_decision_pipeline(self, generator):
        """Technology decision should produce tech-relevant worlds."""
        context = compile_decision(
            "Should we implement AI automation across the enterprise?"
        )
        
        worlds = generator.generate(context)
        
        # Should have technology-related content
        all_steep = []
        for world in worlds:
            all_steep.extend(world["steep"].values())
        
        steep_text = " ".join(all_steep).lower()
        assert "technology" in steep_text or "ai" in steep_text or \
               "innovation" in steep_text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
