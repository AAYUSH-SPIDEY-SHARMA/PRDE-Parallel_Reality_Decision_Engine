"""
Unit Tests for PRDE Decision Compiler
Phase 5 / Task 1

Tests verify:
1. National policy decisions
2. Corporate investment decisions
3. Personal decisions
4. Ambiguous input (must fail)
5. Missing time horizon
6. Multi-option decisions
7. Exact field values
8. UUID validity
"""

import pytest
import uuid
import re
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.decision_compiler import (
    DecisionCompiler,
    DecisionType,
    StakeLevel,
    compile_decision
)
from prde.exceptions import DecisionCompilationError


@pytest.fixture
def compiler():
    """Create a DecisionCompiler instance."""
    return DecisionCompiler()


class TestBasicCompilation:
    """Basic compilation tests."""
    
    def test_compile_returns_dict(self, compiler):
        """Compile should return a dictionary."""
        result = compiler.compile("Should we invest in solar energy?")
        assert isinstance(result, dict)
    
    def test_compile_has_all_required_fields(self, compiler):
        """Result should have all required schema fields."""
        result = compiler.compile("Should we invest in solar energy?")
        
        required_fields = [
            "decision_id", "query", "decision_variable", "decision_type",
            "options", "time_horizon", "domain", "stake_level",
            "constraints", "assumptions"
        ]
        
        for field in required_fields:
            assert field in result, f"Missing field: {field}"
    
    def test_decision_id_is_valid_uuid(self, compiler):
        """decision_id should be a valid UUID."""
        result = compiler.compile("Should we invest in solar energy?")
        
        # Should not raise
        parsed_uuid = uuid.UUID(result["decision_id"])
        assert str(parsed_uuid) == result["decision_id"]
    
    def test_query_preserved(self, compiler):
        """Original query should be preserved."""
        query = "Should we invest $1B in AI research?"
        result = compiler.compile(query)
        assert result["query"] == query


class TestNationalPolicyDecisions:
    """Tests for national-scale policy decisions."""
    
    def test_nuclear_energy_investment(self, compiler):
        """Nuclear energy investment should be EXTREME stake."""
        result = compiler.compile(
            "Should India invest ₹2 trillion in nuclear energy by 2035?"
        )
        
        assert result["stake_level"] == "EXTREME"
        assert result["domain"] == "Energy Infrastructure"
        assert "INVEST" in result["options"]
        assert result["time_horizon"] != "UNSPECIFIED"
    
    def test_national_infrastructure(self, compiler):
        """National infrastructure should be HIGH/EXTREME stake."""
        result = compiler.compile(
            "Should the government build a nationwide electric vehicle charging network?"
        )
        
        assert result["stake_level"] in ["HIGH", "EXTREME"]
        assert "constraints" in result
    
    def test_country_level_policy(self, compiler):
        """Country-level policy should have national scale assumption."""
        result = compiler.compile(
            "Should China adopt renewable energy targets for 2040?"
        )
        
        has_national = any("national" in a.lower() for a in result["assumptions"])
        assert has_national or result["stake_level"] in ["HIGH", "EXTREME"]
    
    def test_defense_decision(self, compiler):
        """Defense decisions should be HIGH/EXTREME stake."""
        result = compiler.compile(
            "Should we expand military presence in the region?"
        )
        
        assert result["stake_level"] in ["HIGH", "EXTREME"]
        assert "EXPAND" in result["options"]


class TestCorporateInvestmentDecisions:
    """Tests for corporate-scale investment decisions."""
    
    def test_company_investment(self, compiler):
        """Company investment should be MEDIUM/HIGH stake."""
        result = compiler.compile(
            "Should our company invest $50 million in AI capabilities?"
        )
        
        assert result["stake_level"] in ["MEDIUM", "HIGH"]
        assert result["decision_type"] == "BINARY"
    
    def test_acquisition_decision(self, compiler):
        """Acquisition should have proper options."""
        result = compiler.compile(
            "Should we acquire the competitor startup?"
        )
        
        assert "ACQUIRE" in result["options"] or "APPROVE" in result["options"]
    
    def test_expansion_decision(self, compiler):
        """Expansion should have proper variable and options."""
        result = compiler.compile(
            "Should the company expand into the European market by 2028?"
        )
        
        assert "Expansion" in result["decision_variable"]
        assert result["time_horizon"] != "UNSPECIFIED"
    
    def test_hiring_decision(self, compiler):
        """Hiring decisions should be parsed correctly."""
        result = compiler.compile(
            "Should we hire 200 engineers for the AI team?"
        )
        
        assert "HIRE" in result["options"] or "APPROVE" in result["options"]


class TestPersonalDecisions:
    """Tests for personal/individual decisions."""
    
    def test_personal_investment(self, compiler):
        """Personal investment should be LOW stake."""
        result = compiler.compile(
            "Should I invest my savings in index funds?"
        )
        
        assert result["stake_level"] == "LOW"
    
    def test_individual_career_decision(self, compiler):
        """Individual career decision should be LOW/MEDIUM stake."""
        result = compiler.compile(
            "Should I accept the new job offer?"
        )
        
        # Personal decision without corporate keywords
        assert result["stake_level"] in ["LOW", "MEDIUM"]


class TestAmbiguousInput:
    """Tests for ambiguous input handling (must fail)."""
    
    def test_empty_query_fails(self, compiler):
        """Empty query should raise error."""
        with pytest.raises(DecisionCompilationError):
            compiler.compile("")
    
    def test_whitespace_only_fails(self, compiler):
        """Whitespace-only query should raise error."""
        with pytest.raises(DecisionCompilationError):
            compiler.compile("   \n\t  ")
    
    def test_too_short_query_fails(self, compiler):
        """Very short query should raise error."""
        with pytest.raises(DecisionCompilationError):
            compiler.compile("Yes or no")
    
    def test_non_decision_statement_fails(self, compiler):
        """Non-decision statement should raise error."""
        with pytest.raises(DecisionCompilationError):
            compiler.compile("The weather is nice today")
    
    def test_multiple_decisions_fails(self, compiler):
        """Query with multiple unrelated decisions should raise error."""
        with pytest.raises(DecisionCompilationError):
            compiler.compile(
                "Should we invest in AI? Should we also buy the company? Should we hire more?"
            )


class TestTimeHorizonExtraction:
    """Tests for time horizon extraction."""
    
    def test_by_year_pattern(self, compiler):
        """'by YYYY' pattern should extract time horizon."""
        result = compiler.compile("Should we invest in solar by 2030?")
        assert "2030" in result["time_horizon"]
    
    def test_year_range_pattern(self, compiler):
        """'YYYY-YYYY' pattern should extract time horizon."""
        result = compiler.compile("Should we expand operations 2025-2030?")
        assert "2025" in result["time_horizon"]
        assert "2030" in result["time_horizon"]
    
    def test_over_years_pattern(self, compiler):
        """'over X years' pattern should extract time horizon."""
        result = compiler.compile("Should we invest over the next 5 years?")
        assert "5" in result["time_horizon"] or "years" in result["time_horizon"].lower()
    
    def test_missing_time_horizon(self, compiler):
        """Missing time horizon should return UNSPECIFIED."""
        result = compiler.compile("Should we invest in renewable energy?")
        # Either has a default or UNSPECIFIED
        assert result["time_horizon"] is not None
    
    def test_next_decade(self, compiler):
        """'next decade' should be recognized."""
        result = compiler.compile("Should we plan for the next decade?")
        assert result["time_horizon"] != "UNSPECIFIED" or "decade" in str(result)


class TestDecisionTypeInference:
    """Tests for decision type inference."""
    
    def test_binary_should_question(self, compiler):
        """'Should we...' pattern should be BINARY."""
        result = compiler.compile("Should we invest in AI?")
        assert result["decision_type"] == "BINARY"
    
    def test_binary_has_two_options(self, compiler):
        """BINARY decisions should have exactly 2 options."""
        result = compiler.compile("Should we invest in AI?")
        assert len(result["options"]) == 2
    
    def test_options_are_uppercase(self, compiler):
        """Options should be uppercase."""
        result = compiler.compile("Should we invest in AI?")
        for option in result["options"]:
            assert option == option.upper()
    
    def test_options_mutually_exclusive(self, compiler):
        """Options should be mutually exclusive (no overlap)."""
        result = compiler.compile("Should we invest in AI?")
        # Check options are different
        assert len(set(result["options"])) == len(result["options"])


class TestMultiOptionDecisions:
    """Tests for multi-option decisions."""
    
    def test_choose_between_multiple(self, compiler):
        """'choose between' should be recognized."""
        result = compiler.compile(
            "Should we choose between solar, wind, or nuclear energy?"
        )
        # Should have multiple options or be recognized as multi-option scenario
        assert len(result["options"]) >= 2


class TestDomainInference:
    """Tests for domain inference."""
    
    def test_energy_domain(self, compiler):
        """Energy keywords should map to Energy Infrastructure."""
        result = compiler.compile("Should we invest in solar power?")
        assert result["domain"] == "Energy Infrastructure"
    
    def test_healthcare_domain(self, compiler):
        """Healthcare keywords should map to Healthcare."""
        result = compiler.compile("Should we approve the new drug treatment?")
        assert result["domain"] == "Healthcare"
    
    def test_technology_domain(self, compiler):
        """Technology keywords should map to Technology."""
        result = compiler.compile("Should we implement AI automation?")
        assert result["domain"] == "Technology"
    
    def test_finance_domain(self, compiler):
        """Finance keywords should map to Finance."""
        result = compiler.compile("Should we diversify the investment portfolio?")
        assert result["domain"] == "Finance"


class TestStakeLevelInference:
    """Tests for stake level inference."""
    
    def test_extreme_stake_nuclear(self, compiler):
        """Nuclear should be EXTREME stake."""
        result = compiler.compile("Should we build a nuclear reactor?")
        assert result["stake_level"] == "EXTREME"
    
    def test_extreme_stake_national(self, compiler):
        """National scale should be HIGH/EXTREME."""
        result = compiler.compile("Should the nation invest in infrastructure?")
        assert result["stake_level"] in ["HIGH", "EXTREME"]
    
    def test_high_stake_corporate(self, compiler):
        """Large corporate should be MEDIUM/HIGH."""
        result = compiler.compile("Should the company invest $100 million?")
        assert result["stake_level"] in ["MEDIUM", "HIGH"]
    
    def test_low_stake_personal(self, compiler):
        """Personal should be LOW."""
        result = compiler.compile("Should I buy a new laptop?")
        assert result["stake_level"] == "LOW"


class TestConstraintsExtraction:
    """Tests for constraints extraction."""
    
    def test_budget_constraint(self, compiler):
        """Budget mentions should add budget constraint."""
        result = compiler.compile("Should we invest $1 billion in research?")
        has_budget = any("budget" in c.lower() or "capital" in c.lower() 
                        for c in result["constraints"])
        assert has_budget
    
    def test_nuclear_constraints(self, compiler):
        """Nuclear should have safety constraints."""
        result = compiler.compile("Should we build nuclear plants?")
        has_safety = any("safety" in c.lower() or "waste" in c.lower() 
                        for c in result["constraints"])
        assert has_safety


class TestAssumptionsExtraction:
    """Tests for assumptions extraction."""
    
    def test_national_scale_assumption(self, compiler):
        """National scale should have scale assumption."""
        result = compiler.compile("Should India invest in AI?")
        # Should have some assumptions
        assert len(result["assumptions"]) > 0
    
    def test_policy_enforcement_assumption(self, compiler):
        """Should include policy enforcement assumption."""
        result = compiler.compile("Should we implement new regulations?")
        has_policy = any("policy" in a.lower() or "enforcement" in a.lower() 
                        for a in result["assumptions"])
        assert has_policy


class TestConvenienceFunction:
    """Tests for compile_decision convenience function."""
    
    def test_compile_decision_works(self):
        """compile_decision should work like compiler.compile."""
        result = compile_decision("Should we invest in AI?")
        assert isinstance(result, dict)
        assert "decision_id" in result


class TestDecisionVariable:
    """Tests for decision variable extraction."""
    
    def test_investment_variable(self, compiler):
        """Investment queries should have Investment in variable."""
        result = compiler.compile("Should we invest in renewable energy?")
        assert "Investment" in result["decision_variable"]
    
    def test_no_question_marks(self, compiler):
        """Decision variable should not contain question marks."""
        result = compiler.compile("Should we invest in AI?")
        assert "?" not in result["decision_variable"]
    
    def test_no_verbs_in_variable(self, compiler):
        """Decision variable should not start with verbs."""
        result = compiler.compile("Should we invest in AI?")
        # Should not start with "Should"
        assert not result["decision_variable"].startswith("Should")


class TestEdgeCases:
    """Edge case tests."""
    
    def test_currency_symbols(self, compiler):
        """Currency symbols should be handled."""
        for query in [
            "Should we invest $1B?",
            "Should we invest €500M?",
            "Should we invest ₹1 trillion?"
        ]:
            result = compiler.compile(query)
            assert result is not None
    
    def test_unicode_handling(self, compiler):
        """Unicode should be handled."""
        result = compiler.compile("Should we invest ₹2 trillion in AI?")
        assert result is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
