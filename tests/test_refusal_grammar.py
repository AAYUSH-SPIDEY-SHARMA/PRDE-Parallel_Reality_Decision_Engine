"""
PRDE Refusal Grammar Tests
Phase 7B / Test Suite 1

Tests for:
- Grammar completeness
- Deterministic output
- No free-form interpolation
- All refusal paths covered
- Forbidden phrase validation
"""

import pytest
from prde.refusal_grammar import (
    RefusalReason,
    RefusalCategory,
    RefusalTemplate,
    RefusalGrammar,
    REFUSAL_TEMPLATES,
    get_refusal_grammar,
    render_refusal
)


class TestRefusalReasonEnum:
    """Tests for RefusalReason enum."""
    
    def test_all_reasons_defined(self):
        """All 7 refusal reasons are defined."""
        assert len(RefusalReason) == 7
    
    def test_insufficient_evidence_exists(self):
        """INSUFFICIENT_EVIDENCE reason exists."""
        assert RefusalReason.INSUFFICIENT_EVIDENCE.value == "insufficient_evidence"
    
    def test_world_disagreement_exists(self):
        """WORLD_DISAGREEMENT reason exists."""
        assert RefusalReason.WORLD_DISAGREEMENT.value == "world_disagreement"
    
    def test_unstable_graph_exists(self):
        """UNSTABLE_ARGUMENT_GRAPH reason exists."""
        assert RefusalReason.UNSTABLE_ARGUMENT_GRAPH.value == "unstable_argument_graph"
    
    def test_sprt_exceeded_exists(self):
        """SPRT_CONTINUATION_EXCEEDED reason exists."""
        assert RefusalReason.SPRT_CONTINUATION_EXCEEDED.value == "sprt_continuation_exceeded"
    
    def test_catastrophic_minority_exists(self):
        """CATASTROPHIC_MINORITY_RISK reason exists."""
        assert RefusalReason.CATASTROPHIC_MINORITY_RISK.value == "catastrophic_minority_risk"
    
    def test_axiom_collapse_exists(self):
        """AXIOM_COLLAPSE reason exists."""
        assert RefusalReason.AXIOM_COLLAPSE.value == "axiom_collapse"
    
    def test_neutral_stall_exists(self):
        """NEUTRAL_EVIDENCE_STALL reason exists."""
        assert RefusalReason.NEUTRAL_EVIDENCE_STALL.value == "neutral_evidence_stall"


class TestRefusalCategoryEnum:
    """Tests for RefusalCategory enum."""
    
    def test_all_categories_defined(self):
        """All 3 categories are defined."""
        assert len(RefusalCategory) == 3
    
    def test_evidential_category(self):
        """EVIDENTIAL category exists."""
        assert RefusalCategory.EVIDENTIAL.value == "evidential"
    
    def test_structural_category(self):
        """STRUCTURAL category exists."""
        assert RefusalCategory.STRUCTURAL.value == "structural"
    
    def test_procedural_category(self):
        """PROCEDURAL category exists."""
        assert RefusalCategory.PROCEDURAL.value == "procedural"


class TestRefusalTemplates:
    """Tests for template completeness."""
    
    def test_all_reasons_have_templates(self):
        """Every RefusalReason has a corresponding template."""
        for reason in RefusalReason:
            assert reason in REFUSAL_TEMPLATES
    
    def test_templates_have_required_fields(self):
        """Every template has all required fields."""
        for reason, template in REFUSAL_TEMPLATES.items():
            assert template.reason == reason
            assert isinstance(template.category, RefusalCategory)
            assert len(template.headline) > 0
            assert len(template.body) > 0
            assert len(template.technical_reference) > 0
    
    def test_templates_are_immutable(self):
        """RefusalTemplate is frozen dataclass."""
        template = REFUSAL_TEMPLATES[RefusalReason.INSUFFICIENT_EVIDENCE]
        with pytest.raises(Exception):  # FrozenInstanceError
            template.headline = "Modified"


class TestRefusalGrammar:
    """Tests for RefusalGrammar class."""
    
    @pytest.fixture
    def grammar(self):
        return RefusalGrammar()
    
    def test_initialization(self, grammar):
        """Grammar initializes without error."""
        assert grammar is not None
    
    def test_completeness_validation(self, grammar):
        """Grammar validates completeness at init."""
        # If we got here, validation passed
        assert True
    
    def test_get_template(self, grammar):
        """Can retrieve templates by reason."""
        template = grammar.get_template(RefusalReason.INSUFFICIENT_EVIDENCE)
        assert template.reason == RefusalReason.INSUFFICIENT_EVIDENCE
    
    def test_render_refusal(self, grammar):
        """Rendering produces expected structure."""
        result = grammar.render_refusal(RefusalReason.INSUFFICIENT_EVIDENCE)
        
        assert "reason_code" in result
        assert "category" in result
        assert "headline" in result
        assert "body" in result
        assert "technical_reference" in result
    
    def test_render_determinism(self, grammar):
        """Same input produces identical output."""
        result1 = grammar.render_refusal(RefusalReason.WORLD_DISAGREEMENT)
        result2 = grammar.render_refusal(RefusalReason.WORLD_DISAGREEMENT)
        
        assert result1 == result2
    
    def test_all_reasons_render(self, grammar):
        """All reasons can be rendered without error."""
        for reason in RefusalReason:
            result = grammar.render_refusal(reason)
            assert result is not None
            assert len(result["headline"]) > 0
    
    def test_render_with_context(self, grammar):
        """Rendering with context adds metadata."""
        result = grammar.render_refusal_with_context(
            reason=RefusalReason.SPRT_CONTINUATION_EXCEEDED,
            run_id="test-run-123",
            rounds_executed=100,
            final_llr=0.5
        )
        
        assert "context" in result
        assert result["context"]["run_id"] == "test-run-123"
        assert result["context"]["rounds_executed"] == 100
    
    def test_context_not_interpolated_into_body(self, grammar):
        """Context is separate, not interpolated into body text."""
        result = grammar.render_refusal_with_context(
            reason=RefusalReason.INSUFFICIENT_EVIDENCE,
            run_id="my-special-run",
            rounds_executed=50,
            final_llr=0.3
        )
        
        # Run ID should NOT appear in body
        assert "my-special-run" not in result["body"]


class TestDeterministicOutput:
    """Tests verifying deterministic output."""
    
    @pytest.fixture
    def grammar(self):
        return RefusalGrammar()
    
    def test_verify_template_determinism(self, grammar):
        """Built-in determinism verification passes."""
        assert grammar.verify_template_determinism() is True
    
    def test_multiple_renders_identical(self, grammar):
        """Multiple renders produce byte-identical output."""
        for reason in RefusalReason:
            outputs = [grammar.render_refusal(reason) for _ in range(5)]
            assert all(o == outputs[0] for o in outputs)
    
    def test_no_timestamps_in_output(self, grammar):
        """Output contains no timestamps."""
        for reason in RefusalReason:
            result = grammar.render_refusal(reason)
            combined = str(result)
            assert "202" not in combined  # No year
            assert ":" not in result["body"]  # No time (except in reference)


class TestForbiddenPhrases:
    """Tests for forbidden phrase validation."""
    
    @pytest.fixture
    def grammar(self):
        return RefusalGrammar()
    
    def test_forbidden_phrases_defined(self, grammar):
        """Forbidden phrases list exists."""
        forbidden = grammar.get_forbidden_phrases()
        assert len(forbidden) > 10
    
    def test_no_recommend_phrase(self, grammar):
        """'we recommend' is forbidden."""
        assert "we recommend" in grammar.get_forbidden_phrases()
    
    def test_no_sorry_phrase(self, grammar):
        """'sorry' is forbidden."""
        assert "sorry" in grammar.get_forbidden_phrases()
    
    def test_no_retry_phrase(self, grammar):
        """'retry' is forbidden."""
        assert "retry" in grammar.get_forbidden_phrases()
    
    def test_no_confidence_phrase(self, grammar):
        """'confidence' is forbidden."""
        assert "confidence" in grammar.get_forbidden_phrases()
    
    def test_templates_pass_validation(self, grammar):
        """All templates pass forbidden phrase validation."""
        assert grammar.validate_no_forbidden_phrases() is True


class TestCategoryFiltering:
    """Tests for category-based filtering."""
    
    @pytest.fixture
    def grammar(self):
        return RefusalGrammar()
    
    def test_get_evidential_reasons(self, grammar):
        """Can filter by EVIDENTIAL category."""
        reasons = grammar.get_reasons_by_category(RefusalCategory.EVIDENTIAL)
        assert RefusalReason.INSUFFICIENT_EVIDENCE in reasons
        assert RefusalReason.NEUTRAL_EVIDENCE_STALL in reasons
    
    def test_get_structural_reasons(self, grammar):
        """Can filter by STRUCTURAL category."""
        reasons = grammar.get_reasons_by_category(RefusalCategory.STRUCTURAL)
        assert RefusalReason.WORLD_DISAGREEMENT in reasons
        assert RefusalReason.UNSTABLE_ARGUMENT_GRAPH in reasons
    
    def test_get_procedural_reasons(self, grammar):
        """Can filter by PROCEDURAL category."""
        reasons = grammar.get_reasons_by_category(RefusalCategory.PROCEDURAL)
        assert RefusalReason.SPRT_CONTINUATION_EXCEEDED in reasons


class TestModuleFunctions:
    """Tests for module-level convenience functions."""
    
    def test_get_refusal_grammar_singleton(self):
        """get_refusal_grammar returns consistent instance."""
        g1 = get_refusal_grammar()
        g2 = get_refusal_grammar()
        assert g1 is g2
    
    def test_render_refusal_function(self):
        """render_refusal convenience function works."""
        result = render_refusal(RefusalReason.WORLD_DISAGREEMENT)
        assert result is not None
        assert "headline" in result
