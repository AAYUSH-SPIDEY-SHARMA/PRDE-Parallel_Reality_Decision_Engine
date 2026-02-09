"""
PRDE Refusal Grammar
Phase 7B / Module 1

Controlled grammar for refusal explanations that:
- Cannot be misread as indecision
- Cannot be interpreted as "lack of capability"
- Cannot be reframed as a suggestion

CRITICAL: No free-form text. No synonyms. No paraphrasing.
Every output is deterministic and traceable.
"""

from enum import Enum
from typing import Dict, List, Optional
from dataclasses import dataclass


class RefusalReason(Enum):
    """
    Finite set of refusal reasons.
    
    Each reason maps to exactly one explanation template.
    No additional reasons may be added without tests.
    """
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    WORLD_DISAGREEMENT = "world_disagreement"
    UNSTABLE_ARGUMENT_GRAPH = "unstable_argument_graph"
    SPRT_CONTINUATION_EXCEEDED = "sprt_continuation_exceeded"
    CATASTROPHIC_MINORITY_RISK = "catastrophic_minority_risk"
    AXIOM_COLLAPSE = "axiom_collapse"
    NEUTRAL_EVIDENCE_STALL = "neutral_evidence_stall"


class RefusalCategory(Enum):
    """
    High-level categorization of refusal.
    
    Used for routing to correct template set.
    """
    EVIDENTIAL = "evidential"       # Evidence-based refusal
    STRUCTURAL = "structural"       # Structure-based refusal (graph, worlds)
    PROCEDURAL = "procedural"       # Process-based refusal (max rounds, etc.)


@dataclass(frozen=True)
class RefusalTemplate:
    """
    Immutable refusal template.
    
    Each template is a fixed string with NO interpolation points
    except for explicitly defined slots.
    """
    reason: RefusalReason
    category: RefusalCategory
    headline: str
    body: str
    technical_reference: str
    
    def render(self) -> Dict[str, str]:
        """Render template to output dictionary."""
        return {
            "reason_code": self.reason.value,
            "category": self.category.value,
            "headline": self.headline,
            "body": self.body,
            "technical_reference": self.technical_reference
        }


# TEMPLATE DEFINITIONS (IMMUTABLE)
# Each template is a fixed string. No synonyms. No paraphrasing.

REFUSAL_TEMPLATES: Dict[RefusalReason, RefusalTemplate] = {
    
    RefusalReason.INSUFFICIENT_EVIDENCE: RefusalTemplate(
        reason=RefusalReason.INSUFFICIENT_EVIDENCE,
        category=RefusalCategory.EVIDENTIAL,
        headline="Decision outcome cannot be established.",
        body=(
            "The system evaluated this decision across multiple incompatible future worlds. "
            "The accumulated evidence does not cross the statistical threshold required "
            "to assert either robustness or fragility. "
            "Asserting a verdict would violate error rate guarantees. "
            "The system refuses to assert safety."
        ),
        technical_reference="sprt.py:166-175 | Threshold comparison"
    ),
    
    RefusalReason.WORLD_DISAGREEMENT: RefusalTemplate(
        reason=RefusalReason.WORLD_DISAGREEMENT,
        category=RefusalCategory.STRUCTURAL,
        headline="Future worlds produce incompatible predictions.",
        body=(
            "The system evaluated this decision under optimistic, baseline, and pessimistic futures. "
            "At least one world predicts unacceptable failure while others predict success. "
            "No action survives all plausible futures. "
            "The system refuses to assert safety."
        ),
        technical_reference="qbaf.py:229-270 | U_min calculation"
    ),
    
    RefusalReason.UNSTABLE_ARGUMENT_GRAPH: RefusalTemplate(
        reason=RefusalReason.UNSTABLE_ARGUMENT_GRAPH,
        category=RefusalCategory.STRUCTURAL,
        headline="Argument structure did not stabilize.",
        body=(
            "The adversarial argument graph failed to converge to a stable fixed point. "
            "This indicates unresolved cyclic attacks between agents. "
            "Extracting a reliable utility signal is not possible. "
            "The system refuses to assert safety."
        ),
        technical_reference="qbaf.py:162-227 | Damped iteration"
    ),
    
    RefusalReason.SPRT_CONTINUATION_EXCEEDED: RefusalTemplate(
        reason=RefusalReason.SPRT_CONTINUATION_EXCEEDED,
        category=RefusalCategory.PROCEDURAL,
        headline="Maximum evaluation rounds reached without convergence.",
        body=(
            "The system executed the maximum allowed debate rounds. "
            "The log-likelihood ratio remained in the continuation region throughout. "
            "Neither robustness nor fragility can be established with statistical rigor. "
            "The system refuses to assert safety."
        ),
        technical_reference="sprt.py:172-174 | Max rounds termination"
    ),
    
    RefusalReason.CATASTROPHIC_MINORITY_RISK: RefusalTemplate(
        reason=RefusalReason.CATASTROPHIC_MINORITY_RISK,
        category=RefusalCategory.STRUCTURAL,
        headline="Catastrophic outcome identified in minority scenario.",
        body=(
            "At least one evaluated future world predicts catastrophic failure. "
            "The minimax regret criterion requires rejection when any world fails. "
            "Proceeding would accept unquantified tail risk. "
            "The system refuses to assert safety."
        ),
        technical_reference="qbaf.py:229-270 | Minimax via U_min"
    ),
    
    RefusalReason.AXIOM_COLLAPSE: RefusalTemplate(
        reason=RefusalReason.AXIOM_COLLAPSE,
        category=RefusalCategory.STRUCTURAL,
        headline="World model axiom invalidated during evaluation.",
        body=(
            "During adversarial debate, evidence emerged that invalidates "
            "a foundational axiom of at least one world model. "
            "The evaluation cannot proceed on collapsed assumptions. "
            "The system refuses to assert safety."
        ),
        technical_reference="world_generator.py | Axiom validation"
    ),
    
    RefusalReason.NEUTRAL_EVIDENCE_STALL: RefusalTemplate(
        reason=RefusalReason.NEUTRAL_EVIDENCE_STALL,
        category=RefusalCategory.EVIDENTIAL,
        headline="Evidence remained statistically neutral.",
        body=(
            "The observed utility scores concentrated near 0.5. "
            "At this value, the log-likelihood ratio increment is exactly zero. "
            "No evidence accumulated for either robustness or fragility. "
            "The system refuses to assert safety."
        ),
        technical_reference="sprt.py:225-248 | Neutral symmetry property"
    ),
}


class RefusalGrammar:
    """
    Controlled grammar engine for refusal explanations.
    
    This class provides deterministic, template-based refusal rendering.
    No free-form text generation. No LLM calls. No interpolation.
    """
    
    def __init__(self):
        """Initialize with immutable template set."""
        self._templates = REFUSAL_TEMPLATES.copy()
        self._validate_completeness()
    
    def _validate_completeness(self) -> None:
        """Verify all RefusalReason values have templates."""
        for reason in RefusalReason:
            if reason not in self._templates:
                raise ValueError(
                    f"RefusalReason.{reason.name} has no template. "
                    "Grammar is incomplete."
                )
    
    def get_template(self, reason: RefusalReason) -> RefusalTemplate:
        """
        Get the template for a specific refusal reason.
        
        Args:
            reason: The refusal reason enum value
            
        Returns:
            The corresponding RefusalTemplate
            
        Raises:
            KeyError: If reason has no template (should never happen)
        """
        return self._templates[reason]
    
    def render_refusal(self, reason: RefusalReason) -> Dict[str, str]:
        """
        Render a refusal explanation.
        
        Args:
            reason: The refusal reason enum value
            
        Returns:
            Dictionary with headline, body, and references
        """
        template = self.get_template(reason)
        return template.render()
    
    def render_refusal_with_context(
        self,
        reason: RefusalReason,
        run_id: str,
        rounds_executed: int,
        final_llr: float
    ) -> Dict[str, str]:
        """
        Render refusal with run context (no interpolation into body).
        
        Context is appended as structured metadata, NOT interpolated
        into the explanation text.
        
        Args:
            reason: The refusal reason
            run_id: The PRDE run identifier
            rounds_executed: Number of debate rounds completed
            final_llr: Final log-likelihood ratio value
            
        Returns:
            Dictionary with explanation and metadata
        """
        base = self.render_refusal(reason)
        
        # Context is SEPARATE from explanation - no interpolation
        base["context"] = {
            "run_id": run_id,
            "rounds_executed": rounds_executed,
            "final_llr": round(final_llr, 6)
        }
        
        return base
    
    def get_all_reasons(self) -> List[RefusalReason]:
        """Get all defined refusal reasons."""
        return list(RefusalReason)
    
    def get_reasons_by_category(
        self, 
        category: RefusalCategory
    ) -> List[RefusalReason]:
        """Get all refusal reasons in a specific category."""
        return [
            reason for reason, template in self._templates.items()
            if template.category == category
        ]
    
    def verify_template_determinism(self) -> bool:
        """
        Verify that all templates produce identical output on repeated calls.
        
        Returns:
            True if all templates are deterministic
        """
        for reason in RefusalReason:
            output1 = self.render_refusal(reason)
            output2 = self.render_refusal(reason)
            if output1 != output2:
                return False
        return True
    
    def get_forbidden_phrases(self) -> List[str]:
        """
        Return list of phrases that must NEVER appear in refusal text.
        
        These phrases would introduce epistemic loss or coercibility.
        """
        return [
            "we recommend",
            "you should",
            "consider",
            "perhaps",
            "maybe",
            "might want to",
            "sorry",
            "apologize",
            "unfortunately",
            "try again",
            "retry",
            "rerun",
            "run again",
            "confident",
            "confidence",
            "probability",
            "likely",
            "unlikely",
            "best option",
            "better choice",
            "suggest",
            "suggestion",
        ]
    
    def validate_no_forbidden_phrases(self) -> bool:
        """
        Verify no template contains forbidden phrases.
        
        Returns:
            True if all templates pass validation
        """
        forbidden = self.get_forbidden_phrases()
        
        for reason, template in self._templates.items():
            combined_text = (
                template.headline.lower() + " " + 
                template.body.lower()
            )
            for phrase in forbidden:
                if phrase in combined_text:
                    return False
        return True


# Singleton instance for module-level access
_grammar_instance: Optional[RefusalGrammar] = None


def get_refusal_grammar() -> RefusalGrammar:
    """Get singleton RefusalGrammar instance."""
    global _grammar_instance
    if _grammar_instance is None:
        _grammar_instance = RefusalGrammar()
    return _grammar_instance


def render_refusal(reason: RefusalReason) -> Dict[str, str]:
    """
    Convenience function to render a refusal.
    
    Args:
        reason: The refusal reason
        
    Returns:
        Rendered refusal dictionary
    """
    return get_refusal_grammar().render_refusal(reason)
