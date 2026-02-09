"""
PRDE Negative Capability Proof
Phase 7C / Module 3

Formally documents what PRDE explicitly CANNOT and DOES NOT do.

This protects against:
- Misuse
- Mis-selling
- Mis-regulation

CRITICAL: This module must:
❌ Not justify limitations emotionally
❌ Not imply future expansion
❌ Not suggest workaround usage
"""

from enum import Enum
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field


class CapabilityCategory(Enum):
    """Categories of non-capabilities."""
    NON_GOAL = "non_goal"
    NON_CAPABILITY = "non_capability"
    INVALID_USE = "invalid_use"
    LIMIT_REASON = "limit_reason"


@dataclass(frozen=True)
class NegativeCapability:
    """
    A formal statement of what PRDE does NOT do.
    
    Each statement includes:
    - The non-capability itself
    - The formal reason (linked to invariants)
    - Whether this is a non-goal, non-capability, or invalid use
    """
    statement: str
    category: CapabilityCategory
    formal_reason: str
    linked_invariant: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "statement": self.statement,
            "category": self.category.value,
            "formal_reason": self.formal_reason,
            "linked_invariant": self.linked_invariant
        }


# NON-GOALS: What PRDE is NOT designed to solve
NON_GOALS: List[NegativeCapability] = [
    NegativeCapability(
        statement="PRDE is NOT a decision-making system.",
        category=CapabilityCategory.NON_GOAL,
        formal_reason="PRDE evaluates decision robustness across adversarial scenarios. "
                     "It does not select, recommend, or execute decisions.",
        linked_invariant="I4: Trust requires evidence"
    ),
    NegativeCapability(
        statement="PRDE is NOT a risk quantification tool.",
        category=CapabilityCategory.NON_GOAL,
        formal_reason="PRDE produces categorical outcomes (ROBUST/FRAGILE/UNCERTAIN), "
                     "not numerical risk scores or probability distributions.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE is NOT a prediction engine.",
        category=CapabilityCategory.NON_GOAL,
        formal_reason="PRDE evaluates current evidence against hypothetical worlds. "
                     "It does not forecast future outcomes or events.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE is NOT a safety certification system.",
        category=CapabilityCategory.NON_GOAL,
        formal_reason="PRDE evaluates convergence of adversarial debate. "
                     "It does not certify safety for deployment or operation.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE is NOT a substitute for human judgment.",
        category=CapabilityCategory.NON_GOAL,
        formal_reason="PRDE is a decision support tool. Human oversight and "
                     "final judgment are required for all decisions.",
        linked_invariant="I3: No hidden override"
    ),
]

# EXPLICIT NON-CAPABILITIES: What PRDE explicitly cannot do
NON_CAPABILITIES: List[NegativeCapability] = [
    NegativeCapability(
        statement="PRDE cannot produce recommendations.",
        category=CapabilityCategory.NON_CAPABILITY,
        formal_reason="No recommendation mechanism exists. Outputs are "
                     "categorical convergence status only.",
        linked_invariant="I4"
    ),
    NegativeCapability(
        statement="PRDE cannot generate probability estimates.",
        category=CapabilityCategory.NON_CAPABILITY,
        formal_reason="SPRT produces log-likelihood ratios for threshold crossing, "
                     "not posterior probabilities of outcomes.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE cannot optimize decisions.",
        category=CapabilityCategory.NON_CAPABILITY,
        formal_reason="PRDE evaluates fixed decision options against worlds. "
                     "It does not search for or synthesize optimal decisions.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE cannot provide moral or ethical judgment.",
        category=CapabilityCategory.NON_CAPABILITY,
        formal_reason="PRDE evaluates epistemological robustness, not ethical merit. "
                     "Moral judgment is outside system scope.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE cannot guarantee decision outcomes.",
        category=CapabilityCategory.NON_CAPABILITY,
        formal_reason="CONVERGED_ROBUST indicates threshold crossing with error bounds "
                     "(α=β=0.01), not outcome guarantees.",
        linked_invariant="I1: No false robustness"
    ),
    NegativeCapability(
        statement="PRDE cannot override refusal to produce robustness.",
        category=CapabilityCategory.NON_CAPABILITY,
        formal_reason="No mechanism exists to convert FAILED_UNCERTAIN to CONVERGED_ROBUST "
                     "without evidence crossing thresholds.",
        linked_invariant="I1, I3"
    ),
    NegativeCapability(
        statement="PRDE cannot hide or suppress uncertainty.",
        category=CapabilityCategory.NON_CAPABILITY,
        formal_reason="FAILED_UNCERTAIN is a first-class terminal output. "
                     "It cannot be converted, suppressed, or hidden.",
        linked_invariant="I1, I2"
    ),
    NegativeCapability(
        statement="PRDE cannot learn from or adapt to feedback.",
        category=CapabilityCategory.NON_CAPABILITY,
        formal_reason="Each PRDE execution is stateless. No learning, adaptation, "
                     "or cross-run state transfer occurs.",
        linked_invariant=None
    ),
]

# INVALID USES: What PRDE must NOT be used for
INVALID_USES: List[NegativeCapability] = [
    NegativeCapability(
        statement="PRDE must NOT be used to justify decisions after the fact.",
        category=CapabilityCategory.INVALID_USE,
        formal_reason="PRDE evaluates decisions before commitment. Post-hoc usage "
                     "violates the intended workflow and creates liability risk.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE must NOT be used to replace regulatory compliance.",
        category=CapabilityCategory.INVALID_USE,
        formal_reason="PRDE does not evaluate legal, regulatory, or compliance requirements. "
                     "It is not a substitute for required certifications.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE must NOT be used for fully autonomous decisions.",
        category=CapabilityCategory.INVALID_USE,
        formal_reason="PRDE requires human oversight for interpretation and final decision. "
                     "Fully automated decision-making is an invalid use case.",
        linked_invariant="I3"
    ),
    NegativeCapability(
        statement="PRDE must NOT be used to blame system for failures.",
        category=CapabilityCategory.INVALID_USE,
        formal_reason="PRDE outputs do not transfer liability. Human decision-makers "
                     "retain responsibility for decisions informed by PRDE.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE must NOT be used to circumvent safety reviews.",
        category=CapabilityCategory.INVALID_USE,
        formal_reason="CONVERGED_ROBUST is not a safety certification. Standard safety "
                     "review processes must be followed independently.",
        linked_invariant=None
    ),
    NegativeCapability(
        statement="PRDE must NOT be re-run until desired outcome appears.",
        category=CapabilityCategory.INVALID_USE,
        formal_reason="Deterministic execution ensures identical inputs produce identical outputs. "
                     "Re-running without context change violates replay integrity.",
        linked_invariant="I2: No silent corruption"
    ),
]

# LIMIT REASONS: Why these limits exist
LIMIT_REASONS: List[NegativeCapability] = [
    NegativeCapability(
        statement="Limits exist to preserve epistemic integrity.",
        category=CapabilityCategory.LIMIT_REASON,
        formal_reason="Expanding PRDE to provide recommendations would violate the core "
                     "design principle that refusal is a safety property.",
        linked_invariant="All invariants"
    ),
    NegativeCapability(
        statement="Limits exist to prevent liability transfer.",
        category=CapabilityCategory.LIMIT_REASON,
        formal_reason="If PRDE provided recommendations, operators could incorrectly "
                     "attribute decision outcomes to the system.",
        linked_invariant="I4"
    ),
    NegativeCapability(
        statement="Limits exist to maintain adversarial robustness.",
        category=CapabilityCategory.LIMIT_REASON,
        formal_reason="Feature expansion would create new attack surfaces. Fixed scope "
                     "enables comprehensive security testing.",
        linked_invariant="I1, I2, I3"
    ),
    NegativeCapability(
        statement="Limits exist to support regulatory clarity.",
        category=CapabilityCategory.LIMIT_REASON,
        formal_reason="Precisely bounded claims enable clearer regulatory evaluation. "
                     "Ambiguous scope would complicate compliance.",
        linked_invariant=None
    ),
]


class NegativeCapabilityRegistry:
    """
    Registry of all negative capabilities.
    
    Provides access to non-goals, non-capabilities, invalid uses,
    and limit reasons.
    """
    
    def __init__(self):
        """Initialize with all negative capabilities."""
        self._non_goals = NON_GOALS
        self._non_capabilities = NON_CAPABILITIES
        self._invalid_uses = INVALID_USES
        self._limit_reasons = LIMIT_REASONS
    
    def get_non_goals(self) -> List[NegativeCapability]:
        """Get all non-goals."""
        return list(self._non_goals)
    
    def get_non_capabilities(self) -> List[NegativeCapability]:
        """Get all non-capabilities."""
        return list(self._non_capabilities)
    
    def get_invalid_uses(self) -> List[NegativeCapability]:
        """Get all invalid uses."""
        return list(self._invalid_uses)
    
    def get_limit_reasons(self) -> List[NegativeCapability]:
        """Get all limit reasons."""
        return list(self._limit_reasons)
    
    def get_all(self) -> List[NegativeCapability]:
        """Get all negative capabilities."""
        return (
            self._non_goals + 
            self._non_capabilities + 
            self._invalid_uses + 
            self._limit_reasons
        )
    
    def get_by_category(
        self, 
        category: CapabilityCategory
    ) -> List[NegativeCapability]:
        """Get capabilities by category."""
        return [nc for nc in self.get_all() if nc.category == category]
    
    def get_by_invariant(self, invariant: str) -> List[NegativeCapability]:
        """Get capabilities linked to a specific invariant."""
        return [
            nc for nc in self.get_all() 
            if nc.linked_invariant and invariant in nc.linked_invariant
        ]
    
    def count_by_category(self) -> Dict[str, int]:
        """Count capabilities by category."""
        return {
            "non_goals": len(self._non_goals),
            "non_capabilities": len(self._non_capabilities),
            "invalid_uses": len(self._invalid_uses),
            "limit_reasons": len(self._limit_reasons),
            "total": len(self.get_all())
        }
    
    def validate_no_forward_looking(self) -> bool:
        """
        Verify no statements contain forward-looking language.
        
        Forward-looking phrases like "will be", "may in the future",
        "could expand" are forbidden.
        
        Returns:
            True if validation passes
        """
        forbidden_phrases = [
            "will be",
            "may become",
            "could be expanded",
            "future version",
            "planned",
            "roadmap",
            "upcoming",
            "next release",
            "we intend",
            "we plan",
        ]
        
        for nc in self.get_all():
            text = (nc.statement + " " + nc.formal_reason).lower()
            for phrase in forbidden_phrases:
                if phrase in text:
                    return False
        return True
    
    def validate_no_emotional_justification(self) -> bool:
        """
        Verify no statements use emotional language.
        
        Emotional phrases are forbidden because they weaken
        the formal grounding of limitations.
        
        Returns:
            True if validation passes
        """
        forbidden_phrases = [
            "unfortunately",
            "sadly",
            "we apologize",
            "sorry",
            "regret",
            "wish we could",
            "ideally",
        ]
        
        for nc in self.get_all():
            text = (nc.statement + " " + nc.formal_reason).lower()
            for phrase in forbidden_phrases:
                if phrase in text:
                    return False
        return True
    
    def validate_all(self) -> Dict[str, bool]:
        """
        Run all validations.
        
        Returns:
            Dictionary of validation results
        """
        return {
            "no_forward_looking": self.validate_no_forward_looking(),
            "no_emotional_justification": self.validate_no_emotional_justification(),
            "all_pass": (
                self.validate_no_forward_looking() and 
                self.validate_no_emotional_justification()
            )
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert registry to dictionary."""
        return {
            "non_goals": [nc.to_dict() for nc in self._non_goals],
            "non_capabilities": [nc.to_dict() for nc in self._non_capabilities],
            "invalid_uses": [nc.to_dict() for nc in self._invalid_uses],
            "limit_reasons": [nc.to_dict() for nc in self._limit_reasons],
            "counts": self.count_by_category(),
            "validation": self.validate_all()
        }


def get_negative_capabilities() -> Dict[str, Any]:
    """
    Get all negative capabilities as dictionary.
    
    Returns:
        Complete registry as dictionary
    """
    registry = NegativeCapabilityRegistry()
    return registry.to_dict()


def validate_negative_capabilities() -> Dict[str, bool]:
    """
    Validate all negative capability statements.
    
    Returns:
        Validation results
    """
    registry = NegativeCapabilityRegistry()
    return registry.validate_all()
