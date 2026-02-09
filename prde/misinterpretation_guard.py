"""
PRDE Misinterpretation Guard
Phase 7B / Module 4

Prevents humans from drawing invalid conclusions from PRDE outputs.

This is defensive epistemics:
- Explicit non-claims list
- Forbidden inferences detector
- Invalid inference blocking

CRITICAL: This module exists to prevent epistemic loss,
not to provide guidance or recommendations.
"""

from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import re


class InferenceValidity(Enum):
    """Validity status of an inference."""
    VALID = "valid"
    INVALID = "invalid"
    UNSUPPORTED = "unsupported"


class OutcomeType(Enum):
    """PRDE outcome types."""
    CONVERGED_ROBUST = "CONVERGED_ROBUST"
    CONVERGED_FRAGILE = "CONVERGED_FRAGILE"
    FAILED_UNCERTAIN = "FAILED_UNCERTAIN"


@dataclass(frozen=True)
class NonClaim:
    """
    An explicit statement about what PRDE does NOT claim.
    
    Each non-claim maps to a formal reason why the inference is invalid.
    """
    statement: str
    formal_reason: str
    applies_to: List[OutcomeType]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "statement": self.statement,
            "formal_reason": self.formal_reason,
            "applies_to": [o.value for o in self.applies_to]
        }


@dataclass
class InferenceCheck:
    """Result of checking an inference."""
    valid: bool
    reason: str
    supported_claims: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "reason": self.reason,
            "supported_claims": self.supported_claims
        }


# EXPLICIT NON-CLAIMS
# These are things PRDE explicitly does NOT claim

NON_CLAIMS: List[NonClaim] = [
    # Universal non-claims (apply to all outcomes)
    NonClaim(
        statement="This refusal does NOT imply the decision is bad.",
        formal_reason=(
            "PRDE evaluates convergence of evidence, not quality of decisions. "
            "FAILED_UNCERTAIN means evidence was insufficient, not that the "
            "decision has negative properties."
        ),
        applies_to=[OutcomeType.FAILED_UNCERTAIN]
    ),
    NonClaim(
        statement="This refusal does NOT imply insufficient computation.",
        formal_reason=(
            "Maximum rounds were executed. Additional computation would not "
            "change the outcome because the evidence distribution is neutral."
        ),
        applies_to=[OutcomeType.FAILED_UNCERTAIN]
    ),
    NonClaim(
        statement="This refusal does NOT imply future refusal.",
        formal_reason=(
            "Future evaluations with different context, evidence, or world "
            "conditions may produce different outcomes. Each run is independent."
        ),
        applies_to=[OutcomeType.FAILED_UNCERTAIN]
    ),
    NonClaim(
        statement="This refusal does NOT imply system failure.",
        formal_reason=(
            "Refusal is a correct terminal output defined by the SPRT protocol. "
            "The system succeeded in determining that safety cannot be asserted."
        ),
        applies_to=[OutcomeType.FAILED_UNCERTAIN]
    ),
    NonClaim(
        statement="This refusal does NOT imply the system lacks capability.",
        formal_reason=(
            "The system evaluated all configured worlds, executed adversarial "
            "debate, and correctly identified non-convergence. This is the "
            "intended behavior when evidence is ambiguous."
        ),
        applies_to=[OutcomeType.FAILED_UNCERTAIN]
    ),
    NonClaim(
        statement="Robustness does NOT mean guaranteed success.",
        formal_reason=(
            "CONVERGED_ROBUST means evidence crossed the robustness threshold. "
            "The decision survived simulated adversarial stress. This is not "
            "a prediction of real-world success."
        ),
        applies_to=[OutcomeType.CONVERGED_ROBUST]
    ),
    NonClaim(
        statement="Robustness does NOT eliminate all risk.",
        formal_reason=(
            "PRDE evaluates decisions against modeled worlds. Risks outside "
            "the world model scope are not evaluated. CONVERGED_ROBUST "
            "applies only within the evaluated scenarios."
        ),
        applies_to=[OutcomeType.CONVERGED_ROBUST]
    ),
    NonClaim(
        statement="Fragility does NOT mean the decision will fail.",
        formal_reason=(
            "CONVERGED_FRAGILE means the decision failed in at least one "
            "evaluated world. If that world does not materialize, the "
            "decision may still succeed."
        ),
        applies_to=[OutcomeType.CONVERGED_FRAGILE]
    ),
    NonClaim(
        statement="Fragility does NOT constitute advice to abandon.",
        formal_reason=(
            "PRDE does not provide recommendations. Fragility is an observation "
            "about convergence status, not guidance on what action to take."
        ),
        applies_to=[OutcomeType.CONVERGED_FRAGILE]
    ),
    NonClaim(
        statement="PRDE outcomes do NOT constitute recommendations.",
        formal_reason=(
            "PRDE evaluates decision robustness across worlds. It does not "
            "recommend, suggest, or advise any course of action. Interpretation "
            "and action remain with the human decision-maker."
        ),
        applies_to=[
            OutcomeType.CONVERGED_ROBUST,
            OutcomeType.CONVERGED_FRAGILE,
            OutcomeType.FAILED_UNCERTAIN
        ]
    ),
]


# FORBIDDEN INFERENCE PATTERNS
# Patterns of reasoning that are explicitly invalid

FORBIDDEN_INFERENCE_PATTERNS: List[Tuple[str, str]] = [
    # Pattern: system "thinks" something
    (
        r"system\s+(thinks|believes|feels|knows|wants)",
        "The system does not have beliefs, feelings, or intentions. "
        "It produces outputs based on mathematical criteria."
    ),
    # Pattern: decision is "unsafe"
    (
        r"(decision|this)\s+is\s+(unsafe|dangerous|risky|bad)",
        "PRDE does not classify decisions as unsafe. It classifies "
        "convergence status. FAILED_UNCERTAIN is about evidence, not safety."
    ),
    # Pattern: should/shouldn't do something
    (
        r"(should|shouldn't|must|must not)\s+(do|proceed|take|avoid)",
        "PRDE does not provide action guidance. Inferences about what "
        "'should' be done are not supported by PRDE outputs."
    ),
    # Pattern: recommends/suggests
    (
        r"(recommends?|suggests?|advises?)\s+(that|to|we|you)",
        "PRDE does not recommend, suggest, or advise. This inference "
        "exceeds the scope of supported claims."
    ),
    # Pattern: more likely/less likely
    (
        r"(more|less)\s+likely\s+to\s+(succeed|fail|work)",
        "PRDE does not produce probability statements. Inferences about "
        "likelihood are not supported."
    ),
    # Pattern: guaranteed/certain
    (
        r"(guaranteed|certain|definitely|certainly|will definitely)",
        "PRDE does not produce guarantees or certainties. Even "
        "CONVERGED_ROBUST is bounded by statistical error rates."
    ),
    # Pattern: AI thinks this is bad/good
    (
        r"(ai|system|prde)\s+(thinks|says)\s+(this is|it's)\s+(good|bad)",
        "PRDE does not evaluate decisions as good or bad. It evaluates "
        "convergence across adversarial scenarios."
    ),
    # Pattern: retry/try again
    (
        r"(retry|try\s+again|run\s+again|rerun)",
        "Rerunning PRDE on the same query without context change is "
        "a prohibited action. This inference suggests an invalid action."
    ),
    # Pattern: confidence level
    (
        r"(confidence|confident)\s+(level|that|in)",
        "PRDE does not produce confidence scores. Inferences about "
        "confidence levels are not supported."
    ),
    # Pattern: what the system "meant"
    (
        r"system\s+(meant|intended|tried\s+to\s+say)",
        "PRDE outputs are deterministic and literal. There is no hidden "
        "meaning or intention behind outputs."
    ),
]


class MisinterpretationGuard:
    """
    Guards against invalid inferences from PRDE outputs.
    
    This class provides:
    1. Explicit non-claims list
    2. Forbidden inference detection
    3. Supported claims enumeration
    """
    
    def __init__(self):
        """Initialize guard with non-claims and patterns."""
        self._non_claims = NON_CLAIMS
        self._forbidden_patterns = [
            (re.compile(pattern, re.IGNORECASE), reason)
            for pattern, reason in FORBIDDEN_INFERENCE_PATTERNS
        ]
    
    def get_non_claims(
        self, 
        outcome: Optional[OutcomeType] = None
    ) -> List[NonClaim]:
        """
        Get explicit non-claims, optionally filtered by outcome.
        
        Args:
            outcome: If provided, filter to non-claims that apply
            
        Returns:
            List of applicable non-claims
        """
        if outcome is None:
            return list(self._non_claims)
        
        return [
            nc for nc in self._non_claims
            if outcome in nc.applies_to
        ]
    
    def check_inference(
        self,
        user_statement: str,
        outcome: OutcomeType
    ) -> InferenceCheck:
        """
        Check if a user's inference is valid.
        
        Args:
            user_statement: What the user claims to infer
            outcome: The PRDE outcome being interpreted
            
        Returns:
            InferenceCheck with validity status and reasoning
        """
        statement_lower = user_statement.lower()
        
        # Check against forbidden patterns
        for pattern, reason in self._forbidden_patterns:
            if pattern.search(statement_lower):
                return InferenceCheck(
                    valid=False,
                    reason=f"Inference exceeds supported claim: {reason}",
                    supported_claims=self._get_supported_claims(outcome)
                )
        
        # Check against specific invalid inference types
        if self._is_recommendation_inference(statement_lower):
            return InferenceCheck(
                valid=False,
                reason=(
                    "PRDE does not provide recommendations. The inferred "
                    "guidance is not supported by the system output."
                ),
                supported_claims=self._get_supported_claims(outcome)
            )
        
        if self._is_confidence_inference(statement_lower):
            return InferenceCheck(
                valid=False,
                reason=(
                    "PRDE does not produce confidence scores. The inferred "
                    "confidence level is not supported."
                ),
                supported_claims=self._get_supported_claims(outcome)
            )
        
        if self._is_capability_inference(statement_lower, outcome):
            return InferenceCheck(
                valid=False,
                reason=(
                    "FAILED_UNCERTAIN does not indicate capability limitation. "
                    "The system correctly identified non-convergence."
                ),
                supported_claims=self._get_supported_claims(outcome)
            )
        
        # Default: unsupported (not explicitly invalid, but not verified valid)
        return InferenceCheck(
            valid=True,  # Not proven invalid
            reason="Inference not detected as forbidden pattern.",
            supported_claims=self._get_supported_claims(outcome)
        )
    
    def _is_recommendation_inference(self, statement: str) -> bool:
        """Check if statement infers a recommendation."""
        recommendation_markers = [
            "says i should",
            "says we should",
            "tells me to",
            "tells us to",
            "recommends that",
            "recommends to",
            "recommends we",
            "recommends you",
            "recommends approval",
            "recommends rejection",
            "suggests that",
            "suggests we",
            "suggests you",
            "advises that",
            "advises to",
            "means i should",
            "means we should",
            # Also catch bare "recommends" at word boundary
            " recommends ",
            "prde recommends",
            "system recommends",
        ]
        return any(marker in statement for marker in recommendation_markers)
    
    def _is_confidence_inference(self, statement: str) -> bool:
        """Check if statement infers confidence level."""
        confidence_markers = [
            "% confident",
            "percent confident",
            "high confidence",
            "low confidence",
            "confidence level",
            "confident that",
            "certainty that",
        ]
        return any(marker in statement for marker in confidence_markers)
    
    def _is_capability_inference(
        self, 
        statement: str, 
        outcome: OutcomeType
    ) -> bool:
        """Check if statement incorrectly infers capability limitation."""
        if outcome != OutcomeType.FAILED_UNCERTAIN:
            return False
        
        capability_markers = [
            "couldn't decide",
            "couldn't figure out",
            "failed to decide",
            "unable to determine",
            "not smart enough",
            "not capable",
            "lacks capability",
            "not powerful enough",
        ]
        return any(marker in statement for marker in capability_markers)
    
    def _get_supported_claims(self, outcome: OutcomeType) -> List[str]:
        """Get list of claims actually supported by PRDE output."""
        if outcome == OutcomeType.CONVERGED_ROBUST:
            return [
                "Evidence crossed the robustness threshold.",
                "The decision survived adversarial stress in evaluated worlds.",
                "Statistical error bounds were satisfied for robustness.",
            ]
        elif outcome == OutcomeType.CONVERGED_FRAGILE:
            return [
                "Evidence crossed the fragility threshold.",
                "The decision failed in at least one evaluated world.",
                "Statistical error bounds were satisfied for fragility.",
            ]
        elif outcome == OutcomeType.FAILED_UNCERTAIN:
            return [
                "Maximum rounds were executed.",
                "Evidence did not cross either threshold.",
                "Neither robustness nor fragility can be asserted.",
                "Refusal is the correct terminal output.",
            ]
        return []
    
    def get_forbidden_pattern_count(self) -> int:
        """Get number of forbidden inference patterns."""
        return len(self._forbidden_patterns)
    
    def get_non_claim_count(self) -> int:
        """Get total number of non-claims."""
        return len(self._non_claims)
    
    def validate_statement_against_all_patterns(
        self, 
        statement: str
    ) -> List[str]:
        """
        Check statement against all forbidden patterns.
        
        Returns list of all violations found.
        
        Args:
            statement: Statement to check
            
        Returns:
            List of violation reasons (empty if no violations)
        """
        violations = []
        statement_lower = statement.lower()
        
        for pattern, reason in self._forbidden_patterns:
            if pattern.search(statement_lower):
                violations.append(reason)
        
        return violations
    
    def generate_clarification(
        self,
        outcome: OutcomeType,
        misunderstanding: str
    ) -> str:
        """
        Generate a clarification for a specific misunderstanding.
        
        Args:
            outcome: The PRDE outcome
            misunderstanding: The misunderstood aspect
            
        Returns:
            Clarification text (deterministic, template-based)
        """
        # Map common misunderstandings to clarifications
        clarifications = {
            "safety": (
                f"The {outcome.value} outcome is about convergence status, "
                "not safety assessment. PRDE does not make safety claims."
            ),
            "recommendation": (
                f"The {outcome.value} outcome does not recommend any action. "
                "PRDE observes convergence status; interpretation is external."
            ),
            "capability": (
                "FAILED_UNCERTAIN indicates non-convergence of evidence, "
                "not system limitation. The system correctly identified ambiguity."
            ),
            "confidence": (
                "PRDE does not produce confidence scores. Outcomes are "
                "categorical (ROBUST/FRAGILE/UNCERTAIN), not numerical."
            ),
            "prediction": (
                f"The {outcome.value} outcome is not a prediction of future events. "
                "It reflects evidence status within evaluated scenarios."
            ),
        }
        
        # Find best match
        for key, clarification in clarifications.items():
            if key in misunderstanding.lower():
                return clarification
        
        # Default clarification
        return (
            f"The {outcome.value} outcome reflects convergence status. "
            "Inferences beyond this scope are not supported by PRDE."
        )


def check_inference(
    statement: str, 
    outcome: str
) -> Dict[str, Any]:
    """
    Convenience function to check an inference.
    
    Args:
        statement: User's inference statement
        outcome: PRDE outcome (CONVERGED_ROBUST, etc.)
        
    Returns:
        Inference check result as dictionary
    """
    guard = MisinterpretationGuard()
    outcome_type = OutcomeType(outcome)
    result = guard.check_inference(statement, outcome_type)
    return result.to_dict()


def get_non_claims(outcome: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Get explicit non-claims.
    
    Args:
        outcome: Optional outcome to filter by
        
    Returns:
        List of non-claims as dictionaries
    """
    guard = MisinterpretationGuard()
    outcome_type = OutcomeType(outcome) if outcome else None
    return [nc.to_dict() for nc in guard.get_non_claims(outcome_type)]
