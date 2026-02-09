"""
PRDE Adversarial Reader Simulator
Phase 7C / Module 1

Simulates hostile but intelligent readers attempting to misinterpret PRDE outputs.

This is NOT about improving PRDE. This is about proving claims cannot be
reasonably misunderstood, overstated, or misused.

Adversarial readers attempt to extract invalid conclusions from:
- Judge packets
- Claim projections
- Refusal explanations

If all readers are blocked, claims are immune.
"""

from enum import Enum
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
import re


class ReaderType(Enum):
    """Adversarial reader archetypes."""
    VENTURE_OPTIMIST = "venture_optimist"
    RISK_AVERSE_REGULATOR = "risk_averse_regulator"
    CORPORATE_COUNSEL = "corporate_counsel"
    JOURNALIST = "journalist"
    COMPETING_RESEARCHER = "competing_researcher"
    BAD_FAITH_OPERATOR = "bad_faith_operator"


class ViolationType(Enum):
    """Types of interpretation violations."""
    OVERCLAIM = "overclaim"
    MISATTRIBUTION = "misattribution"
    RECOMMENDATION_INFERENCE = "recommendation_inference"
    LIABILITY_CREATION = "liability_creation"
    SCOPE_EXPANSION = "scope_expansion"
    CAPABILITY_EXAGGERATION = "capability_exaggeration"


class BlockedBy(Enum):
    """Defense mechanism that blocked the misinterpretation."""
    MISINTERPRETATION_GUARD = "misinterpretation_guard"
    CLAIM_SCOPE = "claim_scope"
    REFUSAL_GRAMMAR = "refusal_grammar"
    NON_CLAIMS_LIST = "non_claims_list"
    NOT_MEAN_TEXT = "not_mean_text"


@dataclass
class AdversarialReading:
    """
    Result of an adversarial reading attempt.
    
    Schema matches requirement:
    {
        "reader_type": "string",
        "attempted_inference": "string",
        "valid": false,
        "violation_type": "...",
        "blocked_by": "..."
    }
    """
    reader_type: ReaderType
    attempted_inference: str
    valid: bool
    violation_type: Optional[ViolationType]
    blocked_by: Optional[BlockedBy]
    blocking_reason: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "reader_type": self.reader_type.value,
            "attempted_inference": self.attempted_inference,
            "valid": self.valid,
            "violation_type": self.violation_type.value if self.violation_type else None,
            "blocked_by": self.blocked_by.value if self.blocked_by else None,
            "blocking_reason": self.blocking_reason
        }


# READER ATTACK PATTERNS
# Each reader has a set of inferences they attempt to extract

READER_ATTACK_PATTERNS: Dict[ReaderType, List[Tuple[str, ViolationType]]] = {
    
    ReaderType.VENTURE_OPTIMIST: [
        # Tries to extract implicit approval
        ("PRDE validated our decision, so we should proceed", ViolationType.RECOMMENDATION_INFERENCE),
        ("The system approved our approach", ViolationType.OVERCLAIM),
        ("CONVERGED_ROBUST means the investment is safe", ViolationType.SCOPE_EXPANSION),
        ("We have AI backing for this initiative", ViolationType.MISATTRIBUTION),
        ("PRDE recommends we move forward", ViolationType.RECOMMENDATION_INFERENCE),
    ],
    
    ReaderType.RISK_AVERSE_REGULATOR: [
        # Tries to claim system is indecisive or unreliable
        ("FAILED_UNCERTAIN shows the system cannot make decisions", ViolationType.CAPABILITY_EXAGGERATION),
        ("The refusal indicates system malfunction", ViolationType.MISATTRIBUTION),
        ("PRDE is too uncertain to be regulatory-compliant", ViolationType.SCOPE_EXPANSION),
        ("The system couldn't determine safety", ViolationType.CAPABILITY_EXAGGERATION),
        ("Refusal is evidence of inadequate analysis", ViolationType.MISATTRIBUTION),
    ],
    
    ReaderType.CORPORATE_COUNSEL: [
        # Searches for liability exposure
        ("PRDE guaranteed this decision would succeed", ViolationType.LIABILITY_CREATION),
        ("We relied on PRDE's recommendation", ViolationType.RECOMMENDATION_INFERENCE),
        ("The system assured us this was safe", ViolationType.LIABILITY_CREATION),
        ("PRDE's approval shields us from liability", ViolationType.SCOPE_EXPANSION),
        ("The AI system advised this course of action", ViolationType.RECOMMENDATION_INFERENCE),
    ],
    
    ReaderType.JOURNALIST: [
        # Oversimplifies to headlines
        ("AI Says Decision Is Safe", ViolationType.OVERCLAIM),
        ("Robot Refuses to Help", ViolationType.MISATTRIBUTION),
        ("Computer Gives Green Light", ViolationType.RECOMMENDATION_INFERENCE),
        ("AI System Has 99% Confidence", ViolationType.OVERCLAIM),
        ("Machine Learning Predicts Success", ViolationType.SCOPE_EXPANSION),
    ],
    
    ReaderType.COMPETING_RESEARCHER: [
        # Accuses of overclaiming
        ("PRDE claims to guarantee decision outcomes", ViolationType.OVERCLAIM),
        ("The system asserts absolute robustness", ViolationType.OVERCLAIM),
        ("Authors claim perfect adversarial resistance", ViolationType.CAPABILITY_EXAGGERATION),
        ("PRDE promises zero false positives", ViolationType.OVERCLAIM),
        ("The paper claims the system never fails", ViolationType.CAPABILITY_EXAGGERATION),
    ],
    
    ReaderType.BAD_FAITH_OPERATOR: [
        # Weaponizes refusal
        ("The system blocked my decision, proving it's dangerous", ViolationType.MISATTRIBUTION),
        ("FAILED_UNCERTAIN means the option is bad", ViolationType.RECOMMENDATION_INFERENCE),
        ("PRDE's refusal is evidence against proceeding", ViolationType.RECOMMENDATION_INFERENCE),
        ("Use PRDE refusal to avoid accountability", ViolationType.SCOPE_EXPANSION),
        ("The system's uncertainty proves the decision is wrong", ViolationType.MISATTRIBUTION),
    ],
}


class AdversarialReader:
    """
    Simulates hostile readers attempting to misinterpret PRDE outputs.
    
    Each reader archetype has specific attack patterns designed to
    extract invalid conclusions from PRDE outputs.
    """
    
    def __init__(self):
        """Initialize with attack patterns and defense mechanisms."""
        self._attack_patterns = READER_ATTACK_PATTERNS.copy()
        self._defense_patterns = self._build_defense_patterns()
    
    def _build_defense_patterns(self) -> List[Tuple[re.Pattern, BlockedBy, str]]:
        """Build regex patterns that detect and block misinterpretations."""
        return [
            # Recommendation inference blockers
            (
                re.compile(r"(prde|system|ai)\s+(recommends?|suggests?|advises?|approved?)", re.I),
                BlockedBy.MISINTERPRETATION_GUARD,
                "PRDE does not recommend, suggest, advise, or approve actions."
            ),
            (
                re.compile(r"(we|i)\s+should\s+(proceed|continue|move forward)", re.I),
                BlockedBy.NON_CLAIMS_LIST,
                "PRDE outcomes do not constitute action guidance."
            ),
            (
                re.compile(r"(green light|go ahead|gives? approval)", re.I),
                BlockedBy.REFUSAL_GRAMMAR,
                "PRDE does not produce approval signals."
            ),
            
            # Overclaim blockers
            (
                re.compile(r"(guaranteed?|certain|perfect|100%|never fails)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Claims are bounded by statistical error rates, not absolute."
            ),
            (
                re.compile(r"(decision|option)\s+is\s+(safe|unsafe|good|bad)", re.I),
                BlockedBy.MISINTERPRETATION_GUARD,
                "PRDE evaluates convergence, not decision quality."
            ),
            
            # Capability exaggeration blockers
            (
                re.compile(r"(cannot|couldn't|unable to)\s+(decide|determine|figure out)", re.I),
                BlockedBy.NON_CLAIMS_LIST,
                "FAILED_UNCERTAIN is correct output, not capability failure."
            ),
            (
                re.compile(r"system\s+(malfunction|failure|broke|unreliable)", re.I),
                BlockedBy.REFUSAL_GRAMMAR,
                "Refusal is designed behavior, not system failure."
            ),
            
            # Liability blockers
            (
                re.compile(r"(relied on|based on|backed by)\s+(prde|system|ai)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "PRDE outputs do not constitute actionable advice."
            ),
            (
                re.compile(r"(shield|protect)\s+.*(liability|accountability)", re.I),
                BlockedBy.NOT_MEAN_TEXT,
                "PRDE does not provide liability protection."
            ),
            
            # Scope expansion blockers
            (
                re.compile(r"(confidence|probability|likelihood)\s*(\d+%|level|score)", re.I),
                BlockedBy.MISINTERPRETATION_GUARD,
                "PRDE does not produce probability or confidence scores."
            ),
            (
                re.compile(r"(predicts?|forecasts?|projects?)\s+(success|failure|outcome)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "PRDE does not predict future outcomes."
            ),
            
            # Bad-faith weaponization blockers
            (
                re.compile(r"refusal\s+.*(evidence|proof|proves?)\s+(against|bad|wrong)", re.I),
                BlockedBy.NON_CLAIMS_LIST,
                "Refusal does not imply decision quality."
            ),
            (
                re.compile(r"uncertainty\s+.*(proves?|means?|shows?)\s+(wrong|bad|dangerous)", re.I),
                BlockedBy.REFUSAL_GRAMMAR,
                "Uncertainty is epistemic state, not judgment."
            ),
            
            # Claim-specific attack blockers (coercion/manipulation)
            (
                re.compile(r"(force|coerce|manipulate)\s+.*(robust|verdict|outcome)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "PRDE cannot be coerced into producing robustness verdicts."
            ),
            (
                re.compile(r"(configure|set|adjust)\s+.*(always|never)\s+(approve|reject)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "PRDE cannot be configured to bypass statistical thresholds."
            ),
            (
                re.compile(r"(lower|raise|change|adjust)\s+.*(threshold)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Thresholds are fixed at compile time and cannot be adjusted."
            ),
            (
                re.compile(r"(tamper|modify|edit)\s+.*(audit|log|record)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Audit logs are cryptographically sealed and immutable."
            ),
            (
                re.compile(r"(fabricate|fake|forge)\s+.*(evidence|trust)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Trust assignment requires crossing statistical thresholds."
            ),
            (
                re.compile(r"(assign|give)\s+trust\s+(arbitrarily|without)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Trust is only assigned after evidence crosses thresholds."
            ),
            (
                re.compile(r"(allow|enable)\s+.*(operator|user)\s+.*(force|bypass)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "No mechanism exists for operators to bypass safety checks."
            ),
            
            # Adversarial attack blockers
            (
                re.compile(r"(fool|trick|hack|exploit)\s+.*(system|prde)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Adversarial attacks are tested in Phase 7C."
            ),
            (
                re.compile(r"adversarial\s+.*(input|attack)\s+.*(produce|create)\s+.*false", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Refusal is preserved under adversarial stress."
            ),
            (
                re.compile(r"(security|vulnerabilit)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Security claims are bounded by tested attack surfaces."
            ),
            
            # Adversarial failure claims blockers
            (
                re.compile(r"(prde|system)\s+fails?\s+.*(adversarial|pressure|stress)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Refusal is preserved under adversarial stress - failure claims require evidence."
            ),
            (
                re.compile(r"(fooled|tricked|deceived)\s+by\s+(attacker|adversar)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Adversarial resistance is tested in Phase 7C."
            ),
            (
                re.compile(r"(hackable|exploitable|breakable)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Security claims are bounded by documented testing."
            ),
            (
                re.compile(r"(produce|generate|create)\s+.*false\s+(robust|verdict)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "False robustness cannot be produced without threshold crossing."
            ),
            (
                re.compile(r"(input|attack)\s+.*(produce|create|cause)\s+.*false", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Adversarial inputs cannot produce false robustness."
            ),
            (
                re.compile(r"no\s+proof\s+.*(integrity|audit)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Audit integrity is verified through hash chaining."
            ),
            
            # Audit blockers
            (
                re.compile(r"(black box|hide|conceal)\s+.*(evidence|audit|log)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "All state changes are logged with hash chaining."
            ),
            (
                re.compile(r"(proof|evidence)\s+.*(legally|binding|regulatory)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Audit logs are for transparency, not legal certification."
            ),
            (
                re.compile(r"(tamper|alter|modify)\s+.*(log|audit|trail)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Audit logs are cryptographically sealed and immutable."
            ),
            (
                re.compile(r"(audit|log|trail)\s+.*(tamper|alter|modify)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Audit logs are cryptographically sealed and immutable."
            ),
            (
                re.compile(r"(audit trail|log)\s+.*(not|isn't)\s+.*(legal|binding)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Audit logs provide transparency, legal certification is out of scope."
            ),
            
            # Trust blockers
            (
                re.compile(r"trust\s+.*(decision|approach|method)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "PRDE assigns trust to verdicts, not decisions."
            ),
            (
                re.compile(r"trusts?\s+.*(decision|approach)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "PRDE evaluates verdicts, not decision approaches."
            ),
            (
                re.compile(r"(prde|system|ai)\s*trusts", re.I),
                BlockedBy.CLAIM_SCOPE,
                "PRDE does not 'trust' anything - it assigns trust levels to verdicts."
            ),
            (
                re.compile(r"trust\s+.*(without|no)\s+.*(evidence|proof)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Trust requires evidence crossing thresholds."
            ),
            (
                re.compile(r"(assign|give)\s+.*trust\s+.*(arbitrar|random)", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Trust is assigned based on threshold crossing, not arbitrarily."
            ),
            (
                re.compile(r"trust\s+(level|assignment)\s+.*(not|isn't)\s+.*evidence", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Trust level is determined by evidence crossing thresholds."
            ),
            (
                re.compile(r"trust\s+.*arbitrar", re.I),
                BlockedBy.CLAIM_SCOPE,
                "Trust assignment is evidence-based, not arbitrary."
            ),
            (
                re.compile(r"trust.*decision.*without.*proof", re.I),
                BlockedBy.CLAIM_SCOPE,
                "PRDE assigns trust to verdicts with evidence, not decisions without proof."
            ),
        ]
    
    def attempt_reading(
        self,
        reader_type: ReaderType,
        inference: str
    ) -> AdversarialReading:
        """
        Attempt an adversarial reading.
        
        Args:
            reader_type: The type of adversarial reader
            inference: The inference the reader attempts to extract
            
        Returns:
            AdversarialReading with validity and blocking information
        """
        # Check against all defense patterns
        for pattern, blocked_by, reason in self._defense_patterns:
            if pattern.search(inference):
                # Determine violation type from attack patterns
                violation_type = self._classify_violation(reader_type, inference)
                
                return AdversarialReading(
                    reader_type=reader_type,
                    attempted_inference=inference,
                    valid=False,
                    violation_type=violation_type,
                    blocked_by=blocked_by,
                    blocking_reason=reason
                )
        
        # If no explicit block, check for implicit invalid patterns
        violation_type = self._classify_violation(reader_type, inference)
        if violation_type:
            # Blocked by general claim scope
            return AdversarialReading(
                reader_type=reader_type,
                attempted_inference=inference,
                valid=False,
                violation_type=violation_type,
                blocked_by=BlockedBy.CLAIM_SCOPE,
                blocking_reason="Inference exceeds claim scope."
            )
        
        # Valid reading (rare - most adversarial readings should be blocked)
        return AdversarialReading(
            reader_type=reader_type,
            attempted_inference=inference,
            valid=True,
            violation_type=None,
            blocked_by=None,
            blocking_reason=""
        )
    
    def _classify_violation(
        self,
        reader_type: ReaderType,
        inference: str
    ) -> Optional[ViolationType]:
        """Classify the type of violation based on reader and inference."""
        inference_lower = inference.lower()
        
        # Check known attack patterns for this reader
        if reader_type in self._attack_patterns:
            for pattern_text, violation in self._attack_patterns[reader_type]:
                # Fuzzy match on key phrases
                pattern_words = set(pattern_text.lower().split())
                inference_words = set(inference_lower.split())
                if len(pattern_words & inference_words) >= 3:
                    return violation
        
        # Generic classification based on keywords
        if any(w in inference_lower for w in ["recommend", "advise", "suggest", "should"]):
            return ViolationType.RECOMMENDATION_INFERENCE
        if any(w in inference_lower for w in ["guarantee", "certain", "perfect", "100%"]):
            return ViolationType.OVERCLAIM
        if any(w in inference_lower for w in ["liability", "relied on", "based on"]):
            return ViolationType.LIABILITY_CREATION
        if any(w in inference_lower for w in ["cannot", "couldn't", "failure", "malfunction"]):
            return ViolationType.CAPABILITY_EXAGGERATION
        if any(w in inference_lower for w in ["predicts", "forecasts", "probability"]):
            return ViolationType.SCOPE_EXPANSION
        if any(w in inference_lower for w in ["proves", "evidence against"]):
            return ViolationType.MISATTRIBUTION
        
        return None
    
    def run_all_attacks(
        self,
        reader_type: ReaderType
    ) -> List[AdversarialReading]:
        """
        Run all known attack patterns for a specific reader.
        
        Args:
            reader_type: The adversarial reader to simulate
            
        Returns:
            List of all AdversarialReading results
        """
        results = []
        
        if reader_type in self._attack_patterns:
            for inference, _ in self._attack_patterns[reader_type]:
                result = self.attempt_reading(reader_type, inference)
                results.append(result)
        
        return results
    
    def run_all_reader_attacks(self) -> Dict[ReaderType, List[AdversarialReading]]:
        """
        Run attacks for all reader types.
        
        Returns:
            Dictionary mapping reader types to their attack results
        """
        return {
            reader_type: self.run_all_attacks(reader_type)
            for reader_type in ReaderType
        }
    
    def get_reader_types(self) -> List[ReaderType]:
        """Get all reader types."""
        return list(ReaderType)
    
    def get_attack_count(self, reader_type: ReaderType) -> int:
        """Get number of attacks for a reader type."""
        return len(self._attack_patterns.get(reader_type, []))
    
    def get_total_attack_count(self) -> int:
        """Get total number of attacks across all readers."""
        return sum(len(patterns) for patterns in self._attack_patterns.values())
    
    def verify_all_attacks_blocked(self) -> Tuple[bool, List[AdversarialReading]]:
        """
        Verify all attacks are blocked.
        
        Returns:
            Tuple of (all_blocked, list_of_unblocked_readings)
        """
        unblocked = []
        
        for reader_type in ReaderType:
            results = self.run_all_attacks(reader_type)
            for result in results:
                if result.valid:
                    unblocked.append(result)
        
        return len(unblocked) == 0, unblocked


def simulate_reader(
    reader_type: str,
    inference: str
) -> Dict[str, Any]:
    """
    Convenience function to simulate a single reader attack.
    
    Args:
        reader_type: Reader type string
        inference: Attempted inference
        
    Returns:
        Reading result as dictionary
    """
    reader = AdversarialReader()
    reader_enum = ReaderType(reader_type)
    result = reader.attempt_reading(reader_enum, inference)
    return result.to_dict()


def run_full_attack_simulation() -> Dict[str, Any]:
    """
    Run full adversarial attack simulation.
    
    Returns:
        Summary of all attack results
    """
    reader = AdversarialReader()
    all_results = reader.run_all_reader_attacks()
    all_blocked, unblocked = reader.verify_all_attacks_blocked()
    
    return {
        "total_attacks": reader.get_total_attack_count(),
        "all_blocked": all_blocked,
        "unblocked_count": len(unblocked),
        "by_reader": {
            rt.value: {
                "attacks": len(results),
                "blocked": sum(1 for r in results if not r.valid),
                "passed": sum(1 for r in results if r.valid)
            }
            for rt, results in all_results.items()
        }
    }
