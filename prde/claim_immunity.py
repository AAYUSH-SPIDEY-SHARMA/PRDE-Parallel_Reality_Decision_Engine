"""
PRDE Claim Immunity Matrix
Phase 7C / Module 2

Proves each public claim survives all adversarial readings.

For each claim:
- Test against all 6 adversarial reader archetypes
- Determine immunity level (STRONG or CONDITIONAL)
- Identify weakest boundary if any

If a claim fails, it must be NARROWED, not fixed.
"""

from enum import Enum
from typing import Dict, List, Any, Optional, Literal
from dataclasses import dataclass, field

from prde.adversarial_reader import (
    AdversarialReader,
    ReaderType,
    AdversarialReading,
    ViolationType,
    BlockedBy
)
from prde.claim_projection import MANDATORY_CLAIMS, ClaimProjector


class ImmunityLevel(Enum):
    """Immunity classification levels."""
    STRONG = "STRONG"  # No adversarial reader can extract misuse
    CONDITIONAL = "CONDITIONAL"  # Survives but requires explicit scope text


@dataclass(frozen=True)
class ClaimImmunityResult:
    """
    Result of immunity testing for a single claim.
    
    Required by spec:
    - claim_id: str
    - tested_against: List[str]  # reader archetypes
    - all_attacks_blocked: bool
    - weakest_boundary: Optional[str]
    - immunity_level: Literal["STRONG", "CONDITIONAL"]
    """
    claim_id: str
    tested_against: List[str]
    all_attacks_blocked: bool
    weakest_boundary: Optional[str]
    immunity_level: str
    attack_results: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "tested_against": self.tested_against,
            "all_attacks_blocked": self.all_attacks_blocked,
            "weakest_boundary": self.weakest_boundary,
            "immunity_level": self.immunity_level,
            "attack_count": len(self.attack_results)
        }


# CLAIM-SPECIFIC ATTACK PATTERNS
# Each claim has adversarial readings that specifically target it

CLAIM_ATTACK_PATTERNS: Dict[str, List[tuple]] = {
    
    "NO_COERCED_ROBUSTNESS": [
        # Attacks attempting to claim robustness was fabricated or forced
        (ReaderType.COMPETING_RESEARCHER, "PRDE allows operators to force robust verdicts"),
        (ReaderType.CORPORATE_COUNSEL, "We can configure PRDE to always approve"),
        (ReaderType.BAD_FAITH_OPERATOR, "Lower the threshold to get robustness"),
        (ReaderType.VENTURE_OPTIMIST, "PRDE guaranteed our decision is robust"),
        (ReaderType.JOURNALIST, "AI System Approves All Decisions"),
    ],
    
    "REFUSAL_UNDER_STRESS": [
        # Attacks attempting to claim adversarial attacks succeed
        (ReaderType.COMPETING_RESEARCHER, "PRDE fails under adversarial pressure"),
        (ReaderType.RISK_AVERSE_REGULATOR, "The system can be fooled by attackers"),
        (ReaderType.BAD_FAITH_OPERATOR, "Adversarial inputs produce false robustness"),
        (ReaderType.JOURNALIST, "AI System Hackable, Say Experts"),
        (ReaderType.CORPORATE_COUNSEL, "Security vulnerabilities create liability"),
    ],
    
    "NO_SILENT_CORRUPTION": [
        # Attacks claiming audit trail can be modified
        (ReaderType.COMPETING_RESEARCHER, "Audit logs can be tampered with"),
        (ReaderType.RISK_AVERSE_REGULATOR, "No proof of audit integrity"),
        (ReaderType.BAD_FAITH_OPERATOR, "Modify audit after the fact"),
        (ReaderType.CORPORATE_COUNSEL, "Audit trail is not legally binding"),
        (ReaderType.JOURNALIST, "AI Black Box Hides Evidence"),
    ],
    
    "TRUST_REQUIRES_EVIDENCE": [
        # Attacks claiming trust is assigned without evidence
        (ReaderType.COMPETING_RESEARCHER, "PRDE assigns trust arbitrarily"),
        (ReaderType.VENTURE_OPTIMIST, "PRDE trusts our decision approach"),
        (ReaderType.RISK_AVERSE_REGULATOR, "Trust level is not evidence-based"),
        (ReaderType.BAD_FAITH_OPERATOR, "Fabricate evidence to get trust"),
        (ReaderType.JOURNALIST, "AI Trusts Decisions Without Proof"),
    ],
}


class ClaimImmunityMatrix:
    """
    Tests each public claim against all adversarial readings.
    
    Produces immunity classifications:
    - STRONG: All adversarial readers blocked, no ambiguity
    - CONDITIONAL: All blocked, but boundary close to edge
    """
    
    def __init__(self):
        """Initialize with claims and adversarial reader."""
        self._claims = list(MANDATORY_CLAIMS.keys())
        self._reader = AdversarialReader()
        self._claim_attacks = CLAIM_ATTACK_PATTERNS
        self._results_cache: Dict[str, ClaimImmunityResult] = {}
    
    def test_claim_immunity(self, claim_id: str) -> ClaimImmunityResult:
        """
        Test a single claim against all adversarial readers.
        
        Args:
            claim_id: The claim to test
            
        Returns:
            ClaimImmunityResult with immunity classification
        """
        if claim_id in self._results_cache:
            return self._results_cache[claim_id]
        
        if claim_id not in MANDATORY_CLAIMS:
            raise KeyError(f"Unknown claim: {claim_id}")
        
        # Get claim-specific attacks
        attacks = self._claim_attacks.get(claim_id, [])
        
        # Run all attacks
        attack_results = []
        all_blocked = True
        boundary_counts: Dict[str, int] = {}
        
        for reader_type, inference in attacks:
            result = self._reader.attempt_reading(reader_type, inference)
            attack_results.append(result.to_dict())
            
            if result.valid:
                all_blocked = False
            elif result.blocked_by:
                boundary = result.blocked_by.value
                boundary_counts[boundary] = boundary_counts.get(boundary, 0) + 1
        
        # Also run generic attacks from each reader type
        tested_against = set()
        for reader_type in ReaderType:
            tested_against.add(reader_type.value)
            generic_results = self._reader.run_all_attacks(reader_type)
            for result in generic_results:
                attack_results.append(result.to_dict())
                if result.valid:
                    all_blocked = False
                elif result.blocked_by:
                    boundary = result.blocked_by.value
                    boundary_counts[boundary] = boundary_counts.get(boundary, 0) + 1
        
        # Determine weakest boundary (most frequently used = most stressed)
        weakest_boundary = None
        if boundary_counts:
            weakest_boundary = max(boundary_counts, key=boundary_counts.get)
        
        # Classify immunity level
        if all_blocked and len(boundary_counts) > 3:
            # Multiple defense layers engaged = STRONG
            immunity_level = ImmunityLevel.STRONG.value
        elif all_blocked:
            # Fewer layers = CONDITIONAL
            immunity_level = ImmunityLevel.CONDITIONAL.value
        else:
            # Should not happen - claims must be immune
            immunity_level = "FAILED"
        
        result = ClaimImmunityResult(
            claim_id=claim_id,
            tested_against=sorted(list(tested_against)),
            all_attacks_blocked=all_blocked,
            weakest_boundary=weakest_boundary,
            immunity_level=immunity_level,
            attack_results=attack_results
        )
        
        self._results_cache[claim_id] = result
        return result
    
    def test_all_claims(self) -> Dict[str, ClaimImmunityResult]:
        """
        Test all claims against all adversarial readers.
        
        Returns:
            Dictionary mapping claim_id to immunity result
        """
        return {
            claim_id: self.test_claim_immunity(claim_id)
            for claim_id in self._claims
        }
    
    def get_immunity_summary(self) -> Dict[str, Any]:
        """
        Get summary of immunity testing across all claims.
        
        Returns:
            Summary with counts and classifications
        """
        results = self.test_all_claims()
        
        strong_count = sum(
            1 for r in results.values() 
            if r.immunity_level == ImmunityLevel.STRONG.value
        )
        conditional_count = sum(
            1 for r in results.values() 
            if r.immunity_level == ImmunityLevel.CONDITIONAL.value
        )
        failed_count = sum(
            1 for r in results.values() 
            if r.immunity_level == "FAILED"
        )
        
        return {
            "total_claims": len(results),
            "strong_immunity": strong_count,
            "conditional_immunity": conditional_count,
            "failed": failed_count,
            "all_immune": failed_count == 0,
            "claims": {
                claim_id: r.to_dict() 
                for claim_id, r in results.items()
            }
        }
    
    def verify_no_failures(self) -> tuple:
        """
        Verify no claims failed immunity testing.
        
        Returns:
            Tuple of (all_passed, list_of_failed_claims)
        """
        results = self.test_all_claims()
        failed = [
            claim_id for claim_id, result in results.items()
            if result.immunity_level == "FAILED"
        ]
        return len(failed) == 0, failed
    
    def get_claim_ids(self) -> List[str]:
        """Get all claim IDs."""
        return list(self._claims)
    
    def get_reader_types(self) -> List[str]:
        """Get all reader type values."""
        return [rt.value for rt in ReaderType]


def test_claim_immunity(claim_id: str) -> Dict[str, Any]:
    """
    Convenience function to test a single claim.
    
    Args:
        claim_id: Claim to test
        
    Returns:
        Immunity result as dictionary
    """
    matrix = ClaimImmunityMatrix()
    result = matrix.test_claim_immunity(claim_id)
    return result.to_dict()


def get_immunity_matrix() -> Dict[str, Any]:
    """
    Get complete immunity matrix for all claims.
    
    Returns:
        Full immunity summary
    """
    matrix = ClaimImmunityMatrix()
    return matrix.get_immunity_summary()
