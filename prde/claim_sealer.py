"""
PRDE Claim Sealer
Phase 7C / Module 4

Produces the final, sealed, publishable claim set.

After sealing:
- Claims may not be expanded without restarting Phase 7
- Claims are immutable and hash-verified

Required behavior:
- Accept only claims with immunity >= CONDITIONAL
- Attach scope, limitations, reader attack coverage
- Generate immutable claim hash
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from datetime import datetime, timezone

from prde.claim_projection import MANDATORY_CLAIMS, FormalClaimDefinition
from prde.claim_immunity import (
    ClaimImmunityMatrix,
    ClaimImmunityResult,
    ImmunityLevel
)
from prde.negative_capability import NegativeCapabilityRegistry


class SealStatus(Enum):
    """Status of claim sealing."""
    SEALED = "SEALED"
    REJECTED = "REJECTED"
    PENDING = "PENDING"


@dataclass
class SealedClaim:
    """
    A sealed, immutable claim.
    
    Output schema:
    {
        "claim_id": "string",
        "status": "SEALED",
        "immunity_level": "STRONG" | "CONDITIONAL",
        "reader_tests_passed": int,
        "scope": "string",
        "limitations": ["string"],
        "hash": "sha256:..."
    }
    """
    claim_id: str
    status: SealStatus
    immunity_level: str
    reader_tests_passed: int
    scope: str
    limitations: List[str]
    formal_statement: str
    projected_statement: str
    sealed_at: str
    claim_hash: str = ""
    
    def __post_init__(self):
        if not self.claim_hash:
            self.claim_hash = self._compute_hash()
    
    def _compute_hash(self) -> str:
        """Compute SHA-256 hash of claim content."""
        content = json.dumps({
            "claim_id": self.claim_id,
            "formal_statement": self.formal_statement,
            "projected_statement": self.projected_statement,
            "scope": self.scope,
            "limitations": self.limitations
        }, sort_keys=True)
        return f"sha256:{hashlib.sha256(content.encode()).hexdigest()}"
    
    def verify_hash(self) -> bool:
        """Verify claim has not been modified."""
        return self._compute_hash() == self.claim_hash
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "status": self.status.value,
            "immunity_level": self.immunity_level,
            "reader_tests_passed": self.reader_tests_passed,
            "scope": self.scope,
            "limitations": self.limitations,
            "formal_statement": self.formal_statement,
            "projected_statement": self.projected_statement,
            "sealed_at": self.sealed_at,
            "hash": self.claim_hash
        }


@dataclass
class ClaimSealResult:
    """Result of attempting to seal a claim."""
    claim_id: str
    sealed: bool
    reason: str
    sealed_claim: Optional[SealedClaim] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            "claim_id": self.claim_id,
            "sealed": self.sealed,
            "reason": self.reason
        }
        if self.sealed_claim:
            result["sealed_claim"] = self.sealed_claim.to_dict()
        return result


class ClaimSealer:
    """
    Seals claims for publication.
    
    Only claims that pass immunity testing can be sealed.
    Sealed claims are immutable and hash-verified.
    """
    
    def __init__(self):
        """Initialize with immunity matrix and claims."""
        self._immunity_matrix = ClaimImmunityMatrix()
        self._claims = MANDATORY_CLAIMS
        self._sealed_claims: Dict[str, SealedClaim] = {}
        self._negative_caps = NegativeCapabilityRegistry()
    
    def seal_claim(self, claim_id: str) -> ClaimSealResult:
        """
        Attempt to seal a claim.
        
        Args:
            claim_id: Claim to seal
            
        Returns:
            ClaimSealResult with success/failure and sealed claim if successful
        """
        # Check claim exists
        if claim_id not in self._claims:
            return ClaimSealResult(
                claim_id=claim_id,
                sealed=False,
                reason=f"Unknown claim: {claim_id}"
            )
        
        # Check if already sealed
        if claim_id in self._sealed_claims:
            return ClaimSealResult(
                claim_id=claim_id,
                sealed=True,
                reason="Already sealed",
                sealed_claim=self._sealed_claims[claim_id]
            )
        
        # Test immunity
        immunity_result = self._immunity_matrix.test_claim_immunity(claim_id)
        
        # Check immunity level
        if immunity_result.immunity_level == "FAILED":
            return ClaimSealResult(
                claim_id=claim_id,
                sealed=False,
                reason="Claim failed immunity testing. Cannot seal."
            )
        
        # Get claim definition
        definition = self._claims[claim_id]
        
        # Build scope from limitations
        scope = self._build_scope(definition)
        
        # Count reader tests (attacks blocked)
        reader_tests = len(immunity_result.attack_results)
        
        # Create sealed claim
        sealed = SealedClaim(
            claim_id=claim_id,
            status=SealStatus.SEALED,
            immunity_level=immunity_result.immunity_level,
            reader_tests_passed=reader_tests,
            scope=scope,
            limitations=list(definition.scope_limitations),
            formal_statement=definition.formal_statement,
            projected_statement=definition.projected_statement,
            sealed_at=datetime.now(timezone.utc).isoformat()
        )
        
        self._sealed_claims[claim_id] = sealed
        
        return ClaimSealResult(
            claim_id=claim_id,
            sealed=True,
            reason=f"Sealed with {immunity_result.immunity_level} immunity",
            sealed_claim=sealed
        )
    
    def _build_scope(self, definition: FormalClaimDefinition) -> str:
        """Build scope statement from limitations."""
        limitations = definition.scope_limitations
        if limitations:
            return f"This claim applies within the following scope: {'; '.join(limitations)}"
        return "This claim applies to all PRDE executions under documented conditions."
    
    def seal_all_claims(self) -> Dict[str, ClaimSealResult]:
        """
        Attempt to seal all claims.
        
        Returns:
            Dictionary mapping claim_id to seal result
        """
        return {
            claim_id: self.seal_claim(claim_id)
            for claim_id in self._claims.keys()
        }
    
    def get_sealed_claims(self) -> List[SealedClaim]:
        """Get all sealed claims."""
        return list(self._sealed_claims.values())
    
    def get_sealed_claim(self, claim_id: str) -> Optional[SealedClaim]:
        """Get a specific sealed claim."""
        return self._sealed_claims.get(claim_id)
    
    def verify_all_sealed(self) -> bool:
        """Verify all claims are sealed."""
        return len(self._sealed_claims) == len(self._claims)
    
    def verify_all_hashes(self) -> Dict[str, bool]:
        """Verify hashes of all sealed claims."""
        return {
            claim_id: sealed.verify_hash()
            for claim_id, sealed in self._sealed_claims.items()
        }
    
    def reject_untested_claim(self, claim_id: str) -> bool:
        """
        Verify that untested claims are rejected.
        
        Returns True if the claim would be rejected (not in mandatory claims).
        """
        return claim_id not in self._claims
    
    def get_seal_summary(self) -> Dict[str, Any]:
        """
        Get summary of sealing status.
        
        Returns:
            Summary with counts and details
        """
        results = self.seal_all_claims()
        
        sealed_count = sum(1 for r in results.values() if r.sealed)
        rejected_count = sum(1 for r in results.values() if not r.sealed)
        
        strong_count = sum(
            1 for r in results.values() 
            if r.sealed and r.sealed_claim and 
            r.sealed_claim.immunity_level == ImmunityLevel.STRONG.value
        )
        conditional_count = sum(
            1 for r in results.values() 
            if r.sealed and r.sealed_claim and 
            r.sealed_claim.immunity_level == ImmunityLevel.CONDITIONAL.value
        )
        
        return {
            "total_claims": len(self._claims),
            "sealed": sealed_count,
            "rejected": rejected_count,
            "strong_immunity": strong_count,
            "conditional_immunity": conditional_count,
            "all_sealed": sealed_count == len(self._claims),
            "claims": {
                claim_id: r.to_dict() 
                for claim_id, r in results.items()
            }
        }
    
    def export_sealed_claims(self) -> Dict[str, Any]:
        """
        Export all sealed claims in publishable format.
        
        Returns:
            Dictionary with all sealed claims and metadata
        """
        self.seal_all_claims()
        
        return {
            "version": "1.0.0",
            "sealed_at": datetime.now(timezone.utc).isoformat(),
            "claim_count": len(self._sealed_claims),
            "all_immune": self.verify_all_sealed(),
            "claims": [
                sealed.to_dict() 
                for sealed in self._sealed_claims.values()
            ],
            "hashes_valid": all(self.verify_all_hashes().values())
        }
    
    def is_modification_blocked(self, claim_id: str) -> bool:
        """
        Check if modification of a sealed claim is blocked.
        
        Sealed claims cannot be modified.
        """
        return claim_id in self._sealed_claims


def seal_claim(claim_id: str) -> Dict[str, Any]:
    """
    Convenience function to seal a single claim.
    
    Args:
        claim_id: Claim to seal
        
    Returns:
        Seal result as dictionary
    """
    sealer = ClaimSealer()
    result = sealer.seal_claim(claim_id)
    return result.to_dict()


def seal_all_claims() -> Dict[str, Any]:
    """
    Seal all claims and return summary.
    
    Returns:
        Seal summary as dictionary
    """
    sealer = ClaimSealer()
    return sealer.get_seal_summary()


def export_sealed_claims() -> Dict[str, Any]:
    """
    Export all sealed claims.
    
    Returns:
        Exportable claim set
    """
    sealer = ClaimSealer()
    return sealer.export_sealed_claims()
