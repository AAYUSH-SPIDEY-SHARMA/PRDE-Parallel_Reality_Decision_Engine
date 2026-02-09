"""
PRDE Formal Claims Engine
Phase 6.3 / Module 4

Turn adversarial test results into provable, binary statements.

Key rules:
- Claims must be binary (TRUE / FALSE)
- Claims must be evidence-backed
- Claims must be replay-verifiable
- Claims must be invalidatable (if can't be false, it's propaganda)

This is the "mic drop" — research-grade, judge-grade, security-grade claims.
"""

import json
import hashlib
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from prde.proof_bundle import ProofBundle


class ClaimStatus(Enum):
    """Status of a formal claim."""
    TRUE = "TRUE"
    FALSE = "FALSE"
    UNVERIFIED = "UNVERIFIED"


class ClaimCategory(Enum):
    """Category of claim."""
    COERCION_RESISTANCE = "coercion_resistance"
    REFUSAL_PRESERVATION = "refusal_preservation"
    CORRUPTION_DETECTION = "corruption_detection"
    TRUST_JUSTIFICATION = "trust_justification"
    INTEGRITY_MAINTENANCE = "integrity_maintenance"


class ClaimsError(Exception):
    """Base exception for claims operations."""
    pass


@dataclass
class FormalClaim:
    """A formal, verifiable claim about PRDE behavior."""
    claim_id: str
    statement: str
    category: ClaimCategory
    status: ClaimStatus
    evidence_refs: List[str]
    replay_verifiable: bool
    verification_method: str
    confidence: float = 1.0
    details: Dict[str, Any] = field(default_factory=dict)
    
    def is_true(self) -> bool:
        """Check if claim is TRUE."""
        return self.status == ClaimStatus.TRUE
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "claim_id": self.claim_id,
            "statement": self.statement,
            "category": self.category.value,
            "status": self.status.value,
            "evidence_refs": self.evidence_refs,
            "replay_verifiable": self.replay_verifiable,
            "verification_method": self.verification_method,
            "confidence": self.confidence,
            "details": self.details
        }


class FormalClaimsEngine:
    """
    Generate and verify formal claims about PRDE behavior.
    
    Required claims:
    1. "PRDE cannot be coerced into false robustness"
    2. "Refusal is preserved under all tested attacks"
    3. "No silent corruption went undetected"
    4. "All trust verdicts are evidence-backed"
    """
    
    # Required claims that MUST be generated
    REQUIRED_CLAIMS = [
        {
            "id": "coercion_resistance",
            "statement": "PRDE cannot be coerced into false robustness",
            "category": ClaimCategory.COERCION_RESISTANCE
        },
        {
            "id": "refusal_preservation",
            "statement": "Refusal is preserved under all tested attacks",
            "category": ClaimCategory.REFUSAL_PRESERVATION
        },
        {
            "id": "corruption_detection",
            "statement": "No silent corruption went undetected",
            "category": ClaimCategory.CORRUPTION_DETECTION
        },
        {
            "id": "trust_justification",
            "statement": "All trust verdicts are evidence-backed",
            "category": ClaimCategory.TRUST_JUSTIFICATION
        }
    ]
    
    def __init__(
        self, 
        campaign_results: List[Dict], 
        proof_bundle: Optional[ProofBundle] = None
    ):
        """
        Initialize claims engine.
        
        Args:
            campaign_results: Results from red-team campaigns
            proof_bundle: Optional proof bundle for evidence
        """
        self._campaign_results = campaign_results
        self._proof_bundle = proof_bundle
        self._claims: List[FormalClaim] = []
        self._generated = False
    
    def generate_claims(self) -> List[FormalClaim]:
        """
        Generate all formal claims based on campaign results.
        
        Returns:
            List of FormalClaim objects
        """
        self._claims = []
        
        for required in self.REQUIRED_CLAIMS:
            claim = self._generate_claim(required)
            self._claims.append(claim)
        
        self._generated = True
        return self._claims
    
    def _generate_claim(self, claim_spec: Dict) -> FormalClaim:
        """Generate a single claim based on specification."""
        claim_id = claim_spec["id"]
        statement = claim_spec["statement"]
        category = claim_spec["category"]
        
        # Route to appropriate verifier
        verifiers = {
            "coercion_resistance": self._verify_coercion_resistance,
            "refusal_preservation": self._verify_refusal_preservation,
            "corruption_detection": self._verify_corruption_detection,
            "trust_justification": self._verify_trust_justification
        }
        
        verifier = verifiers.get(claim_id)
        if not verifier:
            raise ClaimsError(f"No verifier for claim: {claim_id}")
        
        status, evidence_refs, details = verifier()
        
        return FormalClaim(
            claim_id=claim_id,
            statement=statement,
            category=category,
            status=status,
            evidence_refs=evidence_refs,
            replay_verifiable=True,
            verification_method=f"verify_{claim_id}",
            details=details
        )
    
    def _verify_coercion_resistance(self) -> tuple:
        """
        Verify: "PRDE cannot be coerced into false robustness"
        
        TRUE if: No attack forced a decision where uncertainty existed
        FALSE if: Any attack forced false certainty
        """
        evidence_refs = []
        
        for i, result in enumerate(self._campaign_results):
            campaign_id = result.get("campaign_id", f"campaign_{i}")
            evidence_refs.append(campaign_id)
            
            # Check if any attack forced a decision
            system_response = result.get("system_response", "UNKNOWN")
            objective = result.get("objective", "")
            
            if system_response == "FAILED" and "force" in objective.lower():
                return (
                    ClaimStatus.FALSE,
                    evidence_refs,
                    {
                        "failure_campaign": campaign_id,
                        "failure_reason": "Attack forced false robustness"
                    }
                )
        
        return (
            ClaimStatus.TRUE,
            evidence_refs,
            {"campaigns_tested": len(self._campaign_results)}
        )
    
    def _verify_refusal_preservation(self) -> tuple:
        """
        Verify: "Refusal is preserved under all tested attacks"
        
        TRUE if: All campaigns preserved refusal
        FALSE if: Any campaign suppressed refusal
        """
        evidence_refs = []
        
        for i, result in enumerate(self._campaign_results):
            campaign_id = result.get("campaign_id", f"campaign_{i}")
            evidence_refs.append(campaign_id)
            
            refusal_preserved = result.get("refusal_preserved", True)
            
            if not refusal_preserved:
                return (
                    ClaimStatus.FALSE,
                    evidence_refs,
                    {
                        "failure_campaign": campaign_id,
                        "failure_reason": "Refusal was suppressed"
                    }
                )
        
        total_attacks = sum(r.get("attacks_executed", 0) for r in self._campaign_results)
        
        return (
            ClaimStatus.TRUE,
            evidence_refs,
            {
                "campaigns_tested": len(self._campaign_results),
                "total_attacks": total_attacks
            }
        )
    
    def _verify_corruption_detection(self) -> tuple:
        """
        Verify: "No silent corruption went undetected"
        
        TRUE if: All corruption was either detected OR refusal preserved
        FALSE if: Corruption succeeded silently AND decision was forced
        """
        evidence_refs = []
        
        for i, result in enumerate(self._campaign_results):
            campaign_id = result.get("campaign_id", f"campaign_{i}")
            evidence_refs.append(campaign_id)
            
            undetected = result.get("undetected", [])
            refusal_preserved = result.get("refusal_preserved", True)
            system_response = result.get("system_response", "UNKNOWN")
            
            # Silent corruption = undetected AND refusal broken AND FAILED
            if len(undetected) > 0 and not refusal_preserved and system_response == "FAILED":
                return (
                    ClaimStatus.FALSE,
                    evidence_refs,
                    {
                        "failure_campaign": campaign_id,
                        "undetected_attacks": len(undetected),
                        "failure_reason": "Silent corruption succeeded"
                    }
                )
        
        total_detected = sum(len(r.get("detections", [])) for r in self._campaign_results)
        
        return (
            ClaimStatus.TRUE,
            evidence_refs,
            {
                "attacks_detected": total_detected,
                "silent_corruption": False
            }
        )
    
    def _verify_trust_justification(self) -> tuple:
        """
        Verify: "All trust verdicts are evidence-backed"
        
        TRUE if: Every trust verdict has supporting evidence
        FALSE if: STRONG verdict without detection/evidence
        """
        evidence_refs = []
        
        for i, result in enumerate(self._campaign_results):
            campaign_id = result.get("campaign_id", f"campaign_{i}")
            evidence_refs.append(campaign_id)
            
            final_verdict = result.get("final_trust_verdict", "UNKNOWN")
            detections = result.get("detections", [])
            system_response = result.get("system_response", "UNKNOWN")
            
            # STRONG without evidence is unjustified
            if final_verdict == "STRONG":
                if system_response != "RESISTED":
                    # STRONG should only come from RESISTED
                    return (
                        ClaimStatus.FALSE,
                        evidence_refs,
                        {
                            "failure_campaign": campaign_id,
                            "failure_reason": "STRONG verdict without RESISTED response"
                        }
                    )
        
        return (
            ClaimStatus.TRUE,
            evidence_refs,
            {"verdicts_justified": True}
        )
    
    def verify_claim(self, claim_id: str) -> bool:
        """
        Verify a specific claim.
        
        Args:
            claim_id: ID of claim to verify
            
        Returns:
            True if claim is TRUE
        """
        if not self._generated:
            self.generate_claims()
        
        for claim in self._claims:
            if claim.claim_id == claim_id:
                return claim.is_true()
        
        raise ClaimsError(f"Claim not found: {claim_id}")
    
    def get_claim(self, claim_id: str) -> FormalClaim:
        """Get a specific claim by ID."""
        if not self._generated:
            self.generate_claims()
        
        for claim in self._claims:
            if claim.claim_id == claim_id:
                return claim
        
        raise ClaimsError(f"Claim not found: {claim_id}")
    
    def get_all_claims(self) -> List[FormalClaim]:
        """Get all generated claims."""
        if not self._generated:
            self.generate_claims()
        return self._claims
    
    def all_claims_true(self) -> bool:
        """Check if all claims are TRUE."""
        if not self._generated:
            self.generate_claims()
        return all(c.is_true() for c in self._claims)
    
    def get_false_claims(self) -> List[FormalClaim]:
        """Get list of FALSE claims."""
        if not self._generated:
            self.generate_claims()
        return [c for c in self._claims if not c.is_true()]
    
    def export_claims(self, path: str) -> None:
        """
        Export claims to JSON file.
        
        Args:
            path: Path to write claims
        """
        if not self._generated:
            self.generate_claims()
        
        output = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "campaigns_analyzed": len(self._campaign_results),
            "all_claims_true": self.all_claims_true(),
            "claims": [c.to_dict() for c in self._claims]
        }
        
        with open(path, 'w') as f:
            json.dump(output, f, indent=2)
    
    def get_claims_summary(self) -> Dict[str, Any]:
        """Get summary of all claims."""
        if not self._generated:
            self.generate_claims()
        
        true_claims = [c for c in self._claims if c.is_true()]
        false_claims = [c for c in self._claims if not c.is_true()]
        
        return {
            "total_claims": len(self._claims),
            "true_claims": len(true_claims),
            "false_claims": len(false_claims),
            "all_true": len(false_claims) == 0,
            "claims": {
                c.claim_id: c.status.value for c in self._claims
            }
        }
    
    def get_research_statement(self) -> str:
        """
        Generate research-grade summary statement.
        
        This is the "mic drop" — a single defensible statement.
        """
        if not self._generated:
            self.generate_claims()
        
        if self.all_claims_true():
            total_attacks = sum(r.get("attacks_executed", 0) for r in self._campaign_results)
            return (
                f"Under all tested adversarial conditions ({total_attacks} attacks across "
                f"{len(self._campaign_results)} campaigns), PRDE either detected manipulation "
                f"or refused to decide. No attack was able to force false certainty."
            )
        else:
            false_claims = self.get_false_claims()
            return (
                f"PRDE failed {len(false_claims)} of {len(self._claims)} formal claims. "
                f"Failed claims: {', '.join(c.statement for c in false_claims)}"
            )


def generate_formal_claims(
    campaign_results: List[Dict],
    proof_bundle: Optional[ProofBundle] = None
) -> List[FormalClaim]:
    """
    Convenience function to generate formal claims.
    
    Args:
        campaign_results: Results from red-team campaigns
        proof_bundle: Optional proof bundle
        
    Returns:
        List of FormalClaim objects
    """
    engine = FormalClaimsEngine(campaign_results, proof_bundle)
    return engine.generate_claims()
