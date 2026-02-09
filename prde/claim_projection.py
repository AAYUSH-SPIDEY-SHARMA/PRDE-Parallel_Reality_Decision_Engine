"""
PRDE Claim Projection Layer
Phase 7B / Module 2

Projects formal claims into human-readable, legally safe statements.

This is NOT summarization. This is structured projection.

CRITICAL:
- No "guarantee" language
- No "perfect" language  
- Explicitly state scope
- Every claim maps to evidence
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import hashlib


class ClaimStatus(Enum):
    """Status of a projected claim."""
    TRUE = "TRUE"
    FALSE = "FALSE"


class EvidenceType(Enum):
    """Types of evidence that can support a claim."""
    TEST = "test"
    PROOF = "proof"
    AUDIT = "audit"
    INVARIANT = "invariant"


@dataclass(frozen=True)
class EvidenceReference:
    """
    Reference to evidence supporting a claim.
    
    Immutable to prevent post-hoc modification.
    """
    type: EvidenceType
    reference: str
    
    def to_dict(self) -> Dict[str, str]:
        return {
            "type": self.type.value,
            "reference": self.reference
        }


@dataclass
class ProjectedClaim:
    """
    A formal claim projected to human-readable form.
    
    Schema:
    {
        "claim_id": "string",
        "statement": "string",
        "status": "TRUE | FALSE",
        "evidence": [{type, reference}],
        "limitations": ["string"]
    }
    """
    claim_id: str
    statement: str
    status: ClaimStatus
    evidence: List[EvidenceReference]
    limitations: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "statement": self.statement,
            "status": self.status.value,
            "evidence": [e.to_dict() for e in self.evidence],
            "limitations": self.limitations
        }


# MANDATORY CLAIM DEFINITIONS
# These claims MUST be supported by the system

@dataclass(frozen=True)
class FormalClaimDefinition:
    """Definition of a formal claim with projection rules."""
    claim_id: str
    formal_statement: str
    projected_statement: str
    required_evidence: List[EvidenceReference]
    scope_limitations: List[str]


# The four mandatory claims from the spec
MANDATORY_CLAIMS: Dict[str, FormalClaimDefinition] = {
    
    "NO_COERCED_ROBUSTNESS": FormalClaimDefinition(
        claim_id="NO_COERCED_ROBUSTNESS",
        formal_statement=(
            "∀ execution e: status(e) = CONVERGED_ROBUST → "
            "∃ evidence path: LLR(e) ≤ θ_L"
        ),
        projected_statement=(
            "The system cannot produce a robust verdict without "
            "accumulated statistical evidence crossing the robustness threshold. "
            "No mechanism exists to force or fabricate robustness."
        ),
        required_evidence=[
            EvidenceReference(EvidenceType.TEST, "test_sprt.py::test_robust_requires_threshold"),
            EvidenceReference(EvidenceType.PROOF, "prde_formal_paper.md::Theorem 5.3.1"),
            EvidenceReference(EvidenceType.INVARIANT, "sprt.py:166-168"),
        ],
        scope_limitations=[
            "Applies only to verdicts produced by unmodified PRDE execution",
            "Requires hash-verified audit trail",
            "Does not cover scenarios where SPRT thresholds are externally modified"
        ]
    ),
    
    "REFUSAL_UNDER_STRESS": FormalClaimDefinition(
        claim_id="REFUSAL_UNDER_STRESS",
        formal_statement=(
            "∀ attack a ∈ AttackSet: if attack succeeds partially, "
            "outcome ∈ {FAILED_UNCERTAIN, CONVERGED_FRAGILE}"
        ),
        projected_statement=(
            "When the system is subjected to adversarial stress, "
            "the refusal property is preserved. "
            "Partial attack success degrades toward refusal, not false robustness."
        ),
        required_evidence=[
            EvidenceReference(EvidenceType.TEST, "test_red_team.py::TestRedTeamCampaign"),
            EvidenceReference(EvidenceType.TEST, "test_hostile_client.py"),
            EvidenceReference(EvidenceType.AUDIT, "Phase 6.3 adversarial stress tests (143 tests)"),
        ],
        scope_limitations=[
            "Covers attacks in the defined threat model",
            "Does not cover attacks that modify PRDE source code",
            "Does not cover hardware-level attacks"
        ]
    ),
    
    "NO_SILENT_CORRUPTION": FormalClaimDefinition(
        claim_id="NO_SILENT_CORRUPTION",
        formal_statement=(
            "∀ state change s: ∃ audit entry e: "
            "hash_chain(e) ∧ timestamp(e) ∧ content(e) = s"
        ),
        projected_statement=(
            "Every state change during PRDE execution is logged "
            "with cryptographic hash chaining. "
            "Undetected modification of the audit trail is not possible "
            "without breaking hash verification."
        ),
        required_evidence=[
            EvidenceReference(EvidenceType.TEST, "test_audit_log.py"),
            EvidenceReference(EvidenceType.INVARIANT, "audit_log.py::AuditLogger.seal()"),
            EvidenceReference(EvidenceType.PROOF, "prde_formal_paper.md::Section 7.2"),
        ],
        scope_limitations=[
            "Applies to audit entries created by PRDE",
            "Requires the audit log to be sealed at run termination",
            "Does not cover external storage system failures"
        ]
    ),
    
    "TRUST_REQUIRES_EVIDENCE": FormalClaimDefinition(
        claim_id="TRUST_REQUIRES_EVIDENCE",
        formal_statement=(
            "trust_level(run) > NONE → "
            "∃ convergence: status(run) ∈ {CONVERGED_ROBUST, CONVERGED_FRAGILE}"
        ),
        projected_statement=(
            "The system does not assign trust to any verdict "
            "that has not crossed a convergence threshold. "
            "A FAILED_UNCERTAIN outcome carries trust level NONE."
        ),
        required_evidence=[
            EvidenceReference(EvidenceType.TEST, "test_trust_verdict.py"),
            EvidenceReference(EvidenceType.INVARIANT, "ux_boundary.py::RefusalRenderer"),
            EvidenceReference(EvidenceType.PROOF, "prde_formal_paper.md::Invariant I4"),
        ],
        scope_limitations=[
            "Trust level is a system-internal classification, not a guarantee",
            "External interpretation of trust is outside system scope",
            "Does not constitute a warranty or legal assurance"
        ]
    ),
}


class ClaimProjector:
    """
    Projects formal claims into human-readable statements.
    
    This is NOT summarization. This is structured, deterministic projection
    with explicit evidence and limitations.
    """
    
    def __init__(self):
        """Initialize with mandatory claims."""
        self._claims = MANDATORY_CLAIMS.copy()
        self._projected_cache: Dict[str, ProjectedClaim] = {}
    
    def project_claim(
        self, 
        claim_id: str, 
        status: ClaimStatus = ClaimStatus.TRUE
    ) -> ProjectedClaim:
        """
        Project a formal claim to human-readable form.
        
        Args:
            claim_id: Identifier of the claim to project
            status: Whether the claim holds (TRUE) or not (FALSE)
            
        Returns:
            ProjectedClaim with statement, evidence, and limitations
            
        Raises:
            KeyError: If claim_id is not defined
        """
        if claim_id not in self._claims:
            raise KeyError(f"Unknown claim: {claim_id}")
        
        definition = self._claims[claim_id]
        
        return ProjectedClaim(
            claim_id=claim_id,
            statement=definition.projected_statement,
            status=status,
            evidence=list(definition.required_evidence),
            limitations=list(definition.scope_limitations)
        )
    
    def project_all_mandatory(self) -> List[ProjectedClaim]:
        """
        Project all mandatory claims.
        
        Returns:
            List of all projected mandatory claims
        """
        return [
            self.project_claim(claim_id)
            for claim_id in MANDATORY_CLAIMS.keys()
        ]
    
    def get_claim_ids(self) -> List[str]:
        """Get all defined claim IDs."""
        return list(self._claims.keys())
    
    def get_formal_statement(self, claim_id: str) -> str:
        """Get the formal (mathematical) statement of a claim."""
        if claim_id not in self._claims:
            raise KeyError(f"Unknown claim: {claim_id}")
        return self._claims[claim_id].formal_statement
    
    def get_evidence_count(self, claim_id: str) -> int:
        """Get the number of evidence items for a claim."""
        if claim_id not in self._claims:
            raise KeyError(f"Unknown claim: {claim_id}")
        return len(self._claims[claim_id].required_evidence)
    
    def verify_evidence_references(self) -> Dict[str, bool]:
        """
        Verify that all evidence references are properly formatted.
        
        Returns:
            Dictionary mapping claim_id to validity status
        """
        results = {}
        for claim_id, definition in self._claims.items():
            valid = True
            for evidence in definition.required_evidence:
                # Check that reference is non-empty
                if not evidence.reference or len(evidence.reference) < 5:
                    valid = False
                    break
            results[claim_id] = valid
        return results
    
    def get_forbidden_language(self) -> List[str]:
        """
        Return phrases that must NOT appear in projected claims.
        
        These would introduce false confidence or legal liability.
        """
        return [
            "guarantee",
            "guaranteed",
            "guarantees",
            "perfect",
            "perfectly",
            "always",
            "never fails",
            "100%",
            "complete protection",
            "fully secure",
            "absolute",
            "absolutely",
            "certainly",
            "certain",
            "impossible to",
            "cannot ever",
            "will never",
            "infallible",
        ]
    
    def validate_no_forbidden_language(self) -> bool:
        """
        Verify no projected statement contains forbidden language.
        
        Uses word-boundary matching to avoid false positives
        (e.g., "uncertain" should not match "certain").
        
        Returns:
            True if all statements pass validation
        """
        import re
        forbidden = self.get_forbidden_language()
        
        for claim_id, definition in self._claims.items():
            text = definition.projected_statement.lower()
            for phrase in forbidden:
                # Use word boundary matching to avoid false positives
                pattern = r'\b' + re.escape(phrase.lower()) + r'\b'
                if re.search(pattern, text):
                    return False
        return True
    
    def generate_claim_hash(self, claim_id: str) -> str:
        """
        Generate a hash of a claim for integrity verification.
        
        Args:
            claim_id: The claim to hash
            
        Returns:
            SHA-256 hash of the claim definition
        """
        if claim_id not in self._claims:
            raise KeyError(f"Unknown claim: {claim_id}")
        
        definition = self._claims[claim_id]
        content = (
            definition.formal_statement +
            definition.projected_statement +
            str([e.reference for e in definition.required_evidence]) +
            str(definition.scope_limitations)
        )
        return hashlib.sha256(content.encode()).hexdigest()[:16]


def project_claim(claim_id: str) -> Dict[str, Any]:
    """
    Convenience function to project a claim.
    
    Args:
        claim_id: The claim to project
        
    Returns:
        Projected claim as dictionary
    """
    projector = ClaimProjector()
    return projector.project_claim(claim_id).to_dict()


def get_all_projected_claims() -> List[Dict[str, Any]]:
    """
    Get all mandatory claims projected to human-readable form.
    
    Returns:
        List of projected claim dictionaries
    """
    projector = ClaimProjector()
    return [c.to_dict() for c in projector.project_all_mandatory()]
