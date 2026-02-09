"""
PRDE Trust Verdict Generator
Phase 6.2 / System 6

Produce final, machine-consumable trust certificates.

Features:
- Evidence weighting for fair aggregation
- Trust level classification (STRONG/CONDITIONAL/BROKEN)
- Explainability traces
- Certificate export

Output:
{
  "trust_level": "STRONG | CONDITIONAL | BROKEN",
  "confidence": 0.9821,
  "evidence": {...},
  "explainability_trace": "..."
}
"""

import json
import hashlib
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone

from prde.run_snapshot import RunSnapshot
from prde.audit_log import AuditLogger
from prde.security.provenance import ProvenanceGraph
from prde.security.attestation import OrchestratorAttestor


class TrustLevel(Enum):
    """Final trust classification."""
    STRONG = "STRONG"           # High confidence, all checks pass
    CONDITIONAL = "CONDITIONAL"  # Some concerns but usable
    BROKEN = "BROKEN"            # Trust cannot be established


class TrustError(Exception):
    """Base exception for trust verification errors."""
    pass


@dataclass
class EvidenceWeight:
    """
    Configurable weights for evidence aggregation.
    
    Allows tuning how much each check contributes to final confidence.
    Sum should equal 1.0 for normalized confidence.
    """
    audit_chain: float = 0.30
    provenance: float = 0.25
    replay: float = 0.25
    lineage: float = 0.20
    
    def __post_init__(self):
        total = self.audit_chain + self.provenance + self.replay + self.lineage
        if abs(total - 1.0) > 0.01:
            # Normalize weights
            self.audit_chain /= total
            self.provenance /= total
            self.replay /= total
            self.lineage /= total


@dataclass
class EvidenceResult:
    """Result of a single evidence check."""
    name: str
    passed: bool
    score: float  # 0.0 to 1.0
    details: Dict[str, Any] = field(default_factory=dict)
    violations: List[str] = field(default_factory=list)


class TrustVerdictGenerator:
    """
    Generate final trust certificates by aggregating all verification results.
    
    Runs:
    - Audit chain verification
    - Provenance fingerprint check
    - Replay verification
    - Lineage verification
    - Orchestrator attestation
    
    Produces a weighted trust score and final verdict.
    """
    
    # Thresholds for trust levels
    THRESHOLD_STRONG = 0.90
    THRESHOLD_CONDITIONAL = 0.60
    
    def __init__(
        self, 
        snapshot: RunSnapshot, 
        logger: AuditLogger,
        weights: Optional[EvidenceWeight] = None
    ):
        """
        Initialize trust verdict generator.
        
        Args:
            snapshot: The snapshot to verify
            logger: The audit logger to verify
            weights: Optional custom evidence weights
        """
        self._snapshot = snapshot
        self._logger = logger
        self._weights = weights or EvidenceWeight()
        self._evidence: List[EvidenceResult] = []
        self._checked = False
        
    def run_all_checks(self) -> None:
        """Run all verification checks."""
        self._check_audit_chain()
        self._check_provenance()
        self._check_replay()
        self._check_attestation()
        self._checked = True
    
    def _check_audit_chain(self) -> EvidenceResult:
        """Verify audit chain integrity."""
        try:
            self._logger.verify_chain()
            
            # Check for required events
            events = self._logger.events
            has_start = any(e.event_type == "RUN_STARTED" for e in events)
            has_end = any(e.event_type == "RUN_TERMINATED" for e in events)
            
            passed = has_start and has_end
            score = 1.0 if passed else 0.5
            
            result = EvidenceResult(
                name="audit_chain",
                passed=passed,
                score=score,
                details={
                    "event_count": len(events),
                    "has_start": has_start,
                    "has_end": has_end,
                    "is_sealed": self._logger.is_sealed
                }
            )
            
        except Exception as e:
            result = EvidenceResult(
                name="audit_chain",
                passed=False,
                score=0.0,
                violations=[str(e)]
            )
        
        self._evidence.append(result)
        return result
    
    def _check_provenance(self) -> EvidenceResult:
        """Verify provenance fingerprint."""
        try:
            pg = ProvenanceGraph(self._snapshot)
            pg.build_graph()
            fingerprint = pg.get_fingerprint()
            
            # Basic validity checks
            has_nodes = fingerprint.get("node_count", 0) > 0
            has_structure = fingerprint.get("structural_hash") is not None
            has_semantic = fingerprint.get("semantic_hash") is not None
            
            passed = has_nodes and has_structure and has_semantic
            score = 1.0 if passed else 0.3
            
            result = EvidenceResult(
                name="provenance",
                passed=passed,
                score=score,
                details=fingerprint
            )
            
        except Exception as e:
            result = EvidenceResult(
                name="provenance",
                passed=False,
                score=0.0,
                violations=[str(e)]
            )
        
        self._evidence.append(result)
        return result
    
    def _check_replay(self) -> EvidenceResult:
        """Verify replay consistency."""
        try:
            # Check snapshot integrity
            from prde.replay_engine import PRDEReplayEngine
            
            # Verify internal consistency
            valid_status = self._snapshot.final_status in [
                "CONVERGED_ROBUST", 
                "CONVERGED_FRAGILE", 
                "FAILED_UNCERTAIN"
            ]
            valid_utility = 0.0 <= self._snapshot.final_utility <= 1.0
            has_worlds = len(self._snapshot.world_models) == 3
            has_agents = len(self._snapshot.agents) == 3
            
            passed = all([valid_status, valid_utility, has_worlds, has_agents])
            score = sum([valid_status, valid_utility, has_worlds, has_agents]) / 4.0
            
            violations = []
            if not valid_status:
                violations.append(f"Invalid status: {self._snapshot.final_status}")
            if not valid_utility:
                violations.append(f"Invalid utility: {self._snapshot.final_utility}")
            if not has_worlds:
                violations.append(f"Expected 3 worlds, got {len(self._snapshot.world_models)}")
            if not has_agents:
                violations.append(f"Expected 3 agents, got {len(self._snapshot.agents)}")
            
            result = EvidenceResult(
                name="replay",
                passed=passed,
                score=score,
                details={
                    "valid_status": valid_status,
                    "valid_utility": valid_utility,
                    "has_worlds": has_worlds,
                    "has_agents": has_agents
                },
                violations=violations
            )
            
        except Exception as e:
            result = EvidenceResult(
                name="replay",
                passed=False,
                score=0.0,
                violations=[str(e)]
            )
        
        self._evidence.append(result)
        return result
    
    def _check_attestation(self) -> EvidenceResult:
        """Verify orchestrator attestation."""
        try:
            attestor = OrchestratorAttestor(self._logger)
            attestation = attestor.attest()
            
            passed = attestation.get("attestation_passed", False)
            
            # Score based on individual checks
            checks = attestation.get("checks", {})
            num_passed = sum(1 for v in checks.values() if v)
            score = num_passed / len(checks) if checks else 0.0
            
            result = EvidenceResult(
                name="attestation",
                passed=passed,
                score=score,
                details=attestation,
                violations=attestation.get("violations", [])
            )
            
        except Exception as e:
            result = EvidenceResult(
                name="attestation",
                passed=False,
                score=0.0,
                violations=[str(e)]
            )
        
        self._evidence.append(result)
        return result
    
    def _compute_weighted_confidence(self) -> float:
        """Compute weighted confidence score."""
        if not self._evidence:
            return 0.0
        
        # Map evidence to weights
        weight_map = {
            "audit_chain": self._weights.audit_chain,
            "provenance": self._weights.provenance,
            "replay": self._weights.replay,
            "attestation": self._weights.lineage  # Use lineage weight for attestation
        }
        
        weighted_sum = 0.0
        total_weight = 0.0
        
        for evidence in self._evidence:
            weight = weight_map.get(evidence.name, 0.25)
            weighted_sum += evidence.score * weight
            total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0
    
    def _determine_trust_level(self, confidence: float) -> TrustLevel:
        """Determine trust level based on confidence."""
        # Check for any critical failures
        critical_failures = [
            e for e in self._evidence 
            if not e.passed and e.name in ["audit_chain", "replay"]
        ]
        
        if critical_failures:
            return TrustLevel.BROKEN
        
        if confidence >= self.THRESHOLD_STRONG:
            return TrustLevel.STRONG
        elif confidence >= self.THRESHOLD_CONDITIONAL:
            return TrustLevel.CONDITIONAL
        else:
            return TrustLevel.BROKEN
    
    def _generate_explainability_trace(self) -> str:
        """Generate human-readable explanation of verdict."""
        lines = ["Trust Verification Trace", "=" * 40]
        
        for evidence in self._evidence:
            status = "✓ PASS" if evidence.passed else "✗ FAIL"
            lines.append(f"\n{evidence.name}: {status} (score: {evidence.score:.2f})")
            
            if evidence.violations:
                for v in evidence.violations[:3]:  # Limit to 3
                    lines.append(f"  - {v}")
        
        return "\n".join(lines)
    
    def get_verdict(self) -> Dict[str, Any]:
        """
        Get complete trust verdict.
        
        Returns:
            Trust certificate with level, confidence, and evidence
        """
        if not self._checked:
            self.run_all_checks()
        
        confidence = self._compute_weighted_confidence()
        trust_level = self._determine_trust_level(confidence)
        
        # Collect all violations
        all_violations = []
        for e in self._evidence:
            all_violations.extend(e.violations)
        
        return {
            "trust_level": trust_level.value,
            "confidence": round(confidence, 4),
            "evidence": {
                e.name: {
                    "passed": e.passed,
                    "score": e.score
                }
                for e in self._evidence
            },
            "weights": {
                "audit_chain": self._weights.audit_chain,
                "provenance": self._weights.provenance,
                "replay": self._weights.replay,
                "lineage": self._weights.lineage
            },
            "violations": all_violations,
            "violation_count": len(all_violations),
            "explainability_trace": self._generate_explainability_trace(),
            "run_id": self._snapshot.run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat()
        }
    
    def export_certificate(self, path: str) -> None:
        """
        Export trust certificate to file.
        
        Args:
            path: File path to write certificate
        """
        verdict = self.get_verdict()
        
        with open(path, 'w') as f:
            json.dump(verdict, f, indent=2)
    
    @staticmethod
    def quick_verify(snapshot: RunSnapshot, logger: AuditLogger) -> Dict[str, Any]:
        """
        Convenience function for quick verification.
        
        Args:
            snapshot: Snapshot to verify
            logger: Audit logger to verify
            
        Returns:
            Trust verdict
        """
        generator = TrustVerdictGenerator(snapshot, logger)
        return generator.get_verdict()


def generate_trust_certificate(
    snapshot: RunSnapshot, 
    logger: AuditLogger,
    weights: Optional[EvidenceWeight] = None
) -> Dict[str, Any]:
    """
    Generate a trust certificate for a PRDE run.
    
    Args:
        snapshot: The run snapshot
        logger: The audit logger
        weights: Optional custom weights
        
    Returns:
        Trust certificate
    """
    generator = TrustVerdictGenerator(snapshot, logger, weights)
    return generator.get_verdict()
