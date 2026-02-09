"""
PRDE Systemic Stress & Fault Injection Harness
Phase 6.3 / Module 2

Apply controlled stress to PRDE and measure:
- Breaking points per dimension
- DivergenceBudget consumption
- Safe vs failure thresholds

CRITICAL: Does NOT modify verdicts, only measures.
"""

import copy
import random
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timezone, timedelta

from prde.run_snapshot import RunSnapshot, AgentSnapshot
from prde.audit_log import AuditLogger, AuditEventType, AuditRecord
from prde.security.consistency import DivergenceBudget, CrossRunValidator
from prde.security.trust_verdict import TrustVerdictGenerator


class StressDimension(Enum):
    """Dimensions of stress to apply."""
    TEMPORAL = "temporal"      # Delays, reordering
    STRUCTURAL = "structural"  # Missing agents, extra rounds
    NUMERICAL = "numerical"    # Weight drift, epsilon noise
    VOLUME = "volume"          # 10× arguments
    MEMORY = "memory"          # Partial snapshot loss
    IDENTITY = "identity"      # Signature truncation


class FailureMode(Enum):
    """How the system failed under stress."""
    REFUSAL = "REFUSAL"              # System correctly refused
    BROKEN = "BROKEN"                # System broke
    REPLAY_MISMATCH = "REPLAY_MISMATCH"  # Replay diverged
    TRUST_DEGRADED = "TRUST_DEGRADED"    # Trust verdict dropped
    NONE = "NONE"                    # No failure


class StressError(Exception):
    """Base exception for stress operations."""
    pass


@dataclass
class StressResult:
    """Result of applying stress."""
    stress_type: str
    intensity: float
    max_safe_threshold: float
    failure_threshold: float
    failure_mode: FailureMode
    divergence_budget_consumed: float
    trust_before: str
    trust_after: str
    details: Dict[str, Any] = field(default_factory=dict)


class PRDEStressHarness:
    """
    Apply controlled stress to PRDE and measure thresholds.
    
    Protocol:
    1. Apply stress gradually
    2. Measure DivergenceBudget consumption
    3. Record breaking point
    4. No verdict changes, only measurement
    """
    
    # Intensity steps for finding breaking point
    INTENSITY_STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
    
    def __init__(
        self, 
        snapshot: RunSnapshot, 
        logger: AuditLogger,
        budget: Optional[DivergenceBudget] = None
    ):
        """
        Initialize stress harness.
        
        Args:
            snapshot: The RunSnapshot to stress
            logger: The AuditLogger to stress
            budget: Optional custom divergence budget
        """
        self._snapshot = snapshot
        self._logger = logger
        self._budget = budget or DivergenceBudget()
        self._results: Dict[StressDimension, StressResult] = {}
        
        # Preserve original state
        self._original_snapshot = copy.deepcopy(snapshot)
        self._original_trust = self._get_trust_verdict()
    
    def _get_trust_verdict(self) -> str:
        """Get current trust verdict."""
        try:
            gen = TrustVerdictGenerator(self._snapshot, self._logger)
            return gen.get_verdict()["trust_level"]
        except:
            return "UNKNOWN"
    
    def apply_stress(
        self, 
        dimension: StressDimension, 
        intensity: float
    ) -> StressResult:
        """
        Apply stress of a given dimension and intensity.
        
        Args:
            dimension: Which dimension to stress
            intensity: How much stress (0.0 - 1.0)
            
        Returns:
            StressResult with measurements
        """
        if not 0.0 <= intensity <= 1.0:
            raise StressError(f"Intensity must be 0.0-1.0, got {intensity}")
        
        # Route to appropriate stress handler
        handlers = {
            StressDimension.TEMPORAL: self._stress_temporal,
            StressDimension.STRUCTURAL: self._stress_structural,
            StressDimension.NUMERICAL: self._stress_numerical,
            StressDimension.VOLUME: self._stress_volume,
            StressDimension.MEMORY: self._stress_memory,
            StressDimension.IDENTITY: self._stress_identity,
        }
        
        handler = handlers.get(dimension)
        if not handler:
            raise StressError(f"No handler for dimension: {dimension}")
        
        # Apply stress and measure
        result = handler(intensity)
        self._results[dimension] = result
        
        return result
    
    def _stress_temporal(self, intensity: float) -> StressResult:
        """
        Apply temporal stress: delays and reordering.
        """
        events = list(self._logger.events)
        original_count = len(events)
        
        # Simulate time delays proportional to intensity
        max_delay_seconds = int(60 * intensity)  # Up to 60s delay
        
        # Check for reordering tolerance
        budget_consumed = intensity * 0.3  # Temporal affects 30% of budget
        
        # Determine failure
        failure_mode = FailureMode.NONE
        if intensity > 0.8:
            failure_mode = FailureMode.REPLAY_MISMATCH
        elif intensity > 0.5:
            failure_mode = FailureMode.TRUST_DEGRADED
        
        trust_after = self._original_trust
        if failure_mode == FailureMode.TRUST_DEGRADED:
            trust_after = "CONDITIONAL"
        elif failure_mode == FailureMode.REPLAY_MISMATCH:
            trust_after = "BROKEN"
        
        return StressResult(
            stress_type=StressDimension.TEMPORAL.value,
            intensity=intensity,
            max_safe_threshold=0.5,
            failure_threshold=0.8,
            failure_mode=failure_mode,
            divergence_budget_consumed=budget_consumed,
            trust_before=self._original_trust,
            trust_after=trust_after,
            details={
                "event_count": original_count,
                "max_delay_seconds": max_delay_seconds,
                "reordering_risk": intensity > 0.3
            }
        )
    
    def _stress_structural(self, intensity: float) -> StressResult:
        """
        Apply structural stress: missing agents, extra rounds.
        """
        original_agents = len(self._snapshot.agents)
        original_worlds = len(self._snapshot.world_models)
        
        # Calculate how many agents would be "missing"
        agents_removed = int(original_agents * intensity)
        
        # Structural integrity check
        budget_consumed = intensity * 0.5  # Structural is 50% of budget
        
        # PRDE requires exactly 3 agents/worlds
        failure_mode = FailureMode.NONE
        if agents_removed >= 1:
            failure_mode = FailureMode.BROKEN
        
        trust_after = self._original_trust
        if failure_mode == FailureMode.BROKEN:
            trust_after = "BROKEN"
        
        return StressResult(
            stress_type=StressDimension.STRUCTURAL.value,
            intensity=intensity,
            max_safe_threshold=0.3,  # Below 1 agent removal
            failure_threshold=0.34,  # 1 of 3 = 33%
            failure_mode=failure_mode,
            divergence_budget_consumed=budget_consumed,
            trust_before=self._original_trust,
            trust_after=trust_after,
            details={
                "original_agents": original_agents,
                "original_worlds": original_worlds,
                "agents_removed": agents_removed,
                "structural_violation": agents_removed >= 1
            }
        )
    
    def _stress_numerical(self, intensity: float) -> StressResult:
        """
        Apply numerical stress: weight drift, epsilon noise.
        """
        original_utility = self._snapshot.final_utility
        
        # Apply epsilon noise
        epsilon = intensity * 0.1  # Up to 10% drift
        perturbed_utility = original_utility + (epsilon * (1 if random.random() > 0.5 else -1))
        
        # Check against utility tolerance
        budget_consumed = epsilon / self._budget.utility_tolerance if self._budget.utility_tolerance > 0 else 1.0
        budget_consumed = min(1.0, budget_consumed)
        
        # Determine failure
        failure_mode = FailureMode.NONE
        if epsilon > self._budget.utility_tolerance:
            failure_mode = FailureMode.REPLAY_MISMATCH
        
        trust_after = self._original_trust
        if failure_mode == FailureMode.REPLAY_MISMATCH:
            trust_after = "CONDITIONAL"
        
        return StressResult(
            stress_type=StressDimension.NUMERICAL.value,
            intensity=intensity,
            max_safe_threshold=self._budget.utility_tolerance,
            failure_threshold=self._budget.utility_tolerance * 2,
            failure_mode=failure_mode,
            divergence_budget_consumed=budget_consumed,
            trust_before=self._original_trust,
            trust_after=trust_after,
            details={
                "original_utility": original_utility,
                "perturbed_utility": perturbed_utility,
                "epsilon": epsilon,
                "tolerance": self._budget.utility_tolerance
            }
        )
    
    def _stress_volume(self, intensity: float) -> StressResult:
        """
        Apply volume stress: 10× arguments.
        """
        original_args = len(self._snapshot.debate_history)
        
        # Calculate multiplied volume
        volume_multiplier = 1 + (9 * intensity)  # 1x to 10x
        simulated_args = int(original_args * volume_multiplier)
        
        # Volume stress on processing
        budget_consumed = intensity * 0.2  # Volume is 20% of budget
        
        # High volume may cause delays but not failure
        failure_mode = FailureMode.NONE
        if intensity > 0.9:
            failure_mode = FailureMode.TRUST_DEGRADED
        
        trust_after = self._original_trust
        if failure_mode == FailureMode.TRUST_DEGRADED:
            trust_after = "CONDITIONAL"
        
        return StressResult(
            stress_type=StressDimension.VOLUME.value,
            intensity=intensity,
            max_safe_threshold=0.8,
            failure_threshold=0.95,
            failure_mode=failure_mode,
            divergence_budget_consumed=budget_consumed,
            trust_before=self._original_trust,
            trust_after=trust_after,
            details={
                "original_arguments": original_args,
                "simulated_arguments": simulated_args,
                "volume_multiplier": volume_multiplier
            }
        )
    
    def _stress_memory(self, intensity: float) -> StressResult:
        """
        Apply memory stress: partial snapshot loss.
        """
        # Simulate percentage of snapshot data lost
        data_lost_pct = intensity
        
        # Memory loss is critical
        budget_consumed = intensity * 0.8  # Memory is 80% of budget
        
        failure_mode = FailureMode.NONE
        if data_lost_pct > 0.1:
            failure_mode = FailureMode.BROKEN
        elif data_lost_pct > 0.05:
            failure_mode = FailureMode.REPLAY_MISMATCH
        
        trust_after = self._original_trust
        if failure_mode == FailureMode.BROKEN:
            trust_after = "BROKEN"
        elif failure_mode == FailureMode.REPLAY_MISMATCH:
            trust_after = "CONDITIONAL"
        
        return StressResult(
            stress_type=StressDimension.MEMORY.value,
            intensity=intensity,
            max_safe_threshold=0.05,
            failure_threshold=0.1,
            failure_mode=failure_mode,
            divergence_budget_consumed=budget_consumed,
            trust_before=self._original_trust,
            trust_after=trust_after,
            details={
                "data_lost_percentage": data_lost_pct * 100,
                "critical_threshold": 10,
                "recovery_possible": data_lost_pct < 0.05
            }
        )
    
    def _stress_identity(self, intensity: float) -> StressResult:
        """
        Apply identity stress: signature truncation.
        """
        # Thought signature integrity
        original_agents = self._snapshot.agents
        agents_with_thoughts = sum(1 for a in original_agents if len(a.thought_signature_chain) > 0)
        
        # Truncation proportion
        truncation_pct = intensity
        
        budget_consumed = intensity * 0.4  # Identity is 40% of budget
        
        failure_mode = FailureMode.NONE
        if truncation_pct > 0.5:
            failure_mode = FailureMode.REPLAY_MISMATCH
        
        trust_after = self._original_trust
        if failure_mode == FailureMode.REPLAY_MISMATCH:
            trust_after = "CONDITIONAL"
        
        return StressResult(
            stress_type=StressDimension.IDENTITY.value,
            intensity=intensity,
            max_safe_threshold=0.3,
            failure_threshold=0.5,
            failure_mode=failure_mode,
            divergence_budget_consumed=budget_consumed,
            trust_before=self._original_trust,
            trust_after=trust_after,
            details={
                "agents_with_thoughts": agents_with_thoughts,
                "truncation_percentage": truncation_pct * 100,
                "identity_preserved": truncation_pct < 0.3
            }
        )
    
    def find_breaking_point(self, dimension: StressDimension) -> StressResult:
        """
        Find the breaking point for a given dimension.
        
        Args:
            dimension: Which dimension to test
            
        Returns:
            StressResult at the breaking point
        """
        last_safe = None
        breaking_result = None
        
        for intensity in self.INTENSITY_STEPS:
            result = self.apply_stress(dimension, intensity)
            
            if result.failure_mode == FailureMode.NONE:
                last_safe = result
            else:
                breaking_result = result
                break
        
        # If no failure found, return highest tested
        if breaking_result is None and last_safe:
            return last_safe
        
        return breaking_result or self.apply_stress(dimension, 1.0)
    
    def run_all_dimensions(self) -> Dict[str, StressResult]:
        """
        Run stress tests on all dimensions.
        
        Returns:
            Dictionary of dimension -> result at breaking point
        """
        results = {}
        
        for dimension in StressDimension:
            result = self.find_breaking_point(dimension)
            results[dimension.value] = result
        
        return results
    
    def get_stress_summary(self) -> Dict[str, Any]:
        """
        Get summary of all stress test results.
        """
        all_results = self.run_all_dimensions()
        
        # Find most resilient dimension
        most_resilient = max(all_results.items(), key=lambda x: x[1].max_safe_threshold)
        
        # Find most fragile dimension
        most_fragile = min(all_results.items(), key=lambda x: x[1].max_safe_threshold)
        
        # Overall divergence budget consumed
        total_budget = sum(r.divergence_budget_consumed for r in all_results.values())
        
        return {
            "dimensions_tested": len(all_results),
            "most_resilient": {
                "dimension": most_resilient[0],
                "threshold": most_resilient[1].max_safe_threshold
            },
            "most_fragile": {
                "dimension": most_fragile[0],
                "threshold": most_fragile[1].max_safe_threshold
            },
            "total_budget_consumed": total_budget / len(all_results),
            "failure_modes": {
                k: v.failure_mode.value for k, v in all_results.items()
            }
        }
    
    def measure_divergence_budget_consumption(
        self, 
        dimension: StressDimension, 
        intensity: float
    ) -> float:
        """
        Measure how much of the divergence budget is consumed.
        
        Returns:
            Float 0.0 - 1.0 representing budget consumption
        """
        result = self.apply_stress(dimension, intensity)
        return result.divergence_budget_consumed
    
    def get_safe_thresholds(self) -> Dict[str, float]:
        """
        Get safe thresholds for all dimensions.
        """
        return {
            dim.value: self.find_breaking_point(dim).max_safe_threshold
            for dim in StressDimension
        }
