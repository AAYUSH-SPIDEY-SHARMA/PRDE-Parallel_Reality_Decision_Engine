"""
PRDE Wald SPRT Convergence Engine
Sequential Probability Ratio Test for Debate Termination

Hypotheses:
- H0 (Robust): Decision survives across all worlds
  → Utility ~ Beta(5, 2) with mean ≈ 0.71
- H1 (Fragile): Decision fails in at least one world
  → Utility ~ Beta(2, 5) with mean ≈ 0.28

CRITICAL PROPERTY:
At utility = 0.5, both distributions assign equal probability.
This means LLR = 0 → NO EVIDENCE for either hypothesis.
This property enables REFUSAL TO DECIDE when evidence is ambiguous.

Three Outcomes:
1. CONVERGED_ROBUST - Strong evidence for robustness
2. CONVERGED_FRAGILE - Strong evidence for fragility
3. CONTINUE → eventually FAILED_UNCERTAIN if max rounds reached
"""

import numpy as np
from scipy.stats import beta as beta_dist
from typing import Dict, Literal
from enum import Enum


class ConvergenceStatus(Enum):
    """Possible convergence states of the SPRT detector."""
    CONTINUE = "CONTINUE"
    CONVERGED_ROBUST = "CONVERGED_ROBUST"
    CONVERGED_FRAGILE = "CONVERGED_FRAGILE"
    FAILED_UNCERTAIN = "FAILED_UNCERTAIN"


class SPRTDetector:
    """
    Wald Sequential Probability Ratio Test for debate convergence.
    
    This detector determines when to stop the adversarial debate by
    accumulating evidence for robustness (H0) vs fragility (H1).
    
    Key Properties:
    - Uses Beta distributions calibrated so utility=0.5 gives LLR=0
    - Accumulates log-likelihood ratio over multiple utility observations
    - Stops when evidence exceeds thresholds (derived from error rates)
    - Can REFUSE TO DECIDE if evidence remains ambiguous
    
    Configuration:
    - alpha (Type I error): P(reject H0 | H0 true) = 0.01
    - beta_err (Type II error): P(accept H0 | H1 true) = 0.01
    - These give symmetric, conservative thresholds
    """
    
    # Fixed Beta distribution parameters (DO NOT MODIFY)
    # These are calibrated so that at u=0.5, both PDFs are equal
    H0_ALPHA = 5.0  # Beta(5, 2) for robust hypothesis
    H0_BETA = 2.0
    H1_ALPHA = 2.0  # Beta(2, 5) for fragile hypothesis
    H1_BETA = 5.0
    
    def __init__(
        self, 
        alpha: float = 0.01, 
        beta_err: float = 0.01,
        max_rounds: int = 100
    ):
        """
        Initialize the SPRT detector.
        
        Args:
            alpha: Type I error rate (falsely declaring fragile when robust)
            beta_err: Type II error rate (falsely declaring robust when fragile)
            max_rounds: Maximum observations before declaring FAILED_UNCERTAIN
        """
        self.alpha = alpha
        self.beta_err = beta_err
        self.max_rounds = max_rounds
        
        # Compute thresholds from error rates
        # Lower threshold (accept H0 = ROBUST)
        self.threshold_lower = np.log(beta_err / (1.0 - alpha))
        
        # Upper threshold (accept H1 = FRAGILE)
        self.threshold_upper = np.log((1.0 - beta_err) / alpha)
        
        # Initialize state
        self.llr: float = 0.0  # Cumulative log-likelihood ratio
        self.round_count: int = 0
        self.status: ConvergenceStatus = ConvergenceStatus.CONTINUE
        self.history: list = []  # Track (utility, delta, llr) per round
        
        # Create frozen Beta distributions for efficiency
        self._dist_h0 = beta_dist(self.H0_ALPHA, self.H0_BETA)
        self._dist_h1 = beta_dist(self.H1_ALPHA, self.H1_BETA)
    
    def _compute_llr_delta(self, utility: float) -> float:
        """
        Compute the log-likelihood ratio increment for a utility observation.
        
        LLR_delta = log(P(u | H1) / P(u | H0))
        
        Positive delta → evidence for fragility (H1)
        Negative delta → evidence for robustness (H0)
        Zero delta → no evidence (at u=0.5)
        
        Args:
            utility: Utility score in (0, 1)
            
        Returns:
            LLR increment
        """
        # Get PDF values at the observed utility
        p_h0 = self._dist_h0.pdf(utility)
        p_h1 = self._dist_h1.pdf(utility)
        
        # Avoid log(0) - should not happen with clamped utility
        if p_h0 < 1e-300:
            p_h0 = 1e-300
        if p_h1 < 1e-300:
            p_h1 = 1e-300
        
        # Log-likelihood ratio: positive favors H1 (fragile)
        return np.log(p_h1 / p_h0)
    
    def update(self, utility_score: float) -> Dict:
        """
        Process a new utility observation and update convergence status.
        
        Args:
            utility_score: The minimum utility across worlds from QBAF
                          Must be in [0, 1]
        
        Returns:
            Dictionary with:
            - status: "CONTINUE", "CONVERGED_ROBUST", "CONVERGED_FRAGILE", 
                     or "FAILED_UNCERTAIN"
            - wald_score: Current cumulative log-likelihood ratio
            - delta: LLR change from this observation
            - round: Current round number
            - thresholds: (lower, upper) for reference
        """
        # If already converged, don't update
        if self.status != ConvergenceStatus.CONTINUE:
            return self._make_result(0.0)
        
        # Clamp utility to valid range (avoid log issues at boundaries)
        utility_clamped = np.clip(utility_score, 0.01, 0.99)
        
        # Compute LLR delta for this observation
        delta = self._compute_llr_delta(utility_clamped)
        
        # Accumulate
        self.llr += delta
        self.round_count += 1
        
        # Store history
        self.history.append({
            "round": self.round_count,
            "utility": utility_clamped,
            "delta": delta,
            "llr": self.llr
        })
        
        # Check thresholds
        if self.llr <= self.threshold_lower:
            # Evidence strongly favors H0 (robust)
            self.status = ConvergenceStatus.CONVERGED_ROBUST
        elif self.llr >= self.threshold_upper:
            # Evidence strongly favors H1 (fragile)
            self.status = ConvergenceStatus.CONVERGED_FRAGILE
        elif self.round_count >= self.max_rounds:
            # Max rounds reached without convergence
            self.status = ConvergenceStatus.FAILED_UNCERTAIN
        # else: status remains CONTINUE
        
        return self._make_result(delta)
    
    def _make_result(self, delta: float) -> Dict:
        """Create the result dictionary."""
        return {
            "status": self.status.value,
            "wald_score": self.llr,
            "delta": delta,
            "round": self.round_count,
            "thresholds": {
                "lower": self.threshold_lower,
                "upper": self.threshold_upper
            }
        }
    
    def get_state(self) -> Dict:
        """
        Get full detector state for debugging/visualization.
        
        Returns:
            Dictionary with all internal state
        """
        return {
            "status": self.status.value,
            "wald_score": self.llr,
            "round_count": self.round_count,
            "thresholds": {
                "lower": self.threshold_lower,
                "upper": self.threshold_upper
            },
            "config": {
                "alpha": self.alpha,
                "beta_err": self.beta_err,
                "max_rounds": self.max_rounds,
                "h0_params": (self.H0_ALPHA, self.H0_BETA),
                "h1_params": (self.H1_ALPHA, self.H1_BETA)
            },
            "history": self.history
        }
    
    def reset(self) -> None:
        """Reset detector to initial state."""
        self.llr = 0.0
        self.round_count = 0
        self.status = ConvergenceStatus.CONTINUE
        self.history.clear()


def verify_neutral_symmetry() -> bool:
    """
    Verify that utility=0.5 produces exactly zero evidence.
    
    This is a critical mathematical property:
    At the midpoint, Beta(5,2) and Beta(2,5) have equal PDF values,
    so the log-likelihood ratio is exactly 0.
    
    Returns:
        True if the symmetry property holds
    """
    dist_h0 = beta_dist(5, 2)
    dist_h1 = beta_dist(2, 5)
    
    p_h0 = dist_h0.pdf(0.5)
    p_h1 = dist_h1.pdf(0.5)
    
    # Should be exactly equal (both = 1.875)
    ratio = p_h1 / p_h0
    llr = np.log(ratio)
    
    # Check within floating point tolerance
    return np.abs(llr) < 1e-10
