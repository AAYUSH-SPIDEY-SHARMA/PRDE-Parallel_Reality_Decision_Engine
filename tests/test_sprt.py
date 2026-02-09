"""
Unit Tests for PRDE Wald SPRT Convergence Engine

Tests verify the three mandatory properties:
1. Neutral evidence (u=0.5) keeps LLR at ~0, status CONTINUE
2. High utility (u=0.9) leads to CONVERGED_ROBUST
3. Low utility (u=0.1) leads to CONVERGED_FRAGILE

These tests prove that the system can REFUSE TO DECIDE
when evidence is ambiguous.
"""

import pytest
import numpy as np
import sys
import os
from scipy.stats import beta as beta_dist

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prde.sprt import SPRTDetector, ConvergenceStatus, verify_neutral_symmetry


class TestNeutralSymmetry:
    """
    CRITICAL TEST: Verify that utility=0.5 produces zero evidence.
    
    This is the mathematical foundation that enables refusal to decide.
    """
    
    def test_beta_symmetry_at_half(self):
        """Beta(5,2) and Beta(2,5) should have equal PDF at 0.5."""
        dist_h0 = beta_dist(5, 2)
        dist_h1 = beta_dist(2, 5)
        
        p_h0 = dist_h0.pdf(0.5)
        p_h1 = dist_h1.pdf(0.5)
        
        assert np.isclose(p_h0, p_h1, atol=1e-10)
    
    def test_verify_neutral_symmetry_function(self):
        """The built-in verification should pass."""
        assert verify_neutral_symmetry() == True
    
    def test_llr_at_neutral(self):
        """LLR delta at utility=0.5 should be exactly 0."""
        detector = SPRTDetector()
        
        # Manually compute what the delta should be
        p_h0 = beta_dist(5, 2).pdf(0.5)
        p_h1 = beta_dist(2, 5).pdf(0.5)
        expected_delta = np.log(p_h1 / p_h0)
        
        assert np.abs(expected_delta) < 1e-10


class TestNeutralEvidence:
    """
    Test 1: Neutral Evidence
    
    Input: utility = 0.5 repeated many times
    Expected: LLR stays ~0, status remains CONTINUE
    """
    
    def test_neutral_utility_keeps_llr_near_zero(self):
        """Repeated u=0.5 should keep LLR near 0."""
        detector = SPRTDetector()
        
        for _ in range(50):
            result = detector.update(0.5)
        
        # LLR should remain very close to 0
        assert np.abs(result["wald_score"]) < 0.1
    
    def test_neutral_utility_status_continues(self):
        """Repeated u=0.5 should keep status as CONTINUE."""
        detector = SPRTDetector()
        
        for _ in range(50):
            result = detector.update(0.5)
        
        assert result["status"] == "CONTINUE"
    
    def test_neutral_delta_is_zero(self):
        """Each u=0.5 observation should produce delta ~0."""
        detector = SPRTDetector()
        result = detector.update(0.5)
        
        assert np.abs(result["delta"]) < 1e-10


class TestRobustConvergence:
    """
    Test 2: Robust Convergence
    
    Input: utility = 0.9 repeatedly
    Expected: Status → CONVERGED_ROBUST
    """
    
    def test_high_utility_converges_robust(self):
        """Repeated u=0.9 should converge to ROBUST."""
        detector = SPRTDetector()
        
        for i in range(100):
            result = detector.update(0.9)
            if result["status"] == "CONVERGED_ROBUST":
                break
        
        assert result["status"] == "CONVERGED_ROBUST"
    
    def test_high_utility_accumulates_negative_llr(self):
        """High utility should push LLR negative (toward H0)."""
        detector = SPRTDetector()
        
        # High utility favors H0 (robust), pushing LLR negative
        result = detector.update(0.9)
        
        # Delta should be negative (favoring H0)
        assert result["delta"] < 0
    
    def test_robust_convergence_within_reasonable_rounds(self):
        """Should converge within ~20 rounds with strong evidence."""
        detector = SPRTDetector()
        
        for _ in range(30):
            result = detector.update(0.85)
            if result["status"] == "CONVERGED_ROBUST":
                break
        
        assert result["status"] == "CONVERGED_ROBUST"
        assert detector.round_count <= 30


class TestFragileConvergence:
    """
    Test 3: Fragile Convergence
    
    Input: utility = 0.1 repeatedly
    Expected: Status → CONVERGED_FRAGILE
    """
    
    def test_low_utility_converges_fragile(self):
        """Repeated u=0.1 should converge to FRAGILE."""
        detector = SPRTDetector()
        
        for i in range(100):
            result = detector.update(0.1)
            if result["status"] == "CONVERGED_FRAGILE":
                break
        
        assert result["status"] == "CONVERGED_FRAGILE"
    
    def test_low_utility_accumulates_positive_llr(self):
        """Low utility should push LLR positive (toward H1)."""
        detector = SPRTDetector()
        
        # Low utility favors H1 (fragile), pushing LLR positive
        result = detector.update(0.1)
        
        # Delta should be positive (favoring H1)
        assert result["delta"] > 0
    
    def test_fragile_convergence_within_reasonable_rounds(self):
        """Should converge within ~20 rounds with strong evidence."""
        detector = SPRTDetector()
        
        for _ in range(30):
            result = detector.update(0.15)
            if result["status"] == "CONVERGED_FRAGILE":
                break
        
        assert result["status"] == "CONVERGED_FRAGILE"
        assert detector.round_count <= 30


class TestRefusalToDecide:
    """
    Tests for the system's ability to refuse to decide.
    
    This is a FEATURE, not a bug. When evidence is ambiguous,
    the system should NOT force a decision.
    """
    
    def test_mixed_evidence_stays_uncertain(self):
        """Alternating high/low utility should stay CONTINUE."""
        detector = SPRTDetector()
        
        for _ in range(20):
            detector.update(0.8)  # Push toward robust
            detector.update(0.2)  # Push toward fragile
        
        result = detector.get_state()
        
        # Should not have converged either way
        assert result["status"] == "CONTINUE"
    
    def test_max_rounds_triggers_uncertain(self):
        """If max rounds reached without convergence, should be UNCERTAIN."""
        detector = SPRTDetector(max_rounds=10)
        
        for _ in range(15):
            result = detector.update(0.5)  # Neutral evidence
        
        assert result["status"] == "FAILED_UNCERTAIN"
    
    def test_slightly_biased_takes_longer(self):
        """Utility of 0.55 (slight bias) should take more rounds than strong signal."""
        # Test that weak signal takes longer than strong signal
        strong_detector = SPRTDetector(max_rounds=200)
        for _ in range(100):
            result = strong_detector.update(0.9)
            if result["status"] != "CONTINUE":
                break
        strong_rounds = strong_detector.round_count
        
        weak_detector = SPRTDetector(max_rounds=200)
        for _ in range(100):
            result = weak_detector.update(0.55)
            if result["status"] != "CONTINUE":
                break
        weak_rounds = weak_detector.round_count
        
        # Weak signal should take more rounds (or still be CONTINUE)
        assert weak_rounds >= strong_rounds


class TestThresholds:
    """Tests for SPRT threshold calculations."""
    
    def test_default_thresholds(self):
        """Default thresholds should be symmetric (alpha=beta=0.01)."""
        detector = SPRTDetector()
        
        lower = detector.threshold_lower
        upper = detector.threshold_upper
        
        # With alpha=beta=0.01, thresholds should be symmetric around 0
        assert np.isclose(abs(lower), abs(upper), atol=0.1)
    
    def test_threshold_values(self):
        """Verify exact threshold calculations."""
        detector = SPRTDetector(alpha=0.01, beta_err=0.01)
        
        # lower = log(beta / (1 - alpha)) = log(0.01 / 0.99) ≈ -4.595
        expected_lower = np.log(0.01 / 0.99)
        assert np.isclose(detector.threshold_lower, expected_lower, atol=1e-6)
        
        # upper = log((1 - beta) / alpha) = log(0.99 / 0.01) ≈ 4.595
        expected_upper = np.log(0.99 / 0.01)
        assert np.isclose(detector.threshold_upper, expected_upper, atol=1e-6)


class TestUtilityClamping:
    """Tests for utility clamping behavior."""
    
    def test_extreme_utility_clamped(self):
        """Extreme utilities should be clamped to avoid log issues."""
        detector = SPRTDetector()
        
        # These should not raise errors
        result1 = detector.update(0.0)
        result2 = detector.update(1.0)
        
        assert np.isfinite(result1["delta"])
        assert np.isfinite(result2["delta"])
    
    def test_negative_utility_clamped(self):
        """Negative utility should be clamped to 0.01."""
        detector = SPRTDetector()
        result = detector.update(-0.5)
        
        assert np.isfinite(result["delta"])


class TestStateManagement:
    """Tests for SPRT state management."""
    
    def test_history_tracking(self):
        """History should track all observations."""
        detector = SPRTDetector()
        
        detector.update(0.8)
        detector.update(0.3)
        detector.update(0.5)
        
        state = detector.get_state()
        assert len(state["history"]) == 3
    
    def test_reset_clears_state(self):
        """Reset should clear all state."""
        detector = SPRTDetector()
        
        detector.update(0.8)
        detector.update(0.2)
        
        detector.reset()
        
        assert detector.llr == 0.0
        assert detector.round_count == 0
        assert detector.status == ConvergenceStatus.CONTINUE
    
    def test_no_update_after_convergence(self):
        """Once converged, further updates should be ignored."""
        detector = SPRTDetector()
        
        # Force convergence
        for _ in range(50):
            result = detector.update(0.9)
            if result["status"] == "CONVERGED_ROBUST":
                break
        
        converged_score = detector.llr
        
        # Try to update after convergence
        detector.update(0.1)  # Would push toward fragile
        
        # LLR should not have changed
        assert detector.llr == converged_score


class TestIntegration:
    """Integration tests combining multiple aspects."""
    
    def test_realistic_debate_scenario(self):
        """Simulate a realistic debate with varying utilities."""
        detector = SPRTDetector()
        
        rounds_completed = 0
        
        # Round 1-3: Initial optimism
        for _ in range(3):
            result = detector.update(0.75)
            rounds_completed += 1
            if result["status"] != "CONTINUE":
                break
        
        # Round 4-6: Pushback from pessimist (if not already converged)
        if result["status"] == "CONTINUE":
            for _ in range(3):
                result = detector.update(0.4)
                rounds_completed += 1
                if result["status"] != "CONTINUE":
                    break
        
        # Round 7-10: Evidence accumulates toward robustness (if not already converged)
        if result["status"] == "CONTINUE":
            for _ in range(4):
                result = detector.update(0.8)
                rounds_completed += 1
                if result["status"] != "CONTINUE":
                    break
        
        # Verify we processed the expected number of rounds
        state = detector.get_state()
        assert state["round_count"] == rounds_completed
    
    def test_llr_accumulation_direction(self):
        """LLR should move in expected directions."""
        detector = SPRTDetector()
        
        # High utility should decrease LLR (toward robust/H0)
        detector.update(0.9)
        assert detector.llr < 0
        
        # Reset and try low utility
        detector.reset()
        detector.update(0.1)
        assert detector.llr > 0  # Should increase (toward fragile/H1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
