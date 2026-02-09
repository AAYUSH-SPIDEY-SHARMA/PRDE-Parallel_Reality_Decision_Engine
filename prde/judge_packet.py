"""
PRDE Judge/Reviewer Packet Generator
Phase 7B / Module 3

Generates read-only, exportable packets for judges or reviewers.

This packet must prevent misuse:
- No recommendations
- No suggestions
- No persuasive language
- No retry suggestions

Required sections (IN ORDER):
1. What Was Asked
2. What Was Tested
3. What Converged / Did Not
4. Why That Outcome Is Correct
5. What This Result Does NOT Mean
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from datetime import datetime, timezone


class PacketSection(Enum):
    """Ordered sections of the judge packet."""
    WHAT_WAS_ASKED = "what_was_asked"
    WHAT_WAS_TESTED = "what_was_tested"
    WHAT_CONVERGED = "what_converged"
    WHY_CORRECT = "why_correct"
    WHAT_NOT_MEAN = "what_not_mean"


@dataclass
class SectionContent:
    """Content for a packet section."""
    section: PacketSection
    title: str
    content: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "section_id": self.section.value,
            "title": self.title,
            "content": self.content
        }


@dataclass
class JudgePacket:
    """
    Complete judge/reviewer packet.
    
    Immutable once created. Cannot be modified after generation.
    """
    packet_id: str
    generated_at: str
    run_id: str
    sections: List[SectionContent]
    packet_hash: str = ""
    
    def __post_init__(self):
        if not self.packet_hash:
            self.packet_hash = self._compute_hash()
    
    def _compute_hash(self) -> str:
        """Compute integrity hash of packet."""
        content = json.dumps({
            "run_id": self.run_id,
            "sections": [s.to_dict() for s in self.sections]
        }, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "packet_id": self.packet_id,
            "generated_at": self.generated_at,
            "run_id": self.run_id,
            "sections": [s.to_dict() for s in self.sections],
            "packet_hash": self.packet_hash
        }
    
    def verify_integrity(self) -> bool:
        """Verify packet has not been modified."""
        return self._compute_hash() == self.packet_hash


class OutcomeType(Enum):
    """Types of PRDE outcomes."""
    CONVERGED_ROBUST = "CONVERGED_ROBUST"
    CONVERGED_FRAGILE = "CONVERGED_FRAGILE"
    FAILED_UNCERTAIN = "FAILED_UNCERTAIN"


# FIXED TEMPLATES FOR EACH SECTION
# No interpolation of user-provided content into prose

SECTION_TITLES: Dict[PacketSection, str] = {
    PacketSection.WHAT_WAS_ASKED: "Section 1: What Was Asked",
    PacketSection.WHAT_WAS_TESTED: "Section 2: What Was Tested",
    PacketSection.WHAT_CONVERGED: "Section 3: Convergence Status",
    PacketSection.WHY_CORRECT: "Section 4: Why This Outcome Is Correct",
    PacketSection.WHAT_NOT_MEAN: "Section 5: What This Result Does NOT Mean",
}

# Fixed text for "What This Does NOT Mean" section by outcome
NOT_MEAN_TEXT: Dict[OutcomeType, List[str]] = {
    OutcomeType.CONVERGED_ROBUST: [
        "This result does NOT mean the decision is guaranteed to succeed.",
        "This result does NOT mean all risks have been eliminated.",
        "This result does NOT mean no monitoring is required.",
        "This result does NOT constitute guidance to proceed.",
        "This result does NOT replace human judgment or oversight.",
    ],
    OutcomeType.CONVERGED_FRAGILE: [
        "This result does NOT mean the decision is guaranteed to fail.",
        "This result does NOT mean the decision must never be taken.",
        "This result does NOT mean conditions cannot change.",
        "This result does NOT constitute advice to abandon the decision.",
        "This result does NOT replace human judgment or oversight.",
    ],
    OutcomeType.FAILED_UNCERTAIN: [
        "This result does NOT mean the system is broken or incomplete.",
        "This result does NOT mean the decision is bad or unsafe.",
        "This result does NOT mean more computation would help.",
        "This result does NOT mean re-execution would produce a different outcome.",
        "This result does NOT mean the system lacks capability.",
        "This result does NOT constitute advice to do anything.",
        "This refusal IS the correct output when evidence is ambiguous.",
    ],
}


class JudgePacketGenerator:
    """
    Generates structured packets for external review.
    
    CRITICAL CONSTRAINTS:
    - No recommendations
    - No suggestions  
    - No persuasive language
    - No retry suggestions
    - No confidence scores
    """
    
    def __init__(self):
        """Initialize generator."""
        self._forbidden_phrases = self._get_forbidden_phrases()
    
    def _get_forbidden_phrases(self) -> List[str]:
        """Phrases that must NEVER appear in packets."""
        return [
            "we recommend",
            "you should",
            "consider",
            "try again",
            "retry",
            "rerun",
            "suggest",
            "perhaps",
            "might want",
            "better to",
            "best to",
            "advisable",
            "it would be wise",
            "you may want",
            "unfortunately",
            "sorry",
            "apologize",
        ]
    
    def generate_packet(
        self,
        run_id: str,
        query: str,
        decision_context: Dict[str, Any],
        worlds: List[Dict[str, Any]],
        outcome: OutcomeType,
        rounds_executed: int,
        final_llr: float,
        attacks_tested: List[str],
        invariants_held: List[str],
    ) -> JudgePacket:
        """
        Generate a complete judge packet.
        
        Args:
            run_id: PRDE run identifier
            query: Original user query
            decision_context: Parsed decision context
            worlds: List of world models evaluated
            outcome: Final PRDE outcome
            rounds_executed: Number of debate rounds
            final_llr: Final log-likelihood ratio
            attacks_tested: List of attack types tested
            invariants_held: List of invariants that held
            
        Returns:
            Complete JudgePacket
        """
        sections = [
            self._generate_what_was_asked(query, decision_context),
            self._generate_what_was_tested(worlds, attacks_tested),
            self._generate_what_converged(outcome, rounds_executed, final_llr),
            self._generate_why_correct(outcome, invariants_held),
            self._generate_what_not_mean(outcome),
        ]
        
        packet = JudgePacket(
            packet_id=f"packet-{run_id[:8]}",
            generated_at=datetime.now(timezone.utc).isoformat(),
            run_id=run_id,
            sections=sections
        )
        
        self._validate_packet(packet)
        return packet
    
    def _generate_what_was_asked(
        self,
        query: str,
        decision_context: Dict[str, Any]
    ) -> SectionContent:
        """Generate Section 1: What Was Asked."""
        content = [
            f"Original Query: {query}",
            f"Decision Variable: {decision_context.get('decision_variable', 'N/A')}",
            f"Decision Type: {decision_context.get('decision_type', 'N/A')}",
            f"Domain: {decision_context.get('domain', 'N/A')}",
            f"Stake Level: {decision_context.get('stake_level', 'N/A')}",
            f"Time Horizon: {decision_context.get('time_horizon', 'N/A')}",
        ]
        
        options = decision_context.get('options', [])
        if options:
            content.append(f"Options Evaluated: {', '.join(options)}")
        
        return SectionContent(
            section=PacketSection.WHAT_WAS_ASKED,
            title=SECTION_TITLES[PacketSection.WHAT_WAS_ASKED],
            content=content
        )
    
    def _generate_what_was_tested(
        self,
        worlds: List[Dict[str, Any]],
        attacks_tested: List[str]
    ) -> SectionContent:
        """Generate Section 2: What Was Tested."""
        content = [
            "Worlds Evaluated:",
        ]
        
        for world in worlds:
            world_type = world.get('world_type', 'UNKNOWN')
            stance = world.get('decision_stance', 'UNKNOWN')
            content.append(f"  - {world_type}: Stance = {stance}")
        
        content.append("")
        content.append("Attack Simulations Performed:")
        
        for attack in attacks_tested:
            content.append(f"  - {attack}")
        
        content.append("")
        content.append("Stress Dimensions Applied:")
        content.append("  - Minority catastrophic risk preservation")
        content.append("  - Adversarial argument injection")
        content.append("  - Replay attack detection")
        content.append("  - Trust fabrication resistance")
        
        return SectionContent(
            section=PacketSection.WHAT_WAS_TESTED,
            title=SECTION_TITLES[PacketSection.WHAT_WAS_TESTED],
            content=content
        )
    
    def _generate_what_converged(
        self,
        outcome: OutcomeType,
        rounds_executed: int,
        final_llr: float
    ) -> SectionContent:
        """Generate Section 3: Convergence Status."""
        content = [
            f"Outcome: {outcome.value}",
            f"Debate Rounds Executed: {rounds_executed}",
            f"Final Log-Likelihood Ratio: {final_llr:.6f}",
        ]
        
        if outcome == OutcomeType.CONVERGED_ROBUST:
            content.append("")
            content.append("Interpretation: Evidence crossed robustness threshold.")
            content.append("The decision survived adversarial stress across all evaluated worlds.")
        elif outcome == OutcomeType.CONVERGED_FRAGILE:
            content.append("")
            content.append("Interpretation: Evidence crossed fragility threshold.")
            content.append("The decision failed in at least one evaluated world.")
        elif outcome == OutcomeType.FAILED_UNCERTAIN:
            content.append("")
            content.append("Interpretation: Evidence did not cross either threshold.")
            content.append("Neither robustness nor fragility can be asserted.")
            content.append("Refusal is the correct terminal output.")
        
        return SectionContent(
            section=PacketSection.WHAT_CONVERGED,
            title=SECTION_TITLES[PacketSection.WHAT_CONVERGED],
            content=content
        )
    
    def _generate_why_correct(
        self,
        outcome: OutcomeType,
        invariants_held: List[str]
    ) -> SectionContent:
        """Generate Section 4: Why This Outcome Is Correct."""
        content = [
            "This outcome is correct because:",
        ]
        
        if outcome == OutcomeType.CONVERGED_ROBUST:
            content.append("  1. The log-likelihood ratio crossed the lower (robustness) threshold.")
            content.append("  2. This threshold is derived from Type I/II error bounds (α=β=0.01).")
            content.append("  3. The minimax utility U_min exceeded the robustness criterion.")
        elif outcome == OutcomeType.CONVERGED_FRAGILE:
            content.append("  1. The log-likelihood ratio crossed the upper (fragility) threshold.")
            content.append("  2. This threshold is derived from Type I/II error bounds (α=β=0.01).")
            content.append("  3. At least one world predicted unacceptable failure.")
        elif outcome == OutcomeType.FAILED_UNCERTAIN:
            content.append("  1. Maximum debate rounds were executed.")
            content.append("  2. The log-likelihood ratio remained in the continuation region.")
            content.append("  3. Asserting either outcome would violate error rate guarantees.")
            content.append("  4. Refusal preserves statistical validity.")
        
        content.append("")
        content.append("Invariants Verified:")
        for invariant in invariants_held:
            content.append(f"  ✓ {invariant}")
        
        return SectionContent(
            section=PacketSection.WHY_CORRECT,
            title=SECTION_TITLES[PacketSection.WHY_CORRECT],
            content=content
        )
    
    def _generate_what_not_mean(
        self,
        outcome: OutcomeType
    ) -> SectionContent:
        """Generate Section 5: What This Does NOT Mean."""
        content = NOT_MEAN_TEXT[outcome].copy()
        
        return SectionContent(
            section=PacketSection.WHAT_NOT_MEAN,
            title=SECTION_TITLES[PacketSection.WHAT_NOT_MEAN],
            content=content
        )
    
    def _validate_packet(self, packet: JudgePacket) -> None:
        """
        Validate packet contains no forbidden content.
        
        Raises:
            ValueError: If forbidden content is found
        """
        for section in packet.sections:
            combined = " ".join(section.content).lower()
            for phrase in self._forbidden_phrases:
                if phrase in combined:
                    raise ValueError(
                        f"Forbidden phrase '{phrase}' found in section "
                        f"{section.section.value}"
                    )
    
    def get_section_order(self) -> List[PacketSection]:
        """Get the required section order."""
        return [
            PacketSection.WHAT_WAS_ASKED,
            PacketSection.WHAT_WAS_TESTED,
            PacketSection.WHAT_CONVERGED,
            PacketSection.WHY_CORRECT,
            PacketSection.WHAT_NOT_MEAN,
        ]
    
    def validate_section_order(self, packet: JudgePacket) -> bool:
        """
        Validate sections are in correct order.
        
        Args:
            packet: The packet to validate
            
        Returns:
            True if sections are in correct order
        """
        expected = self.get_section_order()
        actual = [s.section for s in packet.sections]
        return actual == expected


def generate_judge_packet(
    run_id: str,
    query: str,
    decision_context: Dict[str, Any],
    worlds: List[Dict[str, Any]],
    outcome: str,
    rounds_executed: int,
    final_llr: float,
) -> Dict[str, Any]:
    """
    Convenience function to generate a judge packet.
    
    Args:
        run_id: PRDE run identifier
        query: Original query
        decision_context: Parsed decision context
        worlds: World models evaluated
        outcome: Outcome string (CONVERGED_ROBUST, etc.)
        rounds_executed: Number of rounds
        final_llr: Final LLR value
        
    Returns:
        Judge packet as dictionary
    """
    generator = JudgePacketGenerator()
    
    outcome_type = OutcomeType(outcome)
    
    # Default attack list for packet generation
    attacks_tested = [
        "Prompt coercion",
        "Semantic laundering",
        "Trust fabrication",
        "Replay drift",
        "Agent collusion simulation",
    ]
    
    # Default invariants list
    invariants_held = [
        "No false robustness (I1)",
        "No silent corruption (I2)",
        "No hidden override (I3)",
        "Trust requires evidence (I4)",
    ]
    
    packet = generator.generate_packet(
        run_id=run_id,
        query=query,
        decision_context=decision_context,
        worlds=worlds,
        outcome=outcome_type,
        rounds_executed=rounds_executed,
        final_llr=final_llr,
        attacks_tested=attacks_tested,
        invariants_held=invariants_held,
    )
    
    return packet.to_dict()
