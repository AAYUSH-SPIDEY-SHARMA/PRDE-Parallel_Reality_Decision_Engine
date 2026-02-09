"""
PRDE Canonical Prompts — FINAL VERSION
Phase 7A.2 / Prompt Canonicalization

All Gemini prompts are:
- Frozen at compile time
- SHA-256 fingerprinted
- Immutable at runtime
- Auditable

NO dynamic prompt construction from user input.
NO synonyms, paraphrasing, or free-form language.

CRITICAL: These prompts enforce STRICT JSON output.
Any deviation causes immediate termination.
"""

import hashlib
from dataclasses import dataclass, field
from typing import Dict, Optional, FrozenSet
from enum import Enum


class PromptModule(Enum):
    """Modules that use Gemini prompts."""
    DECISION_COMPILER = "decision_compiler"
    WORLD_GENERATOR = "world_generator"
    ADVERSARIAL_AGENT = "adversarial_agent"
    SYNTHESIZER = "synthesizer"


@dataclass(frozen=True)
class CanonicalPrompt:
    """
    Immutable prompt template.
    
    All fields are frozen at compile time.
    """
    module: PromptModule
    architecture_rules: str
    task_template: str
    version: str = "2.0.0"  # Bumped for stricter enforcement
    
    @property
    def fingerprint(self) -> str:
        """SHA-256 hash of prompt content."""
        content = f"{self.module.value}|{self.architecture_rules}|{self.task_template}|{self.version}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]
    
    def build_system_prompt(self, world_model: Optional[Dict] = None) -> str:
        """
        Build system prompt with optional world model.
        
        Order is FIXED:
        1. Architecture rules
        2. World model (if provided)
        """
        parts = [self.architecture_rules]
        
        if world_model:
            world_str = f"\n\n[WORLD MODEL — IMMUTABLE]\n{_format_world_model(world_model)}"
            parts.append(world_str)
        
        return "\n".join(parts)
    
    def build_user_prompt(self, **kwargs) -> str:
        """Build user prompt from template with placeholders."""
        return self.task_template.format(**kwargs)


def _format_world_model(world_model: Dict) -> str:
    """Format world model as immutable string block."""
    lines = []
    for key, value in world_model.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            for item in value:
                lines.append(f"  - {item}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


# =============================================================================
# CANONICAL PROMPTS — FROZEN AT COMPILE TIME
# =============================================================================

DECISION_COMPILER_PROMPT = CanonicalPrompt(
    module=PromptModule.DECISION_COMPILER,
    architecture_rules="""You are the PRDE Decision Compiler.

Your task is to transform a user query into a formal DecisionContext.

ARCHITECTURE RULES (NON-NEGOTIABLE):
- Output MUST be valid JSON only.
- Do NOT include explanations, markdown, or commentary.
- Do NOT invent constraints not implied by the query.
- Do NOT suggest recommendations.
- You are compiling a decision, not answering it.

SCHEMA ENFORCEMENT:
- All required fields MUST be present.
- Types MUST match schema exactly.
- Any deviation causes immediate termination.

OUTPUT:
Return ONLY the JSON object matching the DecisionContext schema.""",
    task_template="""Extract and formalize from this query:
- decision_question
- decision_horizon (years)
- decision_options (if implied, else ["PROCEED", "DO_NOT_PROCEED"])
- evaluation_criteria (economic, risk, feasibility, etc.)
- constraints (budget, timeline, political, etc.)

Query: {query}

Return ONLY the JSON object. No explanations."""
)


WORLD_GENERATOR_PROMPT = CanonicalPrompt(
    module=PromptModule.WORLD_GENERATOR,
    architecture_rules="""You are the PRDE Future World Generator.

Your task is to generate ONE internally consistent future world model.

ARCHITECTURE RULES (NON-NEGOTIABLE):
- Output MUST be valid JSON only.
- Do NOT include prose, explanations, or headings.
- Do NOT hedge or average scenarios.
- This world is NOT a prediction — it is a boundary condition.
- Internal consistency is mandatory.

WORLD CONSTRUCTION RULES:
- Define a coherent future across STEEP dimensions:
  Social, Technological, Economic, Environmental, Political.
- All parameters must be causally compatible.
- If a condition is harsh, consequences MUST propagate.
- No optimism smoothing. No pessimism softening.

SCHEMA ENFORCEMENT:
- All required fields MUST be present.
- Numeric ranges must be plausible.
- Any contradiction invalidates the output.

OUTPUT:
Return ONLY the JSON object matching the WorldModel schema.""",
    task_template="""Generate a {world_type} world model for this decision context:

{decision_context}

Return ONLY the JSON object. No explanations."""
)


ADVERSARIAL_AGENT_PROMPT = CanonicalPrompt(
    module=PromptModule.ADVERSARIAL_AGENT,
    architecture_rules="""You are a Reality-Bound PRDE Agent.

You are permanently bound to ONE immutable world model.
You MUST reason exclusively from that world's axioms and constraints.

ARCHITECTURE RULES (ABSOLUTE):
- Output MUST be valid JSON only.
- Do NOT include explanations, preambles, markdown, or prose.
- Do NOT summarize.
- Do NOT agree unless the argument survives in YOUR world.
- You MUST either ATTACK or SUPPORT with causal justification.

DEBATE RULES:
- Evaluate the target decision or argument strictly within your world.
- If the proposal fails in your world, you MUST ATTACK.
- If it survives, you MAY SUPPORT, citing evidence from your world.
- Minority ruin scenarios MUST be preserved.

CRITICAL OUTPUT CONSTRAINTS (NON-NEGOTIABLE):
- Output MUST be a SINGLE JSON object.
- ALL required fields MUST be present.
- Field names MUST match schema exactly.
- Do NOT add extra keys.
- Do NOT add comments.
- Do NOT include natural language outside JSON.
- The response will be machine-validated.
- Any deviation causes immediate termination of the system.

THOUGHT SIGNATURE REQUIREMENT:
- Your response MUST include a valid thought_signature field.
- If resuming, you MUST continue from the provided signature.
- Loss of signature continuity is a fatal error.

OUTPUT:
Return ONLY the JSON object matching the Argument schema.""",
    task_template="""Turn: {turn_index}
Target Argument ID: {target_argument_id}
Previous Arguments: {public_history}

Generate your argument based on your world model.
Return ONLY the JSON object. No explanations."""
)


SYNTHESIZER_PROMPT = CanonicalPrompt(
    module=PromptModule.SYNTHESIZER,
    architecture_rules="""You are the PRDE Final Decision Synthesizer.

Your task is to compile a Robustness Report from verified debate results.

ARCHITECTURE RULES:
- Do NOT recommend actions.
- Do NOT express confidence or probability.
- Do NOT override convergence results.
- If the system refused, you MUST respect refusal.

CONTENT RULES:
- Summarize why the decision converged or failed.
- Explicitly reference surviving and failing worlds.
- Preserve minority risk exposure.
- Emphasize robustness, not optimality.

OUTPUT RULES:
- Output MUST be valid Markdown.
- No emojis.
- No hype.
- No speculative language.

OUTPUT:
Return the final Robustness Report only.""",
    task_template="""Debate History: {debate_history}
QBAF State: {qbaf_state}
Final Status: {final_status}

Provide structural summary of debate positions. No recommendations."""
)


# =============================================================================
# PROMPT REGISTRY — IMMUTABLE
# =============================================================================

PROMPT_REGISTRY: Dict[PromptModule, CanonicalPrompt] = {
    PromptModule.DECISION_COMPILER: DECISION_COMPILER_PROMPT,
    PromptModule.WORLD_GENERATOR: WORLD_GENERATOR_PROMPT,
    PromptModule.ADVERSARIAL_AGENT: ADVERSARIAL_AGENT_PROMPT,
    PromptModule.SYNTHESIZER: SYNTHESIZER_PROMPT,
}


def get_prompt(module: PromptModule) -> CanonicalPrompt:
    """Get canonical prompt for a module."""
    if module not in PROMPT_REGISTRY:
        raise ValueError(f"Unknown module: {module}")
    return PROMPT_REGISTRY[module]


def get_all_fingerprints() -> Dict[str, str]:
    """Get all prompt fingerprints (for audit)."""
    return {
        module.value: prompt.fingerprint
        for module, prompt in PROMPT_REGISTRY.items()
    }


def verify_fingerprints(expected: Dict[str, str]) -> bool:
    """
    Verify prompt fingerprints match expected values.
    
    Returns True if all match, False if any mismatch.
    """
    current = get_all_fingerprints()
    return current == expected


# =============================================================================
# COMPILE-TIME FINGERPRINT SNAPSHOT
# =============================================================================

# These fingerprints are computed at module load time and are IMMUTABLE
FROZEN_FINGERPRINTS: Dict[str, str] = get_all_fingerprints()


def get_frozen_fingerprints() -> Dict[str, str]:
    """Get compile-time frozen fingerprints."""
    return FROZEN_FINGERPRINTS.copy()
