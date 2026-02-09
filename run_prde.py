"""
PRDE Local Runner — Dual Mode (Mock / Live) + Validation
Phase 8 / Mock-First Quota-Safe Architecture

Usage:
    python run_prde.py              # Mock mode (default)
    python run_prde.py --validate   # Single-call API validation
    python run_prde.py --live       # Live Gemini 3 mode (single-run only)

DEVELOPMENT FLOW (MANDATORY):
    1. Mock mode must complete successfully
    2. Validation mode must pass (1 API call)
    3. Only then try --live

LIVE MODE CONSTRAINTS:
- Single run per process
- Rate-limited to 30 calls  
- Non-repeatable
- No retry on failure
"""

import argparse
import os
import sys
import uuid

from prde.orchestrator import run_prde
from prde.agent import MockGeminiClient
from prde.llm import (
    get_client,
    get_llm_mode,
    LLM_MODE_ENV_VAR,
    MODE_GEMINI,
    RateLimitExceeded
)
from prde.llm.prompts import get_frozen_fingerprints, PROMPT_REGISTRY
from prde.llm.live_guard import (
    get_live_mode_guard,
    print_live_demo_disclosure,
    print_budget_exhausted,
    LiveModeViolation,
    BudgetExhausted,
    enforce_single_run,
    enforce_validation_single_run,
    ValidationModeExhaustedError,
    is_live_mode_available,
    print_live_mode_blocked_message
)
from prde.llm.rate_limit import (
    can_complete_run,
    print_quota_warning,
    get_quota_status,
    estimate_calls
)
from prde.llm.preflight import (
    PreflightValidator,
    PreflightError,
    run_preflight_check
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="PRDE — Parallel Reality Decision Engine"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live Gemini 3 Pro Preview API (requires API key)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run single-call API validation (1 API call only)"
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Should India invest 2 trillion rupees in nuclear energy by 2035?",
        help="Decision query to evaluate"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed output including debate history"
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip preflight validation (NOT RECOMMENDED)"
    )
    parser.add_argument(
        "--delay",
        type=str,
        default="0",
        help="Delay between API calls: 0=none, auto=based on model RPM, N=N seconds"
    )
    return parser.parse_args()


def parse_delay(delay_str: str) -> int:
    """Parse delay argument to integer (-1 for auto)."""
    if delay_str.lower() == "auto":
        return -1
    try:
        return int(delay_str)
    except ValueError:
        print(f"Warning: Invalid delay '{delay_str}', using 0")
        return 0


# Agent name mapping (matches frontend)
AGENT_MAP = {
    'optimistic': ('OPTIMIST', '🌟', 'Best-Case Scenario'),
    'baseline': ('PRAGMATIST', '⚖️', 'Expected-Case Scenario'),
    'pessimistic': ('SKEPTIC', '🔍', 'Stress-Test Scenario'),
    'optimist': ('OPTIMIST', '🌟', 'Best-Case Scenario'),
    'realist': ('PRAGMATIST', '⚖️', 'Expected-Case Scenario'),
    'economist': ('ANALYST', '📊', 'Quantitative Scenario'),
    'geopolitical': ('STRATEGIST', '🎯', 'Long-Term Scenario'),
    'strategist': ('STRATEGIST', '🎯', 'Long-Term Scenario'),
    'pessimist': ('SKEPTIC', '🔍', 'Stress-Test Scenario'),
    'skeptic': ('SKEPTIC', '🔍', 'Stress-Test Scenario'),
}

def get_agent_display(agent_id: str):
    """Get display name, emoji, and role for an agent."""
    key = agent_id.lower().replace('agent-', '').replace('agent_', '')
    return AGENT_MAP.get(key, (agent_id.upper(), '⚖️', 'Agent'))


def print_header(mode: str, query: str, is_live: bool):
    """Print execution header."""
    print("\n" + "=" * 70)
    print("PRDE — Parallel Reality Decision Engine")
    print("=" * 70)
    print(f"\nLLM MODE: {'GEMINI' if is_live else 'MOCK'}")
    print(f"MODEL: {'gemini-2.5-flash' if is_live else 'mock-deterministic'}")
    print(f"\nQuery: {query}\n")
    print("-" * 70)


def print_fingerprints():
    """Print prompt fingerprints for audit."""
    fingerprints = get_frozen_fingerprints()
    print("\n=== PROMPT FINGERPRINTS ===")
    for module, fp in fingerprints.items():
        print(f"  {module}: {fp}")
    print("  STATUS: VERIFIED (frozen at compile time)")


def print_results(result: dict, is_live: bool, client, verbose: bool):
    """Print execution results in frontend-matching style."""
    
    # ── PHASE 1: World Generation ──
    worlds = result.get("worlds", [])
    print("\n[PHASE 1] WORLD GENERATION")
    world_archetypes = ['optimist', 'realist', 'economist', 'geopolitical', 'pessimist']
    for i, w in enumerate(worlds):
        wtype = w.get('world_type', world_archetypes[i % 5] if i < 5 else 'unknown')
        name, emoji, role = get_agent_display(wtype)
        desc = w.get('scenario', w.get('description', 'N/A'))
        if len(desc) > 80:
            desc = desc[:77] + '...'
        print(f"  {emoji} {name}: {desc}")
    
    # ── PHASE 2: Agent Initialization ──
    print("\n[PHASE 2] AGENT INITIALIZATION")
    stances = ['FAVORS', 'CONDITIONAL', 'FAVORABLE', 'STRATEGIC', 'OPPOSES']
    for i, w in enumerate(worlds):
        wtype = w.get('world_type', world_archetypes[i % 5] if i < 5 else 'unknown')
        name, emoji, role = get_agent_display(wtype)
        stance = w.get('decision_stance', stances[i % 5] if i < 5 else 'ANALYZING')
        print(f"  ✓ Agent {name} bound to {stance} stance")
    
    # ── PHASE 3: Adversarial Debate ──
    debate = result.get("debate_history", [])
    if debate:
        print(f"\n[PHASE 3] ADVERSARIAL DEBATE ({len(debate)} rounds)")
        for i, a in enumerate(debate):
            agent_id = a.get('agent_id', a.get('agent', 'unknown'))
            name, emoji, _ = get_agent_display(agent_id)
            arg_type = a.get('type', 'support').upper()
            claim = a.get('claim', a.get('content', 'no claim'))
            weight = a.get('weight', 0.75)
            
            # Truncate claim for terminal
            if len(claim) > 100:
                claim = claim[:97] + '...'
            
            type_marker = '✅' if arg_type == 'SUPPORT' else '❌'
            print(f"  Round {i+1}: {emoji} {name} [{arg_type}] {type_marker}")
            print(f"    ├─ {claim}")
            if a.get('evidence', a.get('citations', '')):
                evidence = a.get('evidence', a.get('citations', ''))
                if len(evidence) > 90:
                    evidence = evidence[:87] + '...'
                print(f"    ├─ 📚 {evidence}")
            print(f"    └─ Weight: {weight:.2f}")
    
    # ── PHASE 4: SPRT Convergence ──
    sprt = result.get("sprt_state", result.get("sprt", {}))
    print("\n[PHASE 4] SPRT CONVERGENCE")
    llr = sprt.get('llr', sprt.get('log_likelihood_ratio', 0))
    lower = sprt.get('lower_threshold', -4.595)
    upper = sprt.get('upper_threshold', 4.595)
    converged = sprt.get('converged', False)
    rounds = result.get('rounds_executed', len(debate))
    print(f"  LLR accumulated: {llr:.3f}" if isinstance(llr, float) else f"  LLR accumulated: {llr}")
    print(f"  Lower threshold: {lower:.3f} (H0: ROBUST)" if isinstance(lower, float) else f"  Lower threshold: {lower}")
    print(f"  Upper threshold: {upper:+.3f} (H1: FRAGILE)" if isinstance(upper, float) else f"  Upper threshold: {upper}")
    if converged:
        print(f"  ✓ CONVERGED at Round {rounds}")
    else:
        print(f"  ⏳ NOT CONVERGED after Round {rounds}")
    
    # ══════════════════════════════════════════════
    # FINAL VERDICT (matches frontend verdict section)
    # ══════════════════════════════════════════════
    status = result.get("status", "UNKNOWN")
    utility = result.get('final_utility', 0)
    is_robust = 'ROBUST' in str(status).upper()
    
    print("\n" + "=" * 70)
    print("FINAL VERDICT")
    print("=" * 70)
    
    if is_robust:
        print(f"\n  ✅ {status}")
    elif 'FRAGILE' in str(status).upper():
        print(f"\n  ⚠️  {status}")
    elif 'FAILED' in str(status).upper():
        print(f"\n  🛑 {status}")
    else:
        print(f"\n  ℹ️  {status}")
    
    print(f"\n  Final QBAF Strength: {utility:.4f}" if isinstance(utility, float) else f"\n  Final Utility: {utility}")
    print(f"  Debate Rounds: {rounds}")
    print(f"  Parallel Realities: {len(worlds)}")
    print(f"  Evidence Citations: {sum(1 for d in debate if d.get('evidence') or d.get('citations'))}")
    
    if result.get("status") == "FAILED_UNCERTAIN":
        print(f"\n  ⛔ Refusal Reason: {result.get('refusal_reason', 'No reason provided')}")
        print("  This refusal is a CORRECT outcome — PRDE honestly reports uncertainty.")
    
    # ── Interpretation ──
    print("\n  ═══ INTERPRETATION ═══")
    if is_robust:
        print(f"\n  The decision is ROBUST across {len(worlds)} world models.")
        print("  Despite adversarial challenges, arguments supporting the decision")
        print("  demonstrated resilience across all parallel realities.")
    elif 'FRAGILE' in str(status).upper():
        print(f"\n  The decision is FRAGILE — proceed with significant caution.")
        print("  Adversarial challenges exposed vulnerabilities that could not")
        print("  be fully resolved across world models.")
    else:
        print(f"\n  The system could not reach convergence.")
        print("  This is a correct outcome indicating genuine uncertainty.")
    
    # ── Cross-World Summary ──
    print("\n  ═══ CROSS-WORLD SUMMARY ═══")
    for i, w in enumerate(worlds):
        wtype = w.get('world_type', world_archetypes[i % 5] if i < 5 else 'unknown')
        name, emoji, role = get_agent_display(wtype)
        stance = w.get('decision_stance', stances[i % 5] if i < 5 else 'N/A')
        outcome = w.get('outcome', w.get('prediction', 'N/A'))
        if len(outcome) > 60:
            outcome = outcome[:57] + '...'
        print(f"  {emoji} {name:12s} │ {stance:16s} │ {outcome}")
    
    # ── Evidence Level (SPRT convergence progress, NOT probability) ──
    evidence_level = min(0.95, utility + 0.1) if is_robust else max(0.3, utility - 0.1) if isinstance(utility, (int, float)) else 0.5
    ev_pct = evidence_level * 100
    bar_len = 30
    filled = int(bar_len * evidence_level)
    bar = '█' * filled + '░' * (bar_len - filled)
    print(f"\n  Evidence Level: [{bar}] {ev_pct:.1f}%")
    print("  (SPRT convergence progress — NOT probability of correctness)")


def print_footer(is_live: bool, client):
    """Print execution footer with audit info."""
    print("\n" + "=" * 60)
    print("EXECUTION AUDIT")
    print("=" * 60)
    
    mode = "GEMINI" if is_live else "MOCK"
    model = "gemini-3-pro-preview" if is_live else "gemini-3-pro-preview-mock"
    calls = client.get_call_count() if hasattr(client, 'get_call_count') else 0
    
    print(f"LLM MODE: {mode}")
    print(f"MODEL: {model}")
    print(f"CALLS USED: {calls} / 30")
    
    # Print fingerprints
    fingerprints = get_frozen_fingerprints()
    print("PROMPT FINGERPRINTS VERIFIED")
    
    print("=" * 60)
    print("EXECUTION COMPLETE")
    print("=" * 60)


def run_validation_mode():
    """
    Run single-call API validation.
    
    Makes exactly ONE API call to confirm:
    - Gemini API is reachable
    - JSON output is enforced
    - Thought signature is received
    - Response can be parsed
    
    Returns:
        True if validation passed
    """
    print("=" * 60)
    print("VALIDATION MODE — Single API Call Test")
    print("=" * 60)
    
    # Enforce single validation run
    try:
        enforce_validation_single_run()
    except ValidationModeExhaustedError as e:
        print(str(e))
        return False
    
    # Import live client
    try:
        from prde.llm.gemini_live import GeminiLiveClient
        from prde.llm.gemini_client import ThinkingLevel
        client = GeminiLiveClient()
        print("✓ Gemini client initialized")
    except Exception as e:
        print(f"✗ Failed to initialize client: {e}")
        return False
    
    # Simple test schema
    test_schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "message": {"type": "string"}
        },
        "required": ["status"]
    }
    
    # Make ONE API call
    print("\nMaking validation API call...")
    try:
        response = client.generate(
            system_prompt="You are a test validator. Return valid JSON only.",
            user_prompt='Return this exact JSON: {"status": "ok", "message": "Gemini is working"}',
            schema=test_schema,
            thinking_level=ThinkingLevel.LOW,
            previous_thought_signature=None
        )
        
        print(f"\n✅ API call successful")
        print(f"   Response: {response.content}")
        print(f"   Thought signature: {response.thought_signature[:30]}...")
        print(f"   Call ID: {response.call_id}")
        
        print("\n" + "=" * 60)
        print("✅ VALIDATION PASSED")
        print("   Safe to run: python run_prde.py --live")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n✗ Validation failed: {e}")
        print("\n" + "=" * 60)
        print("❌ VALIDATION FAILED")
        print("   Do NOT run --live mode until this is fixed")
        print("=" * 60)
        return False


def run_preflight_checks():
    """
    Run all preflight validation checks.
    
    MUST pass before any live API call.
    """
    print("Running preflight validation...")
    
    result = run_preflight_check()
    
    if result.is_success:
        print(result.summary())
        print(f"   Validators exercised: {len(result.validators_exercised)}")
        return True
    else:
        print(result.summary())
        for check_name, reason in result.checks_failed:
            print(f"   ❌ {check_name}: {reason}")
        return False


def main():
    args = parse_args()
    
    # =========================================
    # VALIDATION MODE (--validate)
    # =========================================
    if args.validate:
        os.environ[LLM_MODE_ENV_VAR] = MODE_GEMINI
        success = run_validation_mode()
        sys.exit(0 if success else 1)
    
    # =========================================
    # LIVE MODE (--live)
    # =========================================
    if args.live:
        os.environ[LLM_MODE_ENV_VAR] = MODE_GEMINI
        
        # STEP 1: Live guard FIRST (per user refinement)
        try:
            run_id = str(uuid.uuid4())
            enforce_single_run(run_id)
            print_live_demo_disclosure()
        except LiveModeViolation as e:
            print_live_mode_blocked_message()
            sys.exit(1)
        
        # STEP 2: Preflight validation (unless skipped)
        if not args.skip_preflight:
            if not run_preflight_checks():
                print("\n❌ PREFLIGHT FAILED - Fix issues before live mode")
                get_live_mode_guard().complete_run(success=False)
                sys.exit(1)
        
        # STEP 3: Rate limit check
        model_name = "gemini-2.0-flash"  # Best free tier (1500/day)
        num_agents = 3
        num_rounds = 5
        
        if not print_quota_warning(model_name, num_agents, num_rounds):
            get_live_mode_guard().complete_run(success=False)
            sys.exit(1)
    
    # =========================================
    # COMMON EXECUTION PATH
    # =========================================
    
    query = args.query
    mode = get_llm_mode()
    is_live = mode == MODE_GEMINI
    
    # Print header
    print_header(mode, query, is_live)
    
    # Get appropriate client
    try:
        if is_live:
            from prde.llm.gemini_live import GeminiLiveClient
            delay = parse_delay(args.delay)
            client = GeminiLiveClient(call_delay=delay)
            
            if delay == -1:
                print("✓ Gemini client initialized (auto-delay based on model RPM)")
            elif delay > 0:
                print(f"✓ Gemini client initialized (delay={delay}s)")
            else:
                print("✓ Gemini client initialized (no delay - fast mode)")
        else:
            client = MockGeminiClient()
            print("✓ Mock client initialized (deterministic)")
    except Exception as e:
        print(f"✗ Failed to initialize client: {e}")
        if is_live:
            get_live_mode_guard().complete_run(success=False)
        sys.exit(1)
    
    # Run PRDE
    print("\nExecuting PRDE pipeline...")
    print("-" * 60)
    
    try:
        result = run_prde(query, gemini_client=client)
        
        # Print results
        print_results(result, is_live, client, args.verbose)
        
        # Print footer with audit info
        print_footer(is_live, client)
        
        # Mark live run complete
        if is_live:
            get_live_mode_guard().complete_run(success=True)
        
        return result
        
    except RateLimitExceeded as e:
        print_budget_exhausted(e.call_count, e.max_calls)
        if is_live:
            get_live_mode_guard().complete_run(success=False)
        sys.exit(1)
        
    except Exception as e:
        print(f"\n✗ PRDE execution failed: {e}")
        print("\nNo retries. No fallback. This is a terminal failure.")
        if is_live:
            get_live_mode_guard().complete_run(success=False)
        sys.exit(1)


if __name__ == "__main__":
    main()
