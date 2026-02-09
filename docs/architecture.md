# PRDE Architecture

> System architecture and data flow of the Parallel Reality Decision Engine

---

## High-Level Pipeline

Every PRDE query passes through a strict 5-phase pipeline. No phase can be skipped or reordered.

```
User Query
    │
    ▼
┌─────────────────────┐
│  Decision Compiler   │  Validates + structures the raw query
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  World Generator     │  Creates 5 incompatible future scenarios
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Agent Binder        │  Binds 5 Gemini agents to their worlds
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Debate Engine       │  Adversarial argumentation (QBAF + SPRT)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Result Formatter    │  Produces canonical verdict + audit trail
└─────────────────────┘
```

---

## Core Components

### 1. Decision Compiler (`decision_compiler.py`)

Transforms raw user queries into structured `DecisionContext` objects:
- Validates query length and structure
- Extracts key decision parameters
- Ensures the query contains an actionable decision

### 2. World Generator (`world_generator.py`)

Generates **5 mutually incompatible world models**, each representing a distinct future scenario:

| World | Agent | Role |
|-------|-------|------|
| World 1 | 🌟 OPTIMIST | Best-case scenario |
| World 2 | ⚖️ PRAGMATIST | Expected-case scenario |
| World 3 | 📊 ANALYST | Quantitative/economic scenario |
| World 4 | 🎯 STRATEGIST | Strategic long-term scenario |
| World 5 | 🔍 SKEPTIC | Stress-test worst-case scenario |

Each world defines its own axioms, assumptions, and predicted outcomes. Worlds are designed to be **incompatible** — they cannot all be true simultaneously.

### 3. QBAF Engine (`qbaf.py`)

Implements **Quantitative Bipolar Argumentation Frameworks**:

```
Algorithm:
1. Arguments are nodes with base confidence weights
2. Relations are SUPPORT (+1) or ATTACK (-1) edges
3. Strength propagation via damped iteration (d=2.5, 20 iterations)
4. Sigmoid squashing maps logit-space to [0,1] probabilities
5. Minimax Regret: min(average_strength) across all agent worlds
```

**Critical constants** (mathematically proven for stability):
- `DAMPING_FACTOR = 2.5` — prevents oscillation in cyclic attack graphs
- `ITERATIONS = 20` — guarantees convergence to fixed point

### 4. SPRT Detector (`sprt.py`)

Implements **Wald Sequential Probability Ratio Tests** for debate termination:

```
Hypotheses:
  H0 (ROBUST):  Utility ~ Beta(5, 2), mean ≈ 0.71
  H1 (FRAGILE): Utility ~ Beta(2, 5), mean ≈ 0.29

Decision Rules:
  LLR < -4.595  →  CONVERGED_ROBUST (accept H0)
  LLR > +4.595  →  CONVERGED_FRAGILE (accept H1)
  Max rounds     →  FAILED_UNCERTAIN (refuse to decide)
```

The Beta distributions are chosen so that `utility = 0.5` produces exactly zero evidence — a critical symmetry property.

### 5. Debate Engine (`debate_engine.py`)

Orchestrates multi-round adversarial debate:
- Each round: an agent makes an argument (SUPPORT or ATTACK)
- The argument is added to the QBAF graph
- Strengths are recomputed
- SPRT evaluates the new utility observation
- Debate continues until SPRT converges or max rounds reached

### 6. Orchestrator (`orchestrator.py`)

The **spinal cord** of PRDE — provides the single public entry point:

```python
from prde.orchestrator import run_prde

result = run_prde("Should we invest in X?", gemini_client=client)
# Returns: {status, worlds, debate_history, final_utility, sprt_state, ...}
```

---

## Data Flow

```
DecisionContext ──► [World 1] ──► Agent OPTIMIST ──┐
                 ──► [World 2] ──► Agent PRAGMATIST ──┤
                 ──► [World 3] ──► Agent ANALYST ─────┤──► QBAF Graph ──► SPRT ──► Verdict
                 ──► [World 4] ──► Agent STRATEGIST ──┤
                 ──► [World 5] ──► Agent SKEPTIC ─────┘
```

---

## Module Map

| Module | Lines | Purpose |
|--------|-------|---------|
| `orchestrator.py` | 448 | Pipeline controller |
| `agent.py` | — | Gemini agent wrapper |
| `debate_engine.py` | — | Debate orchestration |
| `qbaf.py` | 310 | Argument graph engine |
| `sprt.py` | 248 | Convergence detection |
| `decision_compiler.py` | — | Query validation |
| `world_generator.py` | — | World model generation |
| `audit_log.py` | — | Tamper-evident logging |
| `formal_claims.py` | — | Formal claim verification |
| `proof_bundle.py` | — | Cryptographic proof bundles |
| `red_team_runner.py` | — | Automated red-teaming |
| `stress_harness.py` | — | Stress testing |
| `llm/gemini_live.py` | — | Live Gemini API client |
| `llm/rate_limit.py` | — | Quota management |
| `llm/preflight.py` | — | Pre-flight validation |
