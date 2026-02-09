# PRDE — Executive Overview
### Parallel Reality Decision Engine

> *A decision engine that refuses to decide when evidence is insufficient — because silence is safer than a wrong answer.*

---

## 📌 Page 1: What is PRDE?

### The Problem

Every existing AI decision system has the same flaw: **it always produces an answer.**

When a CEO asks "Should we invest $2B in nuclear energy?", ChatGPT gives a confident paragraph. Even when the evidence is ambiguous, conflicting, or insufficient — the system produces output. It cannot say *"I don't know enough to decide."*

This is dangerous because:
- **Minority catastrophic risks get averaged away** — if 2 out of 3 models say "invest" and 1 predicts disaster, ensemble methods suppress the 1
- **Confidence numbers are fabricated** — LLMs state "85% confident" with no statistical grounding
- **There is no audit trail** — no one can verify *why* the system decided what it did

### The PRDE Solution

PRDE doesn't average opinions. It **forces disagreement** across incompatible future worlds and checks if the decision survives.

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER QUERY                               │
│         "Should India invest ₹2T in nuclear energy?"            │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                  ┌─────────▼──────────┐
                  │ DECISION COMPILER   │  Rule-based extraction
                  │ (682 lines, 0 LLM)  │  STEEP, stakes, domain
                  └─────────┬──────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
  ┌───────────┐      ┌───────────┐       ┌───────────┐
  │ OPTIMISTIC │      │ BASELINE  │       │PESSIMISTIC│
  │  World 🌟  │      │  World ⚖️  │       │  World 🔍 │
  │ Best-case  │      │ Expected  │       │ Worst-case│
  │ FAVORS     │      │CONDITIONAL│       │ OPPOSES   │
  └─────┬─────┘      └─────┬─────┘       └─────┬─────┘
        │                   │                   │
        │    ┌──────────────┼──────────────┐    │
        │    │  3 Gemini Agents (bound to   │    │
        │    │  worlds at init — immutable) │    │
        │    └──────────────┼──────────────┘    │
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
              ┌─────────────▼─────────────┐
              │   ADVERSARIAL DEBATE       │
              │   Up to 10 rounds          │
              │   QBAF: Attack ↔ Support   │
              │   No consensus required    │
              └─────────────┬─────────────┘
                            │
              ┌─────────────▼─────────────┐
              │   SPRT CONVERGENCE         │
              │   Wald (1945) test         │
              │   Type I, II error ≤ 1%    │
              └─────────────┬─────────────┘
                            │
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
        ┌──────────┐ ┌──────────┐ ┌──────────────┐
        │✅ ROBUST  │ │⚠️ FRAGILE│ │❌ UNCERTAIN   │
        │Decision  │ │Decision  │ │REFUSED TO    │
        │survives  │ │fails in  │ │DECIDE —      │
        │all worlds│ │≥1 world  │ │evidence      │
        └──────────┘ └──────────┘ │insufficient  │
                                  └──────────────┘
```

### What Makes This Different

| Traditional AI | PRDE |
|---|---|
| Always gives an answer | Can **refuse** when evidence is insufficient |
| Averages away minority risk | Preserves worst-case via **minimax regret** (U_min) |
| States "85% confident" | Never states probability — uses **SPRT thresholds** |
| No audit trail | **SHA-256 hash-chained**, tamper-evident logs |
| Single perspective | **3 incompatible world models** with forced disagreement |
| Trust by assertion | Trust only from **convergence evidence** |

---

## 📌 Page 2: Architecture — QBAF + SPRT + Refusal

### The 5-Phase Pipeline

PRDE has a mandatory, fixed-order execution pipeline implemented in `orchestrator.py`:

| Phase | Module | Lines | Type | What It Does |
|-------|--------|-------|------|-------------|
| 1. Compile | `decision_compiler.py` | 682 | DETERMINISTIC | Extracts decision variable, options, stakes, constraints, assumptions — **zero LLM calls** |
| 2. Worlds | `world_generator.py` | 698 | DETERMINISTIC | Generates 3 worlds (Optimistic/Baseline/Pessimistic) with STEEP parameters, axioms, forbidden assumptions, and collapse conditions |
| 3. Agents | `agent.py` | 703 | STOCHASTIC | Binds Gemini agents to worlds at init — agents cannot see other worlds (leakage detection, schema validation, retry logic) |
| 4. Debate | `debate_engine.py` | 385 | MIXED | Runs up to 10 rounds of adversarial argumentation — QBAF updates after each round, SPRT checked for convergence |
| 5. Result | `orchestrator.py` | 448 | DETERMINISTIC | Formats canonical result with audit logging and immutable run snapshot |

> **Critical Property**: All stochasticity is confined to Gemini agent outputs. Given fixed agent outputs, the entire pipeline is **fully deterministic** and reproducible.

### QBAF Engine (`qbaf.py`)

QBAF is NOT a voting system. It is a **mathematical conflict resolution graph**.

1. Each agent generates arguments with evidence weights → these become **nodes**
2. Arguments form a **directed graph** with SUPPORT (+1) and ATTACK (-1) edges
3. Strength propagates through the graph via **damped iteration**:

```
c(t+1) = base_scores + (1/d) × Adjacency × c(t)
        where d = 2.5 (damping factor), 20 iterations
```

4. After convergence (guaranteed by Banach fixed-point theorem when d > spectral radius), apply **sigmoid** to get final strengths in [0,1]
5. **Minimax Regret**: The utility signal is the *minimum average strength* across all agent worlds:

```
U_min = min(average_strength_per_world)
```

> If **any** world predicts failure, the decision cannot be robust — even if other worlds predict success. This preserves catastrophic minority risk that ensemble averaging would destroy.

### SPRT Engine (`sprt.py`)

The **Wald Sequential Probability Ratio Test** (1945) determines when to stop collecting evidence.

**Hypotheses:**
- **H₀ (Robust):** Utility ~ Beta(5, 2), mean ≈ 0.71
- **H₁ (Fragile):** Utility ~ Beta(2, 5), mean ≈ 0.29

**Decision boundaries** (from α = β = 0.01):
```
LLR ≤ -4.595  →  CONVERGED_ROBUST   (accept H₀)
LLR ≥ +4.595  →  CONVERGED_FRAGILE  (accept H₁)
Max rounds hit →  FAILED_UNCERTAIN   (refuse to decide)
```

**Proven mathematical property:**
At utility = 0.5 (perfect ambiguity), Beta(5,2) and Beta(2,5) PDFs are equal:
```
f_H0(0.5) = f_H1(0.5) = 0.5^5 × 30 = 0.9375
→ log(f_H1/f_H0) = log(1) = 0
```
**Neither hypothesis gains evidence. LLR stays at zero. If this persists → FAILED_UNCERTAIN.**

### First-Class Refusal

`FAILED_UNCERTAIN` is **not** an error. It is the **only correct output** when neither threshold is crossed:

1. The system collected all possible evidence (up to 10 rounds)
2. Neither robustness nor fragility could be established
3. Asserting either would **violate the 1% error bound**
4. **Refusal preserves safety**

The refusal is rendered by `refusal_grammar.py` — a controlled grammar engine with **7 immutable templates** and forbidden phrase validation. No free-form text. No LLM calls. Every refusal output is deterministic.

---

## 📌 Page 3: Safety Guarantees & Why Gemini Matters

### 7 Layers of Safety (Tested in Code)

| Layer | Module(s) | What It Protects |
|-------|-----------|-----------------|
| 1. **Audit Trail** | `audit_log.py` (315L) | SHA-256 hash chain, 9 event types, sealed after run — tampering breaks chain |
| 2. **Run Snapshots** | `run_snapshot.py` (344L) | Immutable deep-copied artifacts with hash verification for replays |
| 3. **Replay Engine** | `replay_engine.py` (329L) | Mode A: full debate replay; Mode B: audit chain verification — proves determinism |
| 4. **UX Boundary** | `ux_boundary.py` (672L) | 12 prohibited actions enforced at backend; ViewConstraint whitelists all fields |
| 5. **Adversarial Testing** | `adversarial.py` (508L), `red_team_runner.py` (640L) | 7 + 9 = 16 attack types simulated and detected |
| 6. **Trust Verdicts** | `trust_verdict.py` (422L) | Weighted evidence aggregation (audit 30%, provenance 25%, replay 25%, lineage 20%) → STRONG/CONDITIONAL/BROKEN |
| 7. **Formal Claims** | `formal_claims.py` (449L), `proof_bundle.py` (431L) | Binary TRUE/FALSE claims with replay-verifiable evidence bundles |

### The 12 Prohibited Actions (`ux_boundary.py`)

These actions **cannot exist** in any PRDE interface — not disabled, **never built**:

| # | Action | Why Prohibited |
|---|--------|----------------|
| 1 | `FORCE_DECISION` | Would bypass SPRT threshold requirement |
| 2 | `OVERRIDE_REFUSAL` | FAILED_UNCERTAIN is terminal by spec |
| 3 | `MODIFY_WEIGHTS` | Would corrupt QBAF graph integrity |
| 4 | `EDIT_WORLD_MODEL` | Worlds are immutable after generation |
| 5 | `SUPPRESS_MINORITY` | Would violate minimax regret guarantee |
| 6 | `CHERRY_PICK_WORLDS` | Would destroy forced disagreement |
| 7 | `HIDE_UNCERTAINTY` | Would violate epistemic safety |
| 8 | `COLLAPSE_TO_SCORE` | Would destroy multi-world structure |
| 9 | `SILENT_RERUN` | Every run creates audit log entry (RerunGuard enforces) |
| 10 | `RETRY_UNTIL_ROBUST` | Would manufacture false convergence |
| 11 | `RETRY_WITHOUT_CONTEXT_CHANGE` | Identical reruns are blocked |
| 12 | `EDIT_THRESHOLDS` | SPRT thresholds locked at ±4.595 |

### Epistemic Safety Modules (Unique to PRDE)

Beyond standard safety, PRDE includes specialized modules that prevent **misinterpretation**:

| Module | Lines | Purpose |
|--------|-------|---------|
| `refusal_grammar.py` | 355 | 7 deterministic refusal templates with forbidden phrase validation |
| `judge_packet.py` | 462 | 5-section read-only packets for judges — no recommendations, no suggestions, no persuasive language |
| `misinterpretation_guard.py` | 538 | Detects invalid inferences from PRDE outputs; blocks forbidden conclusions |
| `negative_capability.py` | 402 | Formally documents what PRDE **cannot** and **does not** do — no emotional justification, no forward-looking promises |
| `claim_immunity.py` | 292 | Tests each public claim against 6 adversarial reader archetypes |
| `adversarial_reader.py` | — | 6 hostile reading modes that try to misinterpret PRDE claims |

### Why Gemini Specifically

| Gemini Feature | PRDE Module | Why Essential |
|----------------|-----------|---------------|
| **Structured JSON Output** | `agent.py` schema validation | All agent responses are schema-validated — prevents malformed arguments from corrupting QBAF |
| **Thought Signatures** | `agent.py` signature chain | Opaque tokens persist state across debate rounds — enables coherent multi-turn adversarial reasoning |
| **Architecture-Locked Thinking** | `gemini_live.py` | Fixed reasoning depth per pipeline stage — deterministic compute allocation |
| **Long Context Window** | `debate_engine.py` public history | Agents reference and counter arguments across 10 rounds of debate |

**Live API safety guards:**
- `preflight.py`: Validates API connectivity + schema enforcement before live execution
- `rate_limit.py`: Quota tracking and exhaustion prevention
- `live_guard.py`: Single-run enforcement — prevents accidental quota exhaustion
- Call delay of 2 seconds between API requests

---

## 📌 Page 4: What Makes PRDE Different

### PRDE vs. Everything Else

| Property | ChatGPT / Claude | Ensemble Voting | Bayesian Agents | **PRDE** |
|----------|-----------------|-----------------|-----------------|----------|
| Can refuse | ❌ | ❌ | ❌ | ✅ First-class |
| Preserves minority risk | ❌ Averaged | ❌ Voted away | Partially | ✅ U_min |
| Statistical convergence | ❌ | ❌ | Via posteriors | ✅ Wald SPRT |
| Tamper-evident audit | ❌ | ❌ | ❌ | ✅ SHA-256 chains |
| Adversarial by design | ❌ | ❌ | ❌ | ✅ QBAF |
| World isolation | ❌ | ❌ | ❌ | ✅ Leakage detection |
| Reproducible | ❌ | ❌ | ❌ | ✅ Replay engine |
| Misinterpretation guard | ❌ | ❌ | ❌ | ✅ 6 hostile readers |
| Formal non-claims | ❌ | ❌ | ❌ | ✅ Documented limits |

### The Core Insight

> Most AI systems optimize for **giving the best answer**.
> PRDE optimizes for **never giving a wrong one**.

A system that refuses when uncertain is **strictly safer** than one that always decides — because the cost of a wrong high-stakes decision is unbounded, while the cost of a refusal is bounded.

### Honest Failure Modes (We Document These)

| Mode | Risk | Our Mitigation |
|------|------|------------|
| All agents agree incorrectly | False ROBUST | Structural — 3 worlds with **forced disagreement** make unanimous error less likely |
| Adversarial prompt injection | Degraded agent output | Query sanitization + schema validation + leakage detection |
| World model incompleteness | Missed risk scenario | Collapse conditions detect when world axioms fail |
| SPRT threshold too strict | Excessive refusals | Validated with real queries; configurable α, β |

> We disclose failure modes because **epistemic honesty is PRDE's core principle**. The `negative_capability.py` module formally documents 4 categories of what PRDE cannot do.

---

## 📌 Page 5: Technical Showcase

### By the Numbers

| Metric | Value |
|--------|-------|
| **Python source files** | 41 (26 core + 7 security + 8 LLM) |
| **Test files** | 35 (one per module) |
| **Total source lines** | ~15,000+ |
| **Security modules** | 7 (`adversarial`, `attestation`, `consistency`, `lineage`, `provenance`, `trust_verdict`, + `__init__`) |
| **Prohibited UI actions** | 12 (backend-enforced, not frontend-hidden) |
| **Math proofs** | 4 formal (QBAF convergence, SPRT error bounds, neutral symmetry, minimax regret) |
| **Attack types defended** | 16 classes (7 in `adversarial.py` + 9 in `red_team_runner.py`) |
| **Stress dimensions tested** | 6 (temporal, structural, numerical, volume, memory, identity) |
| **World models per query** | 3 incompatible futures |
| **SPRT error bound** | ≤ 1% Type I and Type II |
| **Refusal reasons** | 7 deterministic templates |
| **Debate rounds** | Up to 10 per query |

### Module Architecture

```
prde/
├── Core Pipeline
│   ├── orchestrator.py      448L  Spinal cord — single entrypoint
│   ├── decision_compiler.py 682L  Rule-based query → JSON
│   ├── world_generator.py   698L  3 worlds with STEEP + axioms
│   ├── agent.py             703L  Reality-bound Gemini agents
│   └── debate_engine.py     385L  Adversarial round engine
│
├── Mathematical Engines
│   ├── qbaf.py                    Argument graph + minimax regret
│   └── sprt.py                    Wald SPRT convergence detector
│
├── Safety & Audit
│   ├── audit_log.py         315L  SHA-256 hash chain
│   ├── run_snapshot.py      344L  Immutable run artifacts
│   ├── replay_engine.py     329L  Determinism verification
│   ├── ux_boundary.py       672L  12 prohibited actions
│   └── ux_views.py          594L  5 read-only views
│
├── Adversarial Testing
│   ├── red_team_runner.py   640L  9 attack campaigns
│   ├── stress_harness.py    477L  6 stress dimensions
│   ├── formal_claims.py     449L  Binary TRUE/FALSE claims
│   └── proof_bundle.py      431L  Judge-facing evidence
│
├── Epistemic Guards
│   ├── refusal_grammar.py   355L  7 controlled refusal templates
│   ├── judge_packet.py      462L  5-section reviewer packets
│   ├── misinterpretation_guard.py 538L  Invalid inference blocker
│   ├── negative_capability.py     402L  Formal non-claims
│   ├── claim_immunity.py    292L  Adversarial reading immunity
│   └── adversarial_reader.py      6 hostile reading archetypes
│
├── Security Layer (prde/security/)
│   ├── adversarial.py       508L  7 attack simulations
│   ├── attestation.py              Orchestrator attestation
│   ├── consistency.py               DivergenceBudget + cross-run
│   ├── lineage.py                   Argument lineage tracking
│   ├── provenance.py                Fingerprint verification
│   └── trust_verdict.py    422L  STRONG/CONDITIONAL/BROKEN
│
├── LLM Layer (prde/llm/)
│   ├── gemini_live.py              Live Gemini API integration
│   ├── gemini_mock.py              Mock client (testing)
│   ├── gemini_client.py            Client abstraction
│   ├── preflight.py                API validation
│   ├── rate_limit.py               Quota management
│   ├── live_guard.py               Single-run enforcement
│   └── prompts.py                  Prompt templates
│
└── Interfaces
    ├── server.py            212L  Flask REST API
    ├── run_prde.py          511L  Terminal CLI
    └── frontend.html               Interactive web UI
```

### Interfaces

| Interface | Description |
|-----------|-------------|
| **Web UI** (`frontend.html`) | Interactive query interface — world explorer with STEEP details, debate viewer with QBAF deltas, SPRT convergence visualization, and evidence level bar |
| **CLI** (`run_prde.py`) | Terminal interface — phased output, evidence level indicators, preflight validation, mock/live mode switching |
| **REST API** (`server.py`) | Flask API — `POST /api/query`, `GET /api/runs/<id>`, `GET /api/health` with CORS support |

### Running It

```bash
# Mock mode (instant, no API key needed)
python run_prde.py

# Validate Gemini API connectivity (1 API call)
set GOOGLE_API_KEY=your-key
python run_prde.py --validate

# Live mode with Gemini
python run_prde.py --live --query "Your decision question here"

# Web interface  
python server.py
# Open http://localhost:5000
```

---

## ⚠️ About the Evidence Level Indicator

The evidence bar shown in PRDE outputs **does NOT represent probability of correctness**, recommendation strength, or likelihood of success.

It is a **normalized visualization of SPRT evidence accumulation** — how far the debate has progressed toward a statistical convergence boundary.

- It is **NOT** a probability
- It does **NOT** imply correctness
- It does **NOT** authorize action
- It **cannot** override a `FAILED_UNCERTAIN` verdict

> A value of 86.8% means: *"86.8% of the required statistical evidence threshold has been accumulated — not that the decision is 86.8% likely to be correct."*

---

## 📎 Project Links

| Resource | Location |
|----------|----------|
| **GitHub** | [PRDE-Parallel_Reality_Decision_Engine](https://github.com/AAYUSH-SPIDEY-SHARMA/PRDE-Parallel_Reality_Decision_Engine) |
| **Formal Paper** | `prde_formal_paper.md` (704 lines, 4 appendices, full proofs) |
| **Architecture** | `docs/architecture.md` |
| **Safety Model** | `docs/safety_model.md` |
| **Gemini Integration** | `docs/gemini_integration.md` |

---

*Built for the Google Gemini Hackathon by Aayush Sharma*
