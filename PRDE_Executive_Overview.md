# PRDE — Executive Overview
### Parallel Reality Decision Engine

> *A decision engine that refuses to decide when evidence is insufficient — because silence is safer than a wrong answer.*

---

## 📌 Page 1: What is PRDE?

### The Problem

Every existing AI decision system has the same flaw: **it always produces an answer.**

When a CEO asks "Should we invest $2B in nuclear energy?", ChatGPT gives a confident paragraph. Even when the evidence is ambiguous, conflicting, or insufficient — the system produces output. It cannot say *"I don't know enough to decide."*

This is dangerous because:
- **Minority catastrophic risks get averaged away** — if 4 out of 5 models say "invest" and 1 predicts disaster, ensemble methods suppress the 1
- **Confidence numbers are fabricated** — LLMs state "85% confident" with no statistical grounding
- **There is no audit trail** — no one can verify *why* the system decided what it did

### The PRDE Solution

PRDE doesn't average opinions. It **forces disagreement** and checks if the decision survives.

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER QUERY                               │
│         "Should India invest ₹2T in nuclear energy?"            │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              DECISION COMPILER (validates query)                │
└───────────────────────────┬─────────────────────────────────────┘
                            │
        ┌───────┬───────┬───┴───┬───────┐
        ▼       ▼       ▼       ▼       ▼
    ┌───────┐┌───────┐┌───────┐┌───────┐┌───────┐
    │WORLD 1││WORLD 2││WORLD 3││WORLD 4││WORLD 5│
    │🌟 OPT ││⚖️ PRA ││📊 ANA ││🎯 STR ││🔍 SKP │
    │Best   ││Real   ││Econ   ││Long   ││Worst  │
    │Case   ││Case   ││Case   ││Term   ││Case   │
    └───┬───┘└───┬───┘└───┬───┘└───┬───┘└───┬───┘
        │       │       │       │       │
        └───────┴───────┴───┬───┴───────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              ADVERSARIAL DEBATE (QBAF Engine)                   │
│  Agents ATTACK and SUPPORT each other's arguments               │
│  No consensus required — conflict is the mechanism              │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│            SPRT CONVERGENCE DETECTOR                            │
│  Accumulates statistical evidence until threshold crossed       │
│  If threshold NOT crossed → REFUSES TO DECIDE                  │
└───────────────────────────┬─────────────────────────────────────┘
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

### Why This Matters

| Traditional AI | PRDE |
|---|---|
| Always gives an answer | Can refuse when evidence is insufficient |
| Averages away minority risk | Preserves worst-case via minimax regret |
| States "85% confident" | Never states probability of correctness |
| No audit trail | Hash-chained, tamper-evident logs |
| Single perspective | 5 adversarial world models |

---

## 📌 Page 2: Architecture — QBAF + SPRT + Refusal

### Component 1: QBAF (Quantitative Bipolar Argumentation Framework)

QBAF is NOT a voting system. It is a **mathematical conflict resolution graph**.

**How it works:**
1. Each agent generates arguments with evidence weights
2. Arguments form a **directed graph** — SUPPORT (+1) and ATTACK (-1) edges
3. Strength propagates through the graph via **damped iteration**:

```
c(t+1) = base_scores + (1/d) × Adjacency × c(t)
```

4. After 20 iterations (proven convergence with damping d=2.5), apply sigmoid to get final strengths
5. **Minimax Regret**: Take the *minimum average strength* across all agent worlds

```
U_min = min(average_strength_per_world)
```

> If **any** world predicts failure, the decision cannot be robust — even if 4 other worlds predict success.

### Component 2: SPRT (Sequential Probability Ratio Test)

SPRT is a **statistical test** from Wald (1945) that determines when to stop collecting evidence.

**Hypotheses:**
- **H₀ (Robust):** Decision survives → Utility ~ Beta(5, 2), mean ≈ 0.71
- **H₁ (Fragile):** Decision fails → Utility ~ Beta(2, 5), mean ≈ 0.29

**Decision boundaries:**
```
LLR ≤ -4.595  →  CONVERGED_ROBUST   (accept H₀)
LLR ≥ +4.595  →  CONVERGED_FRAGILE  (accept H₁)
Max rounds hit →  FAILED_UNCERTAIN   (refuse)
```

**Error guarantees:**
- Type I error (false fragile): ≤ 1%
- Type II error (false robust): ≤ 1%

**Critical mathematical property:**  
At utility = 0.5 (perfect ambiguity), the log-likelihood ratio increment is **exactly zero**. Neither hypothesis gains evidence. If this persists, the system correctly refuses.

### Component 3: First-Class Refusal

`FAILED_UNCERTAIN` is **not** an error. It is the **only correct output** when:

$$\nexists\ t \leq T_{max}: \Lambda_t \notin (\theta_L, \theta_U)$$

- The system collected all possible evidence
- Neither robustness nor fragility could be established
- Asserting either would violate the 1% error bound
- **Refusal preserves safety**

> "Why should I trust this refusal?"  
> Because forcing a decision would require breaking the SPRT error bounds — a mathematical impossibility without modifying the source code.

---

## 📌 Page 3: Safety Guarantees & Why Gemini Matters

### 7 Security Invariants (All Tested)

| # | Invariant | What It Prevents | Tests |
|---|-----------|-------------------|-------|
| I1 | No False Robustness | Only SPRT threshold crossing → ROBUST | 23 |
| I2 | No Silent Corruption | All state changes hash-chained | 45 |
| I3 | No Hidden Override | 12 prohibited actions blocked at backend | 48 |
| I4 | No Trust Without Evidence | Trust requires threshold crossing | 38 |
| I5 | No Forced Convergence | Max rounds → UNCERTAIN, not forced | 12 |
| I6 | No Post-Hoc Tampering | Snapshots SHA-256 hashed at creation | 67 |
| I7 | No Human Override of Refusal | FAILED_UNCERTAIN is terminal | 27 |

### Attack Immunity (By Construction)

| Attack | Why It Cannot Succeed |
|--------|----------------------|
| Force a ROBUST verdict | Requires actual utility observations > 0.5 |
| Override a refusal | No mechanism exists — not disabled, **never built** |
| Silent reruns | Every run creates new audit log entry |
| Edit historical results | Hash chain breaks on modification |
| Suppress minority risk | U_min **always** reflects worst-case world |
| Agent collusion | Agents operate in isolated worlds — no communication channel |
| UI bypass | Frontend is untrusted — backend enforces all constraints |

### Why Gemini Specifically

PRDE requires specific Gemini capabilities that other LLMs do not provide:

| Gemini Feature | PRDE Usage | Why Essential |
|----------------|-----------|---------------|
| **Structured JSON Output** | All agent responses are schema-validated | Prevents hallucinated output formats that could corrupt QBAF graph |
| **Thought Signatures** | Opaque state tokens persist across debate rounds | Enables coherent multi-turn adversarial reasoning |
| **Architecture-Locked Thinking** | Fixed reasoning depth per pipeline stage | Ensures deterministic compute allocation across worlds |
| **Long Context Window** | Full debate history maintained per agent | Agents can reference and counter arguments from 10+ rounds ago |

**Without Gemini's structured output,** agent responses could corrupt the QBAF graph with malformed weights or missing fields. PRDE's safety guarantees depend on schema enforcement at the LLM level.

---

## 📌 Page 4: What Makes PRDE Different

### PRDE vs. Everything Else

| Property | ChatGPT / Claude | Ensemble Voting | Bayesian Agents | **PRDE** |
|----------|-----------------|-----------------|-----------------|----------|
| Can refuse | ❌ | ❌ | ❌ | ✅ |
| Preserves minority risk | ❌ | ❌ | Partially | ✅ |
| Statistical convergence | ❌ | ❌ | Via posteriors | ✅ SPRT |
| Tamper-evident audit | ❌ | ❌ | ❌ | ✅ Hash chains |
| Adversarial by design | ❌ | ❌ | ❌ | ✅ QBAF |
| World isolation | ❌ | ❌ | ❌ | ✅ 5 worlds |
| Reproducible | ❌ | ❌ | ❌ | ✅ Deterministic |

### The Key Insight

> Most AI systems optimize for **giving the best answer**.  
> PRDE optimizes for **never giving a wrong one**.

A system that refuses when uncertain is **strictly safer** than one that always decides — because the cost of a wrong high-stakes decision is unbounded.

---

## 📌 Page 5: Technical Showcase

### By the Numbers

| Metric | Value |
|--------|-------|
| Core modules | 26 Python files |
| Test suite | 1,047 tests passing |
| Security modules | 7 (adversarial, attestation, consistency, lineage, provenance, trust) |
| Prohibited actions | 12 backend-enforced blocks |
| Math proofs | 4 formal proofs (QBAF convergence, SPRT bounds, neutral symmetry, minimax regret) |
| Attack vectors defended | 7 classes |
| World models per query | 5 parallel realities |
| SPRT error bound | ≤ 1% Type I and Type II |

### Honest Failure Modes (We Disclose These)

| Mode | Risk | Mitigation |
|------|------|------------|
| All agents agree incorrectly | False ROBUST | Model diversity in future versions |
| Adversarial prompt injection | Degraded agent output | Query sanitization layer |
| SPRT threshold too strict | Excessive refusals | Validated against real-world queries |

> We disclose failure modes because **epistemic honesty is PRDE's core principle**.

### Interfaces

| Interface | Description |
|-----------|-------------|
| **Web UI** (`frontend.html`) | Interactive query interface with world explorer, debate viewer, and SPRT convergence visualization |
| **CLI** (`run_prde.py`) | Terminal interface with phased output and evidence level indicators |
| **REST API** (`server.py`) | Flask API for programmatic access |

### Running It

```bash
# Mock mode (instant, no API key needed)
python run_prde.py

# Live mode with Gemini
set GOOGLE_API_KEY=your-key
python run_prde.py --live --query "Your decision question"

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

## 📎 Repository Structure

```
PRDE-Parallel_Reality_Decision_Engine/
├── README.md
├── PRDE_Executive_Overview.md    ← You are here
├── prde_formal_paper.md          ← 700-line formal specification
├── frontend.html                 ← Web interface
├── server.py                     ← Flask API
├── run_prde.py                   ← CLI runner
├── prde/                         ← Core engine (26 modules)
├── tests/                        ← 1,047 tests
└── docs/
    ├── architecture.md
    ├── gemini_integration.md
    └── safety_model.md
```

---

*Built for the Google Gemini Hackathon by Aayush Sharma*
