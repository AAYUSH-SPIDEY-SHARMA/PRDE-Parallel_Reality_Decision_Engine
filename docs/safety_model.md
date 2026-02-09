# PRDE Safety Model

> Epistemic safety, audit integrity, and adversarial resilience

---

## Core Safety Principle

> **PRDE will refuse to decide rather than give an overconfident answer.**

Unlike conventional AI systems that always produce an output, PRDE's `FAILED_UNCERTAIN` verdict is a **correct outcome** — it means genuine uncertainty exists and the system honestly reports it.

---

## Safety Layers

### Layer 1: Epistemic Safety (Decision Refusal)

When the SPRT detector cannot converge within the maximum allowed rounds, the system returns `FAILED_UNCERTAIN` with a deterministic refusal explanation.

```
SPRT Status:
├── CONVERGED_ROBUST    → Decision approved (H0 accepted)
├── CONVERGED_FRAGILE   → Decision flagged as fragile (H1 accepted)
└── FAILED_UNCERTAIN    → Decision REFUSED (insufficient evidence)
```

The refusal mechanism is **not** based on "lack of confidence" — it is based on **mathematical non-convergence** of the log-likelihood ratio.

---

### Layer 2: World Isolation

Each agent is bound to exactly one world model. Agents **cannot** access or influence other worlds:

| Property | Guarantee |
|----------|-----------|
| World binding | Each agent sees only its assigned world |
| No cross-contamination | Arguments from World 1 cannot reference World 3's axioms |
| Independent reasoning | Agents form stances independently |
| Adversarial challenge | Agents challenge other agents' claims, not their own |

---

### Layer 3: Audit Trail (`prde/audit_log.py`)

Every PRDE execution generates a tamper-evident audit log:

- **Hash-chained events** — each log entry includes the hash of the previous entry
- **Event types tracked**: World generation, agent initialization, debate rounds, SPRT updates, verdict
- **Run snapshots** (`prde/run_snapshot.py`) — complete state capture at each pipeline stage
- **Immutable** — logs cannot be retroactively modified without breaking the hash chain

---

### Layer 4: Formal Verification

| Module | Purpose |
|--------|---------|
| `formal_claims.py` | Formal claim verification with logical constraints |
| `proof_bundle.py` | Cryptographic proof bundles for decision auditability |
| `claim_sealer.py` | Claims are sealed after generation — no post-hoc modification |
| `claim_immunity.py` | Certain claims are immune to specific attack types |
| `claim_projection.py` | Projects claims across world boundaries for consistency checking |

---

### Layer 5: Adversarial Resilience

PRDE is designed to withstand adversarial manipulation:

#### Red Team Runner (`prde/red_team_runner.py`)
Automated red-teaming campaigns that test:
- **Agent collusion** — two agents secretly aligning their arguments
- **Claim manipulation** — attempts to inject false evidence
- **SPRT gaming** — attempts to force convergence in a desired direction

#### Stress Harness (`prde/stress_harness.py`)
- Runs the pipeline under extreme conditions
- Tests edge cases (empty worlds, degenerate arguments, cyclic attacks)
- Validates numerical stability of QBAF under adversarial inputs

#### Misinterpretation Guard (`prde/misinterpretation_guard.py`)
- Detects when an agent misinterprets its world axioms
- Prevents arguments built on misunderstood premises

#### Negative Capability (`prde/negative_capability.py`)
- Enables agents to express "I don't know" within their world
- Prevents forced reasoning when evidence is insufficient

---

### Layer 6: Security Modules (`prde/security/`)

| Module | Purpose |
|--------|---------|
| `adversarial.py` | Defenses against adversarial inputs |
| `attestation.py` | Run attestation and verification |
| `consistency.py` | Cross-world consistency checking |
| `lineage.py` | Data lineage tracking (model, tokens, parameters) |
| `provenance.py` | Result provenance — traces output back to inputs |
| `trust_verdict.py` | Trust scoring for final verdicts |

---

### Layer 7: API Safety

| Guard | Implementation |
|-------|---------------|
| Rate limiting | Hard cap at 30 API calls per live run |
| Preflight validation | Connectivity + schema check before execution |
| Single-run enforcement | One live run per process |
| Budget estimation | Pre-execution cost estimation |
| Graceful degradation | Falls back to mock mode on API failure |

---

## UX Safety (`prde/ux_boundary.py`)

The UX layer enforces **what actions are allowed** in the frontend:

- Users cannot override a `FAILED_UNCERTAIN` verdict
- Users cannot selectively remove world models from the analysis
- Users cannot modify debate arguments after generation
- All user actions are logged and validated

---

## Mathematical Safety Properties

### QBAF Stability
- Damping factor `d = 2.5` mathematically proven to prevent oscillation
- 20 iterations guarantee convergence to fixed point in all tested graph topologies
- Sigmoid squashing ensures all values remain in `[0, 1]`

### SPRT Correctness
- Type I error (false fragile): `α = 0.01` (1%)
- Type II error (false robust): `β = 0.01` (1%)
- Neutral symmetry: `utility = 0.5 → LLR_delta = 0` (verified)
- Beta distribution parameters `(5,2)` / `(2,5)` provide clear separation between hypotheses
