# Gemini Integration

> How PRDE interfaces with Google's Gemini API

---

## Overview

PRDE uses Gemini as the reasoning backbone for its 5 reality-bound agents. Each agent operates within a **strictly isolated world model** and generates structured JSON arguments for the adversarial debate.

---

## Client Architecture

PRDE supports two client modes:

### Mock Client (`prde/agent.py` — `MockGeminiClient`)
- **Zero API calls** — fully deterministic
- Returns pre-computed responses for testing
- Identical interface to live client
- Used by default when no `--live` flag is passed

### Live Client (`prde/llm/gemini_live.py` — `GeminiLiveClient`)
- Connects to Google Gemini API
- Requires `GOOGLE_API_KEY` or `GEMINI_API_KEY` environment variable
- Supports configurable rate limiting via `call_delay` parameter
- All outputs are **schema-validated JSON** via Gemini's structured output

---

## Configuration

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `GOOGLE_API_KEY` | Primary Gemini API key |
| `GEMINI_API_KEY` | Alternate Gemini API key |
| `GOOGLE_GENAI_API_KEY` | Third fallback key |
| `LLM_MODE` | Force mode: `gemini` or `mock` |

### CLI Flags

```bash
python run_prde.py                    # Mock mode (default)
python run_prde.py --validate         # Single-call API validation
python run_prde.py --live             # Live Gemini mode
python run_prde.py --live --delay 5   # Live with 5s delay between calls
python run_prde.py --live --delay auto # Auto-delay based on RPM
```

---

## Gemini Features Used

### 1. Structured JSON Output
All agent responses are schema-validated. The API enforces JSON output matching predefined schemas for:
- World model generation
- Argument construction (claim + evidence + confidence)
- Decision stances

### 2. Thought Signatures
Gemini's thought process is captured as **thought signatures** — opaque tokens that persist state across multi-turn debate rounds. This enables agents to maintain coherent reasoning across rounds.

### 3. Thinking Levels
Architecture-locked reasoning depth per pipeline stage (not user-configurable):
- **LOW** — Quick validation tasks (e.g., preflight checks)
- **MEDIUM** — Standard reasoning (e.g., world generation)
- **HIGH** — Deep analysis (e.g., adversarial debate arguments)

### 4. Long Context
Multi-turn adversarial debates require maintaining full debate history. Gemini's long context window enables agents to reference and counter earlier arguments.

---

## Safety Guards

### Rate Limiting (`prde/llm/rate_limit.py`)
- Tracks API calls per session
- Hard cap at 30 calls per live run
- Budget estimation before execution
- Configurable delay between calls

### Preflight Validation (`prde/llm/preflight.py`)
- Validates API connectivity before committing to a full run
- Checks schema enforcement
- Verifies thought signature availability
- Must pass before `--live` mode executes

### Single-Run Enforcement (`prde/llm/live_guard.py`)
- Each process gets exactly **one** live run
- Prevents accidental quota exhaustion
- State tracked via `live_mode_guard.json`

---

## API Call Flow

```
run_prde(query, client)
    │
    ├── Decision compilation (0 API calls — local)
    │
    ├── World generation (1-3 API calls)
    │   └── Gemini generates 5 scenario descriptions
    │
    ├── Agent initialization (0 API calls — local binding)
    │
    └── Debate rounds (2-20 API calls)
        ├── Round N: Agent generates argument → 1 API call
        ├── QBAF recomputation → 0 API calls (local math)
        └── SPRT evaluation → 0 API calls (local math)
```

**Typical mock run**: 0 API calls (instant)
**Typical live run**: 10-25 API calls (with rate limiting)
