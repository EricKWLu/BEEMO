# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What BEEMO is

An AI voice assistant themed after B.M.O. from Adventure Time, intended to run on a
Raspberry Pi 5 inside a 3D-printed shell with a screen. It has two LLM modes — cloud
(Gemini, when online) and local (Ollama, offline) — with automatic fallback. Speech is
fully local (whisper.cpp for STT, Piper for TTS). A web frontend renders an animated BEEMO
face that reacts to the assistant's state.

**`PLAN.md` is the source of truth** for architecture, the class design, the tech stack, and
the phased build order. Read it before making structural changes.

## Architecture invariants (do not break these)

These two rules are the backbone of the design — preserve them in any change:

1. **State changes only happen through `Orchestrator.set_state()`.** That method is the
   single place that updates the state field *and* notifies the frontend via the
   `StateBroadcaster`. Never set state from elsewhere or push to the WebSocket directly.
2. **Everything routes through the `Orchestrator` except the `Brain` ↔ `SkillRegistry`
   inner loop.** STT, TTS, WakeWord, and the broadcaster are dumb helpers the Orchestrator
   owns; they don't know about each other.

Other principles:
- **Adding a feature = add one file in `beemo/skills/` and register it.** Each skill exports
  `name`, `description`, `schema` (JSON), and `handle(**kwargs) -> str`. Do not bolt feature
  logic into the orchestrator.
- **The `Brain` interface hides online/offline.** Code above the `BrainRouter` must never
  branch on connectivity — the router picks `CloudBrain` vs `LocalBrain`.
- Backend → frontend communication is **one-directional** over the `/ws` WebSocket.

## Project layout

See PLAN.md for the full tree. Backend lives under `beemo/` (`core/`, `brain/`, `skills/`,
`server/`); the frontend is vanilla JS + Canvas under `beemo/server/static/`. No JS build
step. Deployment scripts live in `scripts/`.

## Conventions

- Python 3.11+, `asyncio`. Backend code is async; keep blocking work (subprocess, model
  inference) off the event loop.
- Secrets come from `.env` (see `.env.example`); never hardcode API keys.
- The Pi runs the local model by default; the dev machine uses cloud. Don't assume either —
  go through `connectivity.is_online()` / the router.

## Running (dev machine)

Once implemented:
- Install deps: `pip install -r requirements.txt`
- Start everything: `python -m beemo.main` (launches orchestrator + FastAPI server)
- Open the face: `http://localhost:8000`

Per-phase run/test instructions live in PLAN.md under "Build phases" and "Verification".

## When unsure

Prefer extending via the skill registry or a new `Brain` implementation over editing the
orchestrator. If a change would require the orchestrator to know about a specific feature or
provider, reconsider — that usually signals it belongs behind one of the two abstractions.

## Coding

Do NOT code large chunks of code by yourself. This project is mostly for self-learning so instead when prompted provide helpful guidance on what to do and give sample code. Do not give the full solution. 