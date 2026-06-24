# BEEMO — Voice Assistant Plan

## Context

An AI voice assistant themed after B.M.O. from Adventure Time, running on a Raspberry Pi 5
inside a 3D-printed shell with a screen. It needs **two LLM modes** — cloud (WiFi) and a
local on-device model — plus internet Q&A, calendar linking, reminders, and a screen face
whose animation changes with the assistant's state.

The two priorities driving every decision are **ease of development** and **ease of adding
new features later**.

Decisions confirmed:
- **Mode switching:** auto-fallback — use cloud when online, drop to local model offline.
- **Cloud LLM:** a free API. Default to **Google Gemini** free tier, behind a
  provider-agnostic interface so Groq/OpenAI/Claude can be swapped via config.
- **Speech:** fully local in both modes — `whisper.cpp` (STT) + `Piper` (TTS).
- **Animation:** pre-made sprite sheets, one set of frames per state.

---

## Core design idea (why this is easy to extend)

Two abstractions carry the whole project:

1. **A `Brain` interface with two implementations** (`CloudBrain`, `LocalBrain`) selected
   at runtime by a connectivity check. Everything upstream talks to one interface, so
   adding/swapping a model never touches the rest of the app.

2. **A tool/skill registry.** Every capability (web search, calendar, reminders, and
   anything future) is a self-contained "skill" module that declares a JSON schema and a
   Python function. The registry hands these to the LLM as function-calling tools.
   **Adding a feature = drop one file in `skills/` and register it.** No orchestration
   changes needed.

---

## Architecture

```
                 [ Microphone ]
                      |
              [ openWakeWord ]  always-on daemon thread; wakes on "Hey BEEMO"
                      |
              [ whisper.cpp STT ]  local, offline
                      |  transcribed text
                      v
        ┌──────── Orchestrator (state machine) ────────┐
        │  IDLE → LISTENING → THINKING → SPEAKING       │
        │                                               │
        │   Brain (auto-selected)                       │
        │     ├─ CloudBrain  (Gemini free API)          │
        │     └─ LocalBrain  (Ollama, small model)      │
        │                                               │
        │   Skill registry (function-calling tools):    │
        │     ├─ web_search    (internet Q&A)           │
        │     ├─ calendar      (Google Calendar)        │
        │     └─ reminders     (APScheduler + SQLite)   │
        └───────────────────────┬───────────────────────┘
                 |                          |
          [ Piper TTS ] → speaker     state events (WebSocket)
                                            |
                                  [ FastAPI server ]
                                            |
                              [ Chromium kiosk / browser ]
                                  sprite-sheet animator
```

State flows one way: the orchestrator owns the state machine and **broadcasts every state
change over WebSocket**; the frontend just reacts. Reminders firing also push a state
event (→ SPEAKING) so BEEMO can announce them unprompted.

---

## Technology stack

| Layer | Choice | Why |
|---|---|---|
| Language (backend) | Python 3.11+, `asyncio` | Event-driven fits naturally; huge ecosystem |
| Wake word | `openwakeword` | CPU-light, offline, MIT; start with built-in model |
| STT | `whisper.cpp` (tiny.en/base.en) | Fast offline on Pi 5; subprocess wrapper |
| Cloud LLM | **Google Gemini** (free tier) via official SDK | Free, strong function calling, streaming |
| LLM abstraction | Custom `Brain` interface | Swap provider in one config line |
| Local LLM | **Ollama** + `qwen2.5:3b` (or `llama3.2:3b`) | Runs on Pi 5; Qwen 2.5 has good tool-calling for a small model |
| TTS | `Piper` | Designed for Pi-class CPU; offline; consistent voice |
| Scheduler | `APScheduler` + SQLite | Persistent reminders that survive reboot |
| Calendar | Google Calendar API (`google-api-python-client`) | OAuth; online-only feature (acceptable) |
| Web server | `FastAPI` + `uvicorn` | Async, tiny, native WebSocket |
| Frontend | Vanilla JS + Canvas sprite animator | No build step; full control; runs in kiosk Chromium |
| Autostart | `systemd` (Pi) | Standard service management |

**Why Gemini as the default free API:** generous free tier, first-class function calling
(needed for calendar/reminders/search), and streaming. Because it sits behind the `Brain`
interface, switching to Groq (also free, OpenAI-compatible) or Claude later is a config change.

**Note on local tool-calling:** small local models call tools less reliably than cloud
models. `LocalBrain` still answers questions, but in offline mode skill use degrades
gracefully (e.g. calendar/web search report "I need WiFi for that").

---

## Proposed file structure

```
BEEMO/
├── beemo/
│   ├── config.py               # paths, API keys (from .env), model names, system prompt
│   ├── main.py                 # entry point: starts orchestrator + FastAPI together
│   ├── core/
│   │   ├── orchestrator.py     # state machine + main loop; the only "controller"
│   │   ├── state.py            # State enum (IDLE/LISTENING/THINKING/SPEAKING/SLEEPING)
│   │   ├── connectivity.py     # is_online() check → picks cloud vs local Brain
│   │   ├── wake_word.py        # openWakeWord listener thread
│   │   ├── stt.py              # whisper.cpp subprocess wrapper
│   │   └── tts.py              # Piper → audio out
│   ├── brain/
│   │   ├── base.py             # Brain interface: respond(text, tools) -> stream
│   │   ├── cloud.py            # CloudBrain (Gemini)
│   │   ├── local.py            # LocalBrain (Ollama)
│   │   └── router.py           # auto-fallback selection logic
│   ├── skills/                 # ← ADD A FEATURE = ADD A FILE HERE
│   │   ├── registry.py         # collects skills, builds tool schemas for the LLM
│   │   ├── web_search.py       # internet Q&A
│   │   ├── calendar.py         # Google Calendar read/create
│   │   └── reminders.py        # APScheduler-backed reminders
│   ├── server/
│   │   ├── app.py              # FastAPI app + /ws WebSocket state broadcaster
│   │   └── static/
│   │       ├── index.html
│   │       ├── beemo.js        # state-driven sprite animator
│   │       ├── beemo.css
│   │       └── sprites/        # one sheet per state (idle, talking, loading, sleeping)
│   └── data/
│       └── beemo.db            # SQLite: reminders + conversation memory
├── scripts/
│   ├── setup_pi.sh             # apt installs, venv, build whisper, pull models
│   ├── build_whisper.sh
│   └── download_models.sh      # whisper model + piper voice
├── requirements.txt
├── .env.example                # GEMINI_API_KEY, LLM_PROVIDER, GOOGLE_CALENDAR creds
└── README.md
```

---

## Crucial classes and how they connect

Three objects own everything: **`Orchestrator`** (the controller), the **`Brain`**
(thinking), and the **`StateBroadcaster`** (telling the screen what to draw). Everything
else is a helper one of these three owns.

```
WakeWord ─┐
          ├─► Orchestrator ─► Brain ─► SkillRegistry ─► Skill
STT  ─────┘       │  ▲                      │
                  │  └──────────────────────┘
                  ▼
            StateBroadcaster ─► (WebSocket) ─► frontend animator
                  │
TTS ◄─────────────┘
```

### `State` + the state machine
`State` enum: `IDLE · LISTENING · THINKING · SPEAKING · SLEEPING`. The machine is just a
`current_state` field **owned by the `Orchestrator`** plus `set_state(new_state)`. Design
rule: **nobody sets state except through the Orchestrator**, and every `set_state` both
updates the field *and* pushes to the `StateBroadcaster`. That single chokepoint keeps the
screen always in sync.

### `Orchestrator` — the only controller
Owns the conversation loop and the state field; holds a `Brain`, `STT`, `TTS`, `WakeWord`,
`StateBroadcaster`, and short conversation `history`.
- `on_wake()` — from WakeWord; IDLE→LISTENING, start STT.
- `on_transcript(text)` — from STT; →THINKING, call `brain.respond(...)`, stream into TTS,
  →SPEAKING then →IDLE.
- `set_state(state)` — the one chokepoint.
- `announce(text)` — for reminders firing unprompted: jump to SPEAKING and speak.

Receives events *from* WakeWord and STT (callbacks); drives *to* Brain, TTS, broadcaster.
The only class that knows the full flow.

### `Brain` interface + implementations + router
Interface: `respond(user_text, history, tools) -> stream of text chunks / tool calls`.
- `CloudBrain` wraps Gemini; `LocalBrain` wraps Ollama — identical signature.
- `BrainRouter` is what the Orchestrator holds; on each turn it checks
  `connectivity.is_online()` and returns the right Brain. Orchestrator calls
  `router.current().respond(...)` and never thinks about modes.

Key relationship: **`Brain` ↔ `SkillRegistry` is a loop** — model asks for a tool →
registry runs it → result back to model → model continues. The Orchestrator is not in
that inner loop.

### `Skill` + `SkillRegistry`
Every feature file exports a `Skill`: `name`, `description`, `schema` (JSON), and
`handle(**kwargs) -> str`. The registry exposes `tool_schemas()` (handed to the Brain) and
`dispatch(name, args)` (routes a tool call to the right `handle()`). Adding a feature =
write one file + register it. `reminders.handle()` also talks to the scheduler and can call
`Orchestrator.announce()` when a reminder fires.

### `STT` / `TTS` — thin device wrappers
`STT` wraps the whisper.cpp subprocess (`start()`/`stop()`, emits final transcripts via a
callback). `TTS` wraps Piper (`speak()` / `speak_stream()` so the first sentence plays while
the rest generates). Orchestrator mutes STT while TTS is active to avoid self-transcription.
Both owned and called by the Orchestrator only.

### `WakeWord` — always-on trigger
Daemon thread running openWakeWord on mic chunks; its only output is a callback into
`Orchestrator.on_wake()`. Maximally decoupled.

### `StateBroadcaster` — backend↔frontend bridge
Owned by the FastAPI server, called by the Orchestrator. Holds connected WebSocket clients;
`connect`/`disconnect`/`broadcast(state, **meta)`. The one edge crossing Python↔JS, and it's
one-directional (backend → screen).

### Frontend `BeemoAnimator` (JS)
Opens the WebSocket, holds a `state → sprite sheet + frame timing` map, and swaps the looping
sheet on each incoming `{state}` message. Pure renderer — never decides, only reflects.

### A full turn in motion
1. WakeWord hears phrase → `on_wake()` → `set_state(LISTENING)`; STT starts.
2. User speaks → STT → `on_transcript(text)` → `set_state(THINKING)`.
3. Orchestrator calls `router.current().respond(text, history, registry.tool_schemas())`.
4. Brain streams; tool call → `registry.dispatch(...)` → `Skill.handle()` → result back to
   Brain → continues.
5. As sentences complete → `set_state(SPEAKING)`, pipe to TTS; STT muted.
6. Stream ends → `set_state(IDLE)`. Later a reminder fires → `Skill` → `announce(...)` →
   back to SPEAKING.

**Two relationships to remember:** everything routes through the Orchestrator *except* the
Brain↔Skill inner loop; and state changes only happen via `set_state`, which is also the
only thing that talks to the screen.

---

## Build phases

Each phase is independently runnable and testable on a dev machine before the Pi.

**Phase 1 — Skeleton + state machine + frontend loop.** `orchestrator.py` with the State
enum and a FastAPI `/ws` broadcaster; sprite animator that switches sheets on state events;
a manual test script emitting IDLE→LISTENING→THINKING→SPEAKING→SLEEPING. *Test: animations
switch correctly in a browser.*

**Phase 2 — Local speech in/out.** Wrap whisper.cpp (STT) and Piper (TTS). Loop: speak →
transcribe → echo back. *Test: BEEMO repeats what you say aloud.*

**Phase 3 — Brain + auto-fallback.** Implement `Brain`, `CloudBrain` (Gemini), `LocalBrain`
(Ollama), `router.py`. Add the BEEMO persona system prompt + short memory. *Test:
in-character answers online; unplug WiFi → falls back to local.*

**Phase 4 — Skill registry + first skills.** Build the registry and wire function calling.
Implement `web_search`, `reminders` (APScheduler + SQLite, fired-reminder → SPEAKING
announcement), and `calendar` (Google OAuth). *Test: search / reminder / calendar each
trigger the right tool.*

**Phase 5 — Wake word.** Add openWakeWord daemon; only listen after the wake phrase; mute mic
during SPEAKING. *Test: ignores ambient noise, activates on wake word, completes full loop.*

**Phase 6 — Raspberry Pi deployment.** `setup_pi.sh` (apt deps, venv, build whisper, pull
Ollama model + Piper voice); two `systemd` units (backend + Chromium kiosk); ALSA config by
device name; local model as offline default. *Test: Pi boots straight into a working animated
BEEMO with no keyboard.*

---

## Verification

- **Phase 1:** browser at `localhost:8000` shows the face; test script transitions states.
- **Phase 2:** spoken phrase is transcribed and read back via Piper.
- **Phase 3:** correct in-character answers online; graceful local fallback offline.
- **Phase 4:** each of search / reminder / calendar fires its tool; a reminder fires later
  and BEEMO announces it.
- **Phase 5:** wake-word gating works; no self-transcription during speech.
- **Phase 6:** clean autostart on Pi hardware, mic + speaker + display all functional.

---

## Open considerations (not blockers)

- **Custom "Hey BEEMO" wake word** needs a trained model (~100 samples); start with an
  openWakeWord built-in as a stand-in.
- **Calendar/web search are online-only**; in local mode BEEMO politely says it needs WiFi.
- **Pi thermals/latency:** small local model is slow; cap response length in the system
  prompt and stream TTS sentence-by-sentence for fast first sound.
