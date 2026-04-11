# BEEMO - Implementation Plan

BEEMO is an AI voice assistant themed after BMO from Adventure Time, designed to run on a Raspberry Pi inside a 3D-printed shell. It uses local speech recognition and operates in a hybrid online/offline mode: when internet is available it uses the Claude API and live data feeds (weather, news, search); when offline it falls back to a local `phi3:mini` via Ollama.

---

## Current State

| Component | Status | Notes |
|-----------|--------|-------|
| whisper.cpp (speech-to-text) | Done | Compiled, models downloaded (tiny.en, base.en) |
| Python backend orchestration | Done | `totext/voice-to-text.py` — manages whisper subprocess, Ollama fallback |
| Voice command dispatch | Done | wake up, time, shutdown → Ollama for everything else |
| Ollama integration | Done | `phi3:mini` model, offline fallback LLM |
| Internet connectivity | Planned | Weather, news, web search, Claude API with offline fallback |
| Config / secret management | Planned | `.env` file for API keys, `.gitignore` |
| JavaScript frontend | Not started | Animations, display, UI |
| Backend ↔ Frontend bridge | Not started | IPC/WebSocket between Python and JS |
| Raspberry Pi deployment | Not started | Config, autostart, hardware wiring |

---

## Tech Stack

### Speech Recognition
- **whisper.cpp** — C++ port of OpenAI Whisper, runs fully offline
  - Model: `ggml-base.en.bin` (recommended over tiny for Pi 4+)
  - Mode: `whisper-stream` subprocess with sliding window VAD

### Backend
- **Python 3.12** — orchestration layer
  - Manages whisper subprocess, parses output
  - Routes commands to handlers or LLM
  - Exposes a WebSocket server for the frontend
- **Ollama** — local LLM inference (offline fallback)
  - Model: `phi3:mini` (lightweight, Pi-capable)
  - Consider `llama3.2:1b` or `gemma2:2b` as alternatives depending on Pi RAM
- **Claude API** (`claude-haiku-4-5-20251001`) — cloud LLM when online
  - Faster and more capable than `phi3:mini`
  - Used for general queries AND to summarise internet API data into voice-friendly responses
  - Falls back to Ollama automatically when offline

### Internet Features
- **Weather**: `wttr.in` JSON API — free, no key, IP-based geolocation
  - Override location with `WEATHER_LOCATION` in `.env`
- **News**: NewsAPI.org — top headlines, requires `NEWS_API_KEY`
- **Web search**: DuckDuckGo Instant Answer API — free, no key, returns concise `AbstractText`
  - Upgrade path: Brave Search API (`BRAVE_SEARCH_API_KEY`) for full web results
- **Connectivity check**: `HEAD https://1.1.1.1` with 2s timeout before each internet call
- **Config**: `.env` file (gitignored) loaded via `python-dotenv` at startup

### Frontend
- **Electron** — desktop app shell wrapping a web UI
  - Runs locally on the Pi's display output (HDMI or DSI ribbon panel)
  - Receives events from the Python backend via WebSocket
  - Renders BMO-themed animations and chat responses
  - **Alternative**: plain web app served by Python (Flask/FastAPI) opened in Chromium kiosk mode — simpler, no Electron overhead, better for Pi
  - **Recommendation**: use Chromium kiosk mode + a local HTML/JS/CSS app; avoids Electron's RAM cost on Pi

### Frontend Tech (inside the app)
- **HTML5 Canvas or CSS animations** — BMO face/expressions
- **Vanilla JS or Svelte** — lightweight, no heavy framework
  - Svelte is recommended: compiles to vanilla JS, minimal bundle, reactive
- **WebSocket client** — connects to Python backend

### Communication Layer
- **WebSockets** — bidirectional, event-driven, low latency
  - Python: `websockets` library (or `fastapi` + `uvicorn` with native WS support)
  - JS: native `WebSocket` API
  - Events flow: speech detected → backend processes → emits event → frontend animates

### Hardware / Deployment
- **Raspberry Pi 4** (2GB+ RAM recommended) or Pi 5
- **USB microphone** or ReSpeaker HAT for better audio pickup
- **Display**: small HDMI display or DSI touchscreen panel inside the shell
- **Speaker**: USB or 3.5mm audio out
- **OS**: Raspberry Pi OS Lite + LXDE (or full desktop for simplicity)
- **Autostart**: systemd service for Python backend + Chromium kiosk for frontend

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐    ┌───────────────────────────────┐
│                    Raspberry Pi                          │    │           Internet             │
│                                                         │    │                               │
│  ┌──────────────┐    subprocess    ┌─────────────────┐  │    │  ┌─────────────────────────┐  │
│  │  whisper.cpp │ ─────────────── │  Python Backend  │  │    │  │  Claude API             │  │
│  │ (whisper-    │  stdout (text)  │  (voice-to-      │──┼────┼─►│  (haiku-4-5, general Q) │  │
│  │  stream)     │                 │   text.py)       │  │    │  └─────────────────────────┘  │
│  └──────────────┘                 │                  │  │    │                               │
│         ▲                         │  - command router│  │    │  ┌─────────────────────────┐  │
│         │ microphone audio        │  - internet_cmds │──┼────┼─►│  wttr.in (weather)      │  │
│         │                         │  - Ollama client │  │    │  └─────────────────────────┘  │
│  ┌──────┴──────┐  (offline only)  │  - WS server     │  │    │                               │
│  │     USB     │                  └────────┬─────────┘  │    │  ┌─────────────────────────┐  │
│  │    Mic      │                           │ WebSocket  │    │  │  NewsAPI.org (news)     │──┼─►
│  └─────────────┘                           │            │    │  └─────────────────────────┘  │
│                                   ┌────────▼─────────┐  │    │                               │
│  ┌─────────────┐                  │  JS Frontend     │  │    │  ┌─────────────────────────┐  │
│  │   Ollama    │◄─(offline only)──│  (Chromium kiosk)│  │    │  │  DuckDuckGo (search)    │  │
│  │  (phi3:mini)│                  │                  │  │    │  └─────────────────────────┘  │
│  └─────────────┘                  │  - BMO face/anim │  │    └───────────────────────────────┘
│                                   │  - speech bubble │  │
│                                   │  - state display │  │
│                                   └────────┬─────────┘  │
│                                            │            │
│                                   ┌────────▼─────────┐  │
│                                   │  HDMI/DSI Display│  │
│                                   └──────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## WebSocket Event Protocol

All events are JSON objects with a `type` field.

### Backend → Frontend

| Event | Payload | Trigger |
|-------|---------|---------|
| `listening` | `{}` | Idle, waiting for speech |
| `thinking` | `{ input: string }` | Speech detected, processing |
| `speaking` | `{ text: string }` | LLM response ready, TTS playing |
| `wake_up` | `{}` | "wake up" command detected |
| `shutdown` | `{}` | "shut down" command detected |
| `time_response` | `{ time: string }` | "what's the time" command |
| `weather_response` | `{ text: string }` | Weather query answered |
| `news_response` | `{ text: string }` | News query answered |
| `search_response` | `{ text: string }` | Web search answered |
| `offline` | `{}` | Internet feature attempted while offline |
| `error` | `{ message: string }` | Any error state |

### Frontend → Backend

| Event | Payload | Use |
|-------|---------|-----|
| `ready` | `{}` | Frontend signals it has loaded |
| `animation_done` | `{ animation: string }` | Frontend signals animation complete |

---

## Implementation Steps

### Phase 1 — Internet Connectivity (1–2 days)
- [ ] Create `.gitignore` at repo root (ignore `.env`, `__pycache__`, `totext/ollama-env/`)
- [ ] Create `totext/.env` with keys: `ANTHROPIC_API_KEY`, `NEWS_API_KEY`, `WEATHER_LOCATION` (optional)
- [ ] Add `anthropic` and `python-dotenv` to `totext/requirements.txt` and install into venv
- [ ] Create `totext/internet_commands.py` with:
  - `is_online()` — `HEAD https://1.1.1.1` with 2s timeout
  - `get_weather()` — wttr.in JSON, summarised by Claude
  - `get_news()` — NewsAPI top 5 headlines, summarised by Claude
  - `web_search(query)` — DuckDuckGo Instant Answer, answered by Claude
  - `ask_claude(text)` — general queries when online (replaces Ollama in `else` branch)
  - `_summarise_with_claude(data_context, user_query)` — private helper for API data → voice text
- [ ] Update `totext/voice-to-text.py`:
  - Add `load_dotenv` before all imports that read `os.environ`
  - Add keyword tuples (`WEATHER_KEYWORDS`, `NEWS_KEYWORDS`, `SEARCH_KEYWORDS`) as module-level constants
  - Add `elif` branches for weather, news, search before the existing `else`
  - In `else` branch: call `ask_claude()` if online, Ollama if offline
  - Add `_extract_search_query()` helper to strip trigger phrases from utterance
  - Update system prompt with BEEMO personality + voice output constraints (no markdown, ≤3 sentences)
- [ ] Test each handler independently via a `__main__` block in `internet_commands.py` before full integration

### Phase 2 — Backend WebSocket Server (1–2 days)
- [ ] Add `websockets` (or `fastapi[websocket]`) to `requirements.txt`
- [ ] Refactor `voice-to-text.py` to emit WebSocket events at each state transition
  - `listening` when idle
  - `thinking` when speech captured
  - `speaking` with LLM response text
  - `wake_up`, `time_response`, `weather_response`, `news_response`, `search_response`, `offline`, `shutdown`
- [ ] Run WS server on `ws://localhost:8765`
- [ ] Test events with `wscat` or a simple browser console before building UI

### Phase 3 — Frontend Skeleton (2–3 days)
- [ ] Set up a minimal HTML/CSS/JS project (or Svelte if preferred)
- [ ] Draw BMO's face using Canvas or SVG — static first, then animated
  - Idle: default BMO face with blinking eyes
  - Thinking: eyes shift, loading indicator
  - Speaking: mouth animates, speech bubble shows text
  - Wake up: screen flash / boot animation
- [ ] Implement WebSocket client that receives backend events and triggers animations
- [ ] State machine: `idle → listening → thinking → speaking → idle`

### Phase 4 — Text-to-Speech (1 day)
- [ ] Add TTS so BEEMO speaks responses aloud
  - **Option A**: `pyttsx3` (offline, fast, runs on Pi) — simplest
  - **Option B**: `espeak-ng` via subprocess (already likely on Pi OS)
  - **Option C**: `Coqui TTS` (better voice quality, heavier)
  - **Recommendation**: start with `pyttsx3`, upgrade later
- [ ] Emit `speaking` event only after TTS begins playing
- [ ] Frontend lip-sync animation plays during TTS duration

### Phase 5 — Integration & Polish (2–3 days)
- [ ] Wire all phases together end-to-end
- [ ] Tune whisper VAD thresholds and step/length for responsiveness
- [ ] Handle edge cases: no speech, background noise, very long responses
- [ ] Add a visual "wake word" indicator so user knows BEEMO is listening
- [ ] Test internet features with Pi connected and disconnected to verify offline fallback

### Phase 6 — Raspberry Pi Deployment (2–3 days)
- [ ] Test full stack on Pi hardware (check RAM usage with phi3:mini)
- [ ] If RAM is tight: switch to `llama3.2:1b` or use quantized models
- [ ] Configure Chromium to launch in kiosk mode pointing to `localhost:3000`
- [ ] Write systemd service files:
  - `beemo-backend.service` — starts Python backend on boot
  - `beemo-frontend.service` — starts Chromium kiosk after backend is ready
- [ ] Set up audio: confirm ALSA/PulseAudio routes mic input and speaker output correctly
- [ ] Ensure `.env` is present on the Pi with production API keys
- [ ] Test cold boot → fully operational cycle (online and offline)

### Phase 7 — Shell & Hardware Integration (ongoing)
- [ ] Finalize display choice and mount inside 3D shell
- [ ] Route USB mic and speaker through shell
- [ ] Optional: GPIO button for push-to-talk (reduces false activations)
- [ ] Optional: LED ring (NeoPixel) for visual feedback when listening
- [ ] Power management: ensure clean shutdown on power cut (UPS HAT or `fake-hwclock`)

---

## Open Questions / Decisions to Make

| Question | Options | Recommendation |
|----------|---------|----------------|
| Frontend framework | Vanilla JS, Svelte, React | Svelte — small output, reactive |
| TTS engine | pyttsx3, espeak-ng, Coqui | pyttsx3 to start, Coqui later |
| LLM on Pi (offline) | phi3:mini, llama3.2:1b, gemma2:2b | Benchmark all three on target Pi |
| Cloud LLM | Claude, OpenAI, Gemini | **Decided: Claude haiku-4-5** |
| Weather API | wttr.in, OpenWeatherMap | **Decided: wttr.in** (no key) |
| News API | NewsAPI.org, RSS feeds | **Decided: NewsAPI.org** |
| Search API | DuckDuckGo, Brave Search | **Decided: DDG** (no key); Brave as upgrade |
| Display size | 3.5" TFT, 5" HDMI, 7" DSI | Depends on shell design |
| Mic input | USB mic, ReSpeaker HAT | ReSpeaker HAT for better noise rejection |
| Wake word | Always-on VAD (current), dedicated wake word | Add Porcupine/OpenWakeWord later |

---

## File Structure (Target)

```
BEEMO/
├── PLAN.md                  # This file
├── .gitignore               # Ignores .env, __pycache__, totext/ollama-env/
├── backend/                 # Target layout after refactor
│   ├── main.py              # Refactored voice-to-text with WS server
│   ├── commands.py          # All command handlers incl. internet features
│   ├── tts.py               # Text-to-speech wrapper
│   ├── ollama_client.py     # Offline Ollama wrapper
│   ├── cloud_client.py      # Claude API wrapper
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── src/
│   │   ├── main.js (or App.svelte)
│   │   ├── beemo-face.js    # Canvas/SVG face animations
│   │   └── ws-client.js     # WebSocket event handler
│   └── assets/
│       └── sounds/          # Optional sound effects
├── deploy/
│   ├── beemo-backend.service
│   └── beemo-frontend.service
├── totext/                  # Current working directory (pre-refactor)
│   ├── voice-to-text.py     # Main orchestration script
│   ├── internet_commands.py # Internet feature handlers (weather/news/search/Claude)
│   ├── requirements.txt
│   ├── .env                 # API keys — gitignored, never committed
│   └── run.sh               # Venv activation + launch script
└── whisper/                 # Existing whisper.cpp build
```

---

## Notes

- The `whisper/` directory contains the full whisper.cpp source and build — it does not need to be touched unless re-compiling for the Pi's ARM architecture.
- When cross-compiling whisper for Pi, use `cmake -DWHISPER_SDL2=ON ..` and ensure `libsdl2-dev` is installed.
- The Pi 4 (4GB) can comfortably run `phi3:mini` via Ollama; the Pi 4 (2GB) may be tight — monitor with `htop`.
- BMO character guidance: keep responses short and playful. The system prompt should enforce no markdown, no bullet points, ≤3 sentences — output goes directly to TTS.
- **Never commit `.env`** — it contains API keys. The `.gitignore` covers this, but double-check before any `git add`.
- `httpx` is already installed as an Ollama dependency — no need to add it to `requirements.txt` for internet calls.
- The `internet_commands.py` module is designed to move wholesale into `backend/commands.py` during the future refactor — keep internet logic self-contained within it.
