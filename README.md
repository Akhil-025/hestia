# Hestia

**Hestia** is a local-first, modular personal AI assistant. It brings your documents, memory, photos, email, calendar,
money, health, habits, writing and engineering work together in one assistant that runs on your own machine.

Think of it as a **private, extensible operating system for your life**.

---

## Overview

Most AI tools are fragmented: one for notes, one for documents, one for photos, one for money.

Hestia is a **synthesis system**. Fifteen modules, each named after a Greek god, share one router, one memory and
one event bus, so a single question can draw on several of them at once. Everything is stored locally, and nothing
leaves your machine unless you turn on an integration that needs it (Gmail, Telegram, web search).

---

## What Hestia Can Do

- Answer from your own documents, with page-cited sources, and search every drive on your laptop
- Remember facts, preferences and past conversations, linked into a memory web
- Understand photos and screenshots: captions, text, places, faces (opt-in) and measured parts
- Handle email, calendar, reminders, timers, time zones and scheduling
- Track money, investments, risk, health, sleep, habits and goals
- Proofread and edit writing, including Word documents
- Do mechanical engineering work: calculations, materials, CAD, meshing, FEM, CFD, manufacturing and 3D printing
- Browse the web and automate pages
- Talk with you in real time by voice, in the web UI, on the desktop or over Telegram

---

## Why Hestia

- **Local-first**: your data stays on your machine
- **Unified**: memory, documents, media and personal data in one system
- **Cross-module reasoning**: one answer can combine several modules
- **Modular**: each module is self-contained and can be switched off
- **Deterministic routing**: Hecate routes by registry lookup and ordered rules, not by a model call, so the same
  input always reaches the same module and every decision can be traced
- **Self-checking**: it logs its mistakes, learns from corrections and reports its own health

---

## Architecture

### Execution flow

Every request takes the same path. Modules never call each other directly; Hecate owns routing.

```mermaid
flowchart TD
    U([User input]) --> H[Hestia core\nNLU + context]
    H --> HE{Hecate\nrouting}

    HE -->|primary route| M1[Primary module]
    HE -.->|context enrichment| M2[Supporting module]

    M2 -.->|context| M1

    M1 --> S[Hestia core\nresponse]
    S --> R([Reply: text, voice, web or Telegram])

    style U   fill:#E1F5EE,stroke:#0F6E56,color:#085041
    style R   fill:#E1F5EE,stroke:#0F6E56,color:#085041
    style H   fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    style HE  fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    style S   fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    style M1  fill:#E6F1FB,stroke:#185FA5,color:#0C447C
    style M2  fill:#EAF3DE,stroke:#3B6D11,color:#27500A
```

> **Design contract:** Hecate is the single source of routing truth. Context enrichment (dashed lines) only adds
> information; the primary module always owns the reply.

### How modules cooperate

Every piece of data has exactly one owning module (`config/ownership.yaml`), and no module imports or holds
another. They cooperate in three ways, all through Hestia's platform layer:

| Channel | Use | Example |
|---|---|---|
| **Events** (`contracts/events/`) | "This happened"; any module may react | Iris publishes `receipt.detected`; Pluto offers to log it |
| **Queries** (`QUERIES`, read-only) | "What do you know about X?" | Dionysus asks Chronos for free time and Pluto for budget left |
| **Plans** (Hecate) | "Please do X", as a step the autonomy policy checks | Metis asks Orpheus to draft; Orpheus asks Metis to polish |

Plans run under an **autonomy policy**: reading never needs a yes, local changes run and tell you, and anything
that sends, pays or deletes always asks first (a hard ceiling you can't lift). Each action earns trust as you
accept it, and you can let a trusted one run on its own ("you can log water without asking").

Hestia decides what reaches you. Modules raise alerts, risks, overdue follow-ups and goals at risk; the
**attention engine** ranks them, speaks only what is urgent or important (a few an hour at most, held during focus
sessions), and puts the rest in your inbox and morning brief. You can mute a kind ("stop reading out price
alerts"), and set your own **rules** ("when I finish a focus session, log a glass of water").

`python scripts/build_manifests.py --check` and `tests/test_boundaries.py` keep this honest: imports, ownership,
single writers, event contracts and duplicate intents are checked on every test run, against an empty baseline.

### Modules

```mermaid
graph TD
    subgraph T1["Control"]
        HESTIA[Hestia\norchestration + NLU]
        HECATE[Hecate\nrouting + decisions]
    end

    subgraph T2["Knowledge"]
        MNEM[Mnemosyne\nmemory web]
        ATHENA[Athena\ndocuments + research]
        IRIS[Iris\nphotos + vision]
    end

    subgraph T3["Action"]
        HERMES[Hermes\nemail + calendar]
        CHRONOS[Chronos\ntime + reminders]
        HEPH[Hephaestus\nengineering + browser + tools]
    end

    subgraph T4["Personal"]
        PLUTO[Pluto\nfinance]
        APOLLO[Apollo\nhealth]
        ARTEMIS[Artemis\nhabits + goals]
        DIONYSUS[Dionysus\nleisure]
    end

    subgraph T5["Thinking + creating"]
        ARES[Ares\nstrategy + decisions]
        METIS[Metis\nwriting]
        ORPHEUS[Orpheus\ncreative work]
        ORACLE[Oracle\nforesight]
    end

    HESTIA --> HECATE
    HECATE --> MNEM & ATHENA & IRIS
    HECATE --> HERMES & CHRONOS & HEPH
    HECATE --> PLUTO & APOLLO & ARTEMIS & DIONYSUS
    HECATE --> ARES & METIS & ORPHEUS & ORACLE

    style T1 fill:#EEEDFE,stroke:#534AB7,color:#26215C
    style T2 fill:#E6F1FB,stroke:#185FA5,color:#042C53
    style T3 fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    style T4 fill:#FAEEDA,stroke:#854F0B,color:#412402
    style T5 fill:#FAECE7,stroke:#993C1D,color:#4A1B0C
```

| Module | Area | Highlights |
|---|---|---|
| **Hestia** | Core | NLU, conversation context, attention engine (what to say and when), inbox, undo, plans waiting for a yes, autonomy and trust, your "when X, do Y" rules |
| **Hecate** | Routing | Intent registry and renames, routing rules, clarification, multi-step plans with preview, pause and undo |
| **Mnemosyne** | Memory | Facts and preferences, notes, people you mention, a lifelog of what you did, where each fact came from, contradictions kept for you to settle, memory web, quizzes |
| **Athena** | Documents | Hybrid search over PDFs, Word, slides and ebooks; citations; reading progress; where documents disagree; paper discovery; laptop-wide index |
| **Iris** | Vision | Captions, OCR, places, similar photos, face grouping, part identification and measurement; typed detections (receipts, food, parts) for the module that owns them |
| **Hermes** | Email + calendar | Gmail and Google Calendar (the gateway for both, and for Todoist), digests, inbox triage, a send guard, follow-ups that report when nobody replied |
| **Chronos** | Time | Reminders (recurring, location, holiday-aware), time blocks, backward planning from deadlines, check-ins when a block ends, snoozing until you're free, timers, time zones, sky and air quality |
| **Hephaestus** | Engineering + tools | Mechanical calculations, materials, CAD with design versions, meshing, FEM, CFD, manufacturing and 3D-printing estimates, browser automation |
| **Pluto** | Finance | Spending, budgets, savings targets, subscriptions, autopilot proposals (never acts alone), portfolio, risk, backtests, Indian tax rules |
| **Apollo** | Health | Sleep, meals, hydration, workouts, pain, health targets, what's normal for you, a regimen you keep |
| **Artemis** | Habits + goals | Streaks, goals and milestones, drift (deadline, pace, stalled), next steps, focus sessions |
| **Dionysus** | Leisure | Watchlists, reading, music, outings that fit your free time, budget and energy |
| **Ares** | Strategy | Decision journal (money decisions too), outcomes and calibration, red team, playbooks, decision matrices |
| **Metis** | Writing | Proofreading, translation, email wording in your voice, writing projects with targets, citations from your library |
| **Orpheus** | Creative | Drafts and versions, story bibles and continuity checks, word sprints |
| **Oracle** | Foresight | Habit-mood links, burnout risk, collisions, pace forecasts, weekly foresight, its own calibration (read-only across modules) |

### Storage

```mermaid
flowchart LR
    Q([Query]) --> HESTIA[Hestia] --> HECATE[Hecate]
    HECATE --> MOD[Modules]
    MOD --> SQLITE[(SQLite\nfacts, logs, records)]
    MOD --> CHROMA[(ChromaDB\nembeddings)]
    MOD --> FILES[(Files\ndocuments, photos)]

    style SQLITE fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    style CHROMA fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
    style FILES  fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
```

> All runtime data lives under `data/`. Encryption at rest is available (`encrypt_at_rest` in the config).

---

## Example queries

### Time
- "What time is it in Tokyo?", "What's 3 pm IST in London?", "Best time for a call with London and New York?"
- "Count down to my thesis defence on 20 January", then "how many days until my thesis defence?"
- "Working days until month end", "what day is 15 August 2027"
- "Set a timer for 10 minutes for the pasta", "add 5 minutes", "start a stopwatch"
- "When am I free tomorrow afternoon?", "How's the air in Pune?", "When is sunset?"

### Writing
- "Check this for units, acronyms and references: ...", then "fix the units"
- "Convert this to British English: ..."
- "Proofread C:/Users/me/Documents/chapter3.docx" (you get an edited copy and a report; your file is untouched)

### Talking
- 🎧 in the web chat: a hands-free voice conversation; she answers when you pause and stops when you talk over her
- On the desktop, after "Hestia, ..." she keeps listening for a follow-up ("and tomorrow?") without the wake word
- Telegram: send a voice note and get one back (`/voice on|off|auto`); ask "what is this?" in a photo caption

### Memory
- "What do you know about me?", "What did I tell you yesterday?"
- "What do you associate with my thesis?", "Show my memory web"
- Ordinary chat uses what Hestia remembers: your name, relevant facts and the last few exchanges
- "Priya is my manager and likes green tea", then "who is Priya?"
- "How do you know my city?", "Does anything contradict what I told you?"
- "What did I do last week?" (habits, workouts, books, writing and focus sessions other modules reported)

### Documents
- "Explain entropy from my notes" (answers cite [n] with page numbers; unsupported claims are marked ⚠)
- "What papers do I have about fuel cells?", "Summarise doc 2"
- "In pemfc_review.pdf, what catalyst loading did they use?"
- "Extract all power density values from my papers" (a table with page references and min/max/median)
- "Remove old_notes.pdf from my library" (asks first; the file stays on disk)
- "Scan my laptop" once, then "search my whole laptop for the gearbox efficiency calc"
- "I'm on page 40 of the PEM review", "What am I reading?"
- "Do my documents disagree about membrane humidification?"

### Photos
- "Find photos where someone is reading", "Describe the latest image"
- "Read the text in my latest screenshot", "Find the screenshot that says invoice"
- "Name the places in my photos", then "Photos from Goa"
- 📎 a photo of a part beside a credit card or coin: Iris identifies and measures it, and Hephaestus works out
  strength, mass, print and machining cost and a CAD model; then "it's 6 mm thick, 7075" to refine

### Engineering
- "Shaft diameter for 5 kW at 1440 rpm, factor of safety 2"
- "Compare 6061 and 7075 for a bracket", "cost to 3D print this part in PETG"
- "Make a flange OD 120, PCD 90 for the pump mount", then "compare v1 and v2 of the pump mount" or "go back to v1"

### Money, health and habits
- "How risky is my portfolio?", "Forecast my spending next month"
- "How did I sleep this week?", "Log 2 litres of water"
- "Pause running for a week", "How consistent have I been with reading?"
- "What's normal for me?", "Add knee stretches to my regimen every morning"
- "Which of my goals are off track?", "What are the next steps on my goals?"
- "What would autopilot do?", "What subscriptions am I paying for?"

### Time and writing
- "Block 2 to 4 tomorrow for thesis writing", "I need 6 hours for the report before Friday"
- "Snooze that until I'm free", "Give me 30 more minutes" (when a block ends)
- "Start a writing project: thesis report, 15000 words by 1 March", "Wrote 800 words on the thesis report"
- "Add to the bible for Ash Kingdom: Mira is the captain", "Check my draft for continuity"

### Across modules
- "Compare what I've studied with my goals"
- "Summarise my recent work and highlight gaps"
- "What can I do tonight that fits my day?" (free time from Chronos, budget from Pluto, sleep from Apollo)
- "Is my habit linked to my mood?", "Am I at risk of burning out?", "Weekly foresight" (the Oracle)
- "When I finish a focus session, log a glass of water", "List my rules"
- "What plans are waiting for me?", "Approve plan 3f2a", "What can you do without asking me?"
- "What needs my attention most?", "Stop reading out price alerts"

---

## Installation

### Prerequisites

- Python 3.10+ (developed on 3.12)
- [Ollama](https://ollama.com)
- Optional: Tesseract OCR, ffmpeg (voice notes) and Playwright's Chromium (browser automation)

### Setup

```bash
git clone https://github.com/Akhil-025/hestia.git
cd hestia

python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

# Install the PyTorch build for your machine first (see the end of requirements.txt), then:
pip install -r requirements.txt
playwright install chromium      # optional: browser automation

# Models
ollama pull mistral
ollama pull llava:7b

# Configuration
cp config/laptop_config.example.yaml config/laptop_config.yaml
cp .env.example .env              # add your keys here; never commit this file
python main.py --check-config     # checks the config and exits
```

For Gmail and Calendar, put your Google OAuth client file at `config/google_credentials.json`
(see `config/google_credentials.example.json`).

---

## Running Hestia

**CLI**
```bash
python main.py
```

| Flag | What it does |
|---|---|
| `--config PATH` | Use another config file |
| `--voice` | Start in voice mode |
| `--calibrate-mic` | Tune barge-in, voice detection and the wake word for your microphone |
| `--enroll-voice` / `--forget-voice` | Teach Hestia your voice, or remove it |
| `--headed` | Show the browser window for this run |
| `--dry-run` | Route and plan without carrying out actions |
| `--check-config` | Validate the config and exit |
| `--train-classifier`, `--label QUERY INTENT` | Train the intent classifier, or add a labelled example |
| `--shadow-report` | Compare the router with the classifier on logged queries |
| `--verbose` / `--quiet` | More or less logging |

**Web UI**
```bash
python web_ui.py
# http://localhost:5000
```

It opens on a **Today** page (top priority, agenda, deadlines, habits, health, spending). It also has a live
**Activity** feed, search across memory, documents and photos (press `/`), a "Why this answer?" panel on replies,
live voice chat, photo questions by paste or drag, CSV/JSON export per module and a **Settings** page.

To reach it from a phone or another machine, bind to a LAN address *and* set a password (Hestia refuses to start
otherwise):
```bash
python scripts/hash_web_password.py     # prints a webui.password_hash line for the config
# laptop_config.yaml:  webui: { host: "0.0.0.0", port: 5000, password_hash: '...' }
```
It serves plain HTTP; put it behind HTTPS (and set `cookie_secure: true`) before exposing it beyond your network.

**Voice**
```bash
python main.py --voice
```
Commands handled before NLU: "repeat that", "do not disturb [for 30 minutes]", "resume notifications",
"I'm in a noisy room", "quiet room". If the microphone or speech model can't load, Hestia falls back to typed input.

**Telegram (optional)**
```bash
python -m core.telegram_bot
```
Buttons, file uploads, roles, voice notes in both directions and photo questions.

**API**
```bash
uvicorn api:app --port 8000      # includes /health
```

---

## Configuration

Settings live in `config/laptop_config.yaml` (start from `laptop_config.example.yaml`):

- Language model (`ollama`), speech-to-text, text-to-speech and wake word
- Module switches and data paths
- Web UI host, port and password
- Google, Telegram and Todoist integrations
- Chronos time zone, reminder scheduler and holidays
- Hephaestus browser and engineering defaults
- Iris faces and camera (both off by default)
- `attention` (how many alerts are spoken an hour, muted kinds), `rules`, `plans` (where plans and the autonomy
  policy are kept) and `focus.hold_notifications`
- `oracle` (which signals it may combine; spending is off by default) and `athena.papers` (paper discovery)
- Encryption at rest

Other files in `config/`: intent aliases and renames (`intent_renames.yaml`), NLU examples and prompt, the
ownership map (`ownership.yaml`, generated) and boundary baseline, Indian tax rules (`india_rules.yaml`) and
Pluto's risk assumptions (`pluto_risk.yaml`). Event contracts live in `contracts/events/`.

---

## Workflows

### Documents (Athena)
1. Add files to `data/athena/documents/`, or say "scan my laptop" to index every drive.
2. Ask questions; answers come with page-cited sources.

### Memory (Mnemosyne)
- Facts and preferences are stored as you talk and recalled when they matter.
- Old, unimportant memories fade; contradictions are flagged.

### Photos (Iris)
1. Point Iris at your photo folders in the config.
2. Run captioning and indexing (videos are sampled into a few frames).

Optional extras switch themselves off when their libraries or models are missing:
- Semantic search, find similar, re-index (CLIP + Chroma)
- Face grouping (`iris.faces`, local only, off by default; needs OpenCV 4.5.4+ and two ONNX models)
- Camera object detection (`iris.camera`, off by default; needs `ultralytics`)

---

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q        # about 7,800 tests, no network needed
python scripts/smoke_test.py      # end-to-end check (needs Ollama running)
```

- Every function has a Google-style docstring.
- New intents go through `scripts/new_intent.py`; `modules/hecate/intent_registry.py` is the source of truth.
- Read **CONTRIBUTING.md** before changing routing, and **docs/OPERATIONS.md** for backups, logs, export,
  health checks and data imports.
- `audit_secrets.py` (also a pre-commit hook) stops keys from being committed.
- Each module declares what it owns in a `manifest.yaml`; `tests/test_boundaries.py` fails if modules start to
  overlap. Modules cooperate only through events, the read-only Query Port and plans (see CONTRIBUTING.md).

---

## Limitations

- Needs local models; a GPU helps, and low-RAM machines run with smaller models.
- Routing is rule-based; unusual phrasing may need a clarifying question.
- Gmail, Calendar, Telegram and web search need their own accounts and keys.
- No sync between devices; the web UI and Telegram are the way in from elsewhere.

---

## Philosophy

- Local-first over cloud-dependent
- Modular over monolithic
- Deterministic, rule-based routing over opaque model-driven behaviour
- Your data belongs to you

---

## Maintainer

**Akhil Pillai**
Mechanical Engineering, SPCE Mumbai
Focus: AI systems, simulation and applied intelligence

GitHub: [https://github.com/Akhil-025](https://github.com/Akhil-025)

---

> Hestia is not just an assistant.
>
> It's a personal intelligence layer that understands your data, grows with you and stays entirely under your
> control.
