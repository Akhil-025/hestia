# Hestia
 
[Olympus edition — navigation and setup](OLYMPUS.md)
 
[What is new: the PV project, study, trips, meals, TV and checked Windows changes](WHATS-NEW.md)

See [INTEGRATED-BUILD.md](INTEGRATED-BUILD.md) for the new team, LibreOffice and engineering commands.

**Hestia** is a local-first, modular personal AI assistant. It brings your documents, memory, photos, email, calendar,
money, health, habits, writing and engineering work together in one assistant that runs on your own machine.

Think of it as a **private, extensible operating system for your life**.

**Documentation:** [overview of all documents](docs/README.md) · [connect your devices](docs/DEVICES.md) · [free API keys](docs/API_KEYS.md) · [everything you can say](god_function.md) · [understand the code](docs/START_HERE.md) · [the modules](docs/MODULES.md) · [code reference](docs/reference/README.md)

---

## Overview

Most AI tools are fragmented: one for notes, one for documents, one for photos, one for money.

Hestia is a **synthesis system**. Twenty-one modules, each named after a Greek god, share one router (Hecate), one memory
and one event bus, so a single question can draw on several of them at once. Everything is stored locally, and nothing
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
- Look after your Windows laptop: settings, services, disks, drivers, programs, security, network, power and recovery, always asking first
- Work on your screen: "open calculator and add 12 and 30", "put my agenda for tomorrow in Word". She gets what she needs from her other modules, uses the mouse and keyboard in any program, asks before it sends, buys or deletes, and stops when you press Esc twice or move the mouse
- Protect your devices, your home Wi-Fi and your privacy: checks and undoable fixes, a filter for ads, telemetry and malware sites, your own VPN
- Talk with you in real time by voice, in the web UI, on the desktop or over Telegram
- Follow you across devices: one hub that your phone, iPad, TV, laptops and desktops connect to, each with its own key
- Answer through an Amazon Echo ("Alexa, ask my hestia what is on today"), without giving away anything private

---

## Why Hestia

- **Local-first**: your data stays on your machine
- **Unified**: memory, documents, media and personal data in one system
- **One team**: Hecate understands what a goal needs, lets several modules work side by side, hands their findings on, checks them, finds a stand-in when one fails, and gives one answer ("help me decide whether to buy a car", "research fuel cells and make a presentation about it")
- **Lessons**: "teach me thermodynamics" brings together your notes and documents, the facts, a drawing, a narration and questions, and adapts to your answers
- **An agent**: give it a goal ("figure out whether I can afford ...") and it works through every module step by step, then offers changes as a plan you approve
- **Cross-module reasoning**: one answer can combine several modules
- **Modular**: each module is self-contained and can be switched off
- **Deterministic routing**: a local model works out what you mean; Hecate then picks the module by registry lookup
  and ordered rules, not by another model call, so every decision can be traced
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
another. They cooperate in four ways, all through Hestia's platform layer:

| Channel | Use | Example |
|---|---|---|
| **Events** (`contracts/events/`) | "This happened"; any module may react | Iris publishes `receipt.detected`; Pluto offers to log it |
| **Queries** (`QUERIES`, read-only) | "What do you know about X?" | Dionysus asks Chronos for free time and Pluto for budget left |
| **The team** (Hecate) | "Who has what I lack?" (`self.team.ask("overview", "entropy")`); she knows who, and asks the next when the first has nothing | Mnemosyne makes exam questions on a subject you have no notes about |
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
        PROM[Prometheus\nthe web]
        HEPH[Hephaestus\nengineering + technology]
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

    subgraph T6["Laptop, house, travel, kitchen"]
        TETHYS[Tethys\nWindows administration]
        AEOLUS[Aeolus\nsmart home]
        SOTERIA[Soteria\nsafety]
        CHARON[Charon\ntravel]
        DEMETER[Demeter\nkitchen]
    end

    HESTIA --> HECATE
    HECATE --> MNEM & ATHENA & IRIS
    HECATE --> HERMES & CHRONOS & PROM & HEPH
    HECATE --> PLUTO & APOLLO & ARTEMIS & DIONYSUS
    HECATE --> ARES & METIS & ORPHEUS & ORACLE
    HECATE --> TETHYS & AEOLUS & CHARON & SOTERIA & DEMETER
    DEMETER -. asks about your health .-> APOLLO

    style T1 fill:#EEEDFE,stroke:#534AB7,color:#26215C
    style T2 fill:#E6F1FB,stroke:#185FA5,color:#042C53
    style T3 fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    style T4 fill:#FAEEDA,stroke:#854F0B,color:#412402
    style T5 fill:#FAECE7,stroke:#993C1D,color:#4A1B0C
    style T6 fill:#E6F1FB,stroke:#185FA5,color:#042C53
```

| Module | Area | Highlights |
|---|---|---|
| **Hestia** | Core | NLU, conversation context, attention engine (what to say and when), inbox, undo, plans waiting for a yes, autonomy and trust, your "when X, do Y" rules |
| **Hecate** | Routing and leading the team | Understands goals that need several modules, plans, runs tasks side by side, passes findings on, judges and repairs results, writes one answer and learns who delivers; lessons; the `/team` page. Also: Intent registry and renames, routing rules, clarification, multi-step plans with preview, pause and undo, the toolbox that finds abilities for a goal |
| **Mnemosyne** | Memory | Facts and preferences, notes, people you mention, a lifelog of what you did, where each fact came from, contradictions kept for you to settle, memory web, quizzes, exam plans, a map of your knowledge |
| **Athena** | Documents | Hybrid search over PDFs, Word, slides and ebooks; citations; reading progress; where documents disagree; paper discovery; laptop-wide index; checks claims against your sources, maps topics |
| **Iris** | Vision | Captions, OCR, places, similar photos, face grouping, part identification and measurement; typed detections (receipts, food, parts) for the module that owns them; events and best shots |
| **Hermes** | Email + calendar | Gmail and Google Calendar (the gateway for both, and for Todoist), digests, inbox triage, a send guard, follow-ups that report when nobody replied, meeting briefs, promises in your mail |
| **Chronos** | Time | Reminders (recurring, location, holiday-aware), time blocks, backward planning from deadlines, check-ins when a block ends, snoozing until you're free, timers, time zones, sky and air quality, a planner that fits a whole week |
| **Prometheus** | The web | Answers with sources, deep research, fact checks, your browser's tabs, web tasks, forms, watched pages and prices; feeds of sites, channels and subjects; pages as they were years ago and what changed; sites taken apart (technique, trackers, quality, dead links); the fine print of services; whether a shop is honest; tables, lists and files out of any page; articles to keep and e-books; whole manuals learned and asked offline; what people really think; best prices; little websites from your notes |
| **Hephaestus** | Engineering + technology | Mechanical calculations, materials, CAD with design versions, drawings, meshing, FEM, CFD, manufacturing and 3D printing; lightest design, tolerances, fatigue, topology; control loops and PID tuning, simulation, vibration diagnosis, linkages, robot arms; power and refrigeration cycles, moist air, heat exchangers, battery packs, drones; circuits, gear trains, boards on USB, the printer; experiment plans, Weibull, FMEA; your code and the state of the machine |
| **Pluto** | Finance | Spending, budgets, savings targets, subscriptions, autopilot proposals (never acts alone), portfolio, risk, backtests, Indian tax rules, day-by-day cash flow |
| **Apollo** | Health | First aid that works offline, how urgent symptoms are, vital signs for you and your family, lab reports read from PDF or photo and explained, medicines checked against each other (350 Indian brands), your illnesses and allergies, check-ups and vaccinations, heart, diabetes and kidney risk, early signs of an illness, sleep, caffeine, meals, workouts, strength, running, the best hour outside, breathing, mood and anxiety questionnaires, a doctor's report and an emergency card, the `/apollo` page |
| **Artemis** | Habits + goals | Streaks, goals and milestones, drift (deadline, pace, stalled), next steps, focus sessions, projects with a critical path, habit patterns |
| **Dionysus** | Fun and parties | A party planner (guests, allergies, checklist, quantities, invitation, who owes whom), the party room with 12 games on everybody's phones and the TV (quiz, name that tune, draw and guess, impostor, bluff, mafia, tambola, charades, movie match and more), games against you in the chat, dice, teams and Secret Santa, truth or dare, drinks with a look at your allergies, party playlists, karaoke, presents, themes, date nights, a bucket list; and films, series, books, music, restaurants, events and outings that fit your free time, budget and energy; the `/party` page |
| **Ares** | Strategy | Decision journal (money decisions too), outcomes and calibration, red team, playbooks, decision matrices, value of information, Bayes, game theory |
| **Metis** | Ideas and writing | Ideas by real thinking techniques, concepts, figures, series, screenplays and storyboards that Orpheus can film, slogans and names, pushes out of a block; Proofreading, translation, email wording in your voice, writing projects with targets, citations from your library, whole-document review, draft comparison |
| **Orpheus** | Creation | A studio on `/studio`: songs with a singer (21 kinds of voice, about 50 languages), music videos, short films with voices, music and subtitles, audiobooks, radio plays, podcasts, comics, pictures in 18 looks, 27 speaking characters in 23 languages, rain and other quiet sounds. Any other file too, 38 kinds in some 50 formats: PDF, Word, slides, tables, diagrams, charts, quizzes, flashcards for Anki, puzzles, certificates, cards, flyers, icons, 3D models, DXF, notes as MIDI, small apps and games, code, notebooks, maps, calendar files; and turning one kind of file into another. Free services do the heavy work and a simpler way of its own takes over when they can't. Also: Drafts and versions, story bibles and continuity checks, word sprints, metre, rhymes, story arcs |
| **Oracle** | Foresight | Habit-mood links, burnout risk, collisions, pace forecasts, weekly foresight, its own calibration, what drives your days, self-experiments (read-only across modules) |
| **Tethys** | This laptop | 439 Windows operations from a fixed list, each change shown with its command and run only after your yes; change history, undo, snapshots, reports, diagnosis, disk forecast, your own scripts and routines; Hestia's hands: work in any program with the mouse and keyboard; how long you use each program |
| **Aeolus** | Your house | Lights, climate, covers, locks, appliances and sensors through Home Assistant; automations in plain sentences; energy, water, air, security, presence, habits, a `/home` page, several properties; tries automations on past days, learns how rooms cool |
| **Soteria** | Your safety | Checks 45 points on Windows (fewer on Linux and macOS) and fixes most after a yes, each undoable; the same on other computers through the companion; guides for phone, tablet, TV and router; a firewall bubble with four levels up to a total lockdown; false doors and papers that catch intruders and freeze ransomware; an encrypted safe box with old versions; leak, password and scam checks; virus scans, a safe browser and a sealed room for files; a filter with family rules for the whole home Wi-Fi; who is on the network; your own WireGuard network and a tunnel with a kill switch; suspicious autostarts, files and quarantine; a `/soteria` page |
| **Charon** | Travel | Trips, itineraries, bookings with clash checks, documents and visa rules, trip budgets and shared costs, destination facts, disruptions, loyalty points, travel statistics, best dates, jet lag plans |
| **Demeter** | The kitchen | Pantry with dates, 29 built-in recipes and those of TheMealDB or any page, what you can cook with what you have, hands-free step-by-step cooking with timers (by voice, on `/kitchen` or the TV), meal plans with their shopping list, substitutes, conversions, storage and core temperatures. Apollo checks each dish against your allergies, conditions, medicines and calorie goal first |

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

### How a request is understood

Hestia tries the cheapest certain answer first and asks the language model last:

1. **Fixed commands**: voice controls, the time, shortcuts, engineering sums, browser commands and Windows operations.
2. **Slots and known shapes** (`core/slot_extract.py`, `core/known_routes.py`): "log an expense: ₹500 for groceries",
   "critique this poem: ...". These also pick out the details, exactly as you typed them.
3. **The turn before and your own facts**: "make it sadder" after a poem, "what if it is 60 mm wide" after a calculation,
   "what's my test city" when a fact has that name (`modules/mnemosyne/route.py`).
4. **Known requests** (`core/known_examples.py`): the labelled examples in `config/nlu_examples.yaml`, also with other
   numbers. Then **aliases** (`config/intent_aliases.yaml`) and the trained classifier when it is sure.
5. **The local model**. When the intent is already certain it only reads the values out of the sentence; otherwise it
   chooses among about 70 likely intents (`nlu.candidate_k`).

Misspelt words are repaired for finding out what you mean; what gets saved is what you typed.

If the model doesn't answer in time, Hestia says the request wasn't done instead of guessing at a result.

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
- "Critique this poem: ...", "Continue this story: ...", "Check plagiarism on this paragraph: ..."
- "Proofread C:/Users/me/Documents/chapter3.docx" (you get an edited copy and a report; your file is untouched)

### Talking
- 🎧 in the web chat: a hands-free voice conversation; she answers when you pause and stops when you talk over her
- On the desktop, after "Hestia, ..." she keeps listening for a follow-up ("and tomorrow?") without the wake word
- Telegram: send a voice note and get one back (`/voice on|off|auto`); ask "what is this?" in a photo caption

### On the screen
Say her name or nothing at all; there is no other word to remember.
- "Hestia, open notepad, type hello and press ctrl s": steps you name are done at once, without a language model
- "Put my agenda for tomorrow in Word", "open notepad and type my shopping list": she asks the module that knows, then writes the answer there
- After any answer: "put that in Word"
- "Open Word and write a letter to my professor about the fuel cell results"
- "Open YouTube and play lo-fi music": the model works out the steps from the names of what is in the window
- The same on your other devices: "... on my desktop", "on my phone, open WhatsApp and tap Asha" ([what each needs](docs/DEVICES.md))
- "Remember those steps as morning setup", then just "morning setup"
- "Take over my screen": everything you ask is done there until "hands off" or five quiet minutes
- "Track my app time", then "what apps did I use on my laptop today"
- "What am I holding?": one picture from the webcam, looked at here and deleted

### Memory
- "What do you know about me?", "What did I tell you yesterday?"
- "What do you associate with my thesis?", "Show my memory web"
- Ordinary chat uses what Hestia remembers: your name, relevant facts and the last few exchanges
- "Priya is my manager and likes green tea", then "who is Priya?"
- "What do my notes say about entropy?", "Delete the note about dry cleaning" (only that note, after a yes)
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
- "Log an expense of four hundred fifty rupees on groceries", "Bought 10 TCS at 3800"
- "Log this receipt C:/Users/me/Pictures/bill.jpg" (reads the photo and logs the total)
- "Log a workout: 5k run, 28 minutes" (she asks if you leave out the length)
- "Add goal: launch website, due August 20th", "The Pune decision worked out well"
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

### Your laptop
- "Show my installed programs", "Which devices have problems?", "Why did my laptop crash?"
- "Restart the Print Spooler service", "Enable dark mode and show file extensions"
- "Set the DNS of Wi-Fi to 1.1.1.1, 8.8.8.8", "If drive C has less than 20 GB free, clean temporary files"
- "Take a laptop snapshot", "What changed on my laptop?", "Undo the last laptop change"
- "What can Tethys do?", "What can Tethys do about firewall?"

### Your house (needs Home Assistant)
- "Turn off the bedroom lights", "Set the bedroom AC to 24", "Which lights are on?", "Unlock the front door" (asks first)
- "At sunset turn on the porch light", "When motion is detected in the hall, turn on the hall light for 5 minutes"
- "How much electricity did I use today?", "How is the air quality in the bedroom?", "Is my home secure?", "Who is home?"
- "Suggest home automations", "Which devices are offline?", "Home dashboard"

### Every device at a glance
- The **command centre** (`/command`): every device live, your phone's screen time, steps and sleep, and what needs your attention
- "What is my screen time today?", "How much time did I spend on Instagram this week?", "Show my phone data", "Sync my phone"

### Your safety
- "Check the security of my laptop", "How secure is my phone?", "Am I safe?"
- "Teach me thermodynamics", "help me decide whether to buy a car", "research fuel cells and make a presentation about it", "show how the team worked"
- "Raise the shields", "lockdown", "open the bubble", "who is using my camera", "is this a scam: ...", "set up a safe box", "protect the tablet for my children"
- "Secure my laptop", "Secure my laptop to the maximum except remote desktop", "Undo Soteria's changes"
- "Block ads on my Wi-Fi", "Why is example.com blocked?", "What have you blocked today?", "Pause the ad blocker for 10 minutes"
- "Who is on my Wi-Fi?", "Scan my network", "Watch my network", "Cut off the TV from the internet"
- "Set up my VPN", "Add my phone to the VPN", "Check for malware", "Is setup.exe safe?"

### Travel
- "Plan a trip to Goa from 3 to 8 January", "Make an itinerary for my Goa trip"
- "I booked a flight AI 542 from Chennai to Goa on 3 January", "Find flights from Chennai to Goa on 3 January"
- "Do I need a visa for Thailand?", "My passport expires on 3 March 2031"
- "Set the budget for my Goa trip to 40000", "My flight has been cancelled", "Show my travel statistics"

### The team

`modules/hecate/conductor.py` leads several modules on one goal:

1. **Understand** (`aims.py`): the outcome, the subject, the limits, and what the goal silently needs. A decision needs the risks and your track record even if you mention neither.
2. **Plan** (`strengths.py`): each need becomes a task for the module that is good at it. Known kinds of goal need no language model; for others one makes the plan, which can only name what exists. A plan that worked is used again.
3. **Work**: independent tasks at the same time, the others in order. Findings are handed on: the drawing is made from the lesson plan, the presentation from everything that was found.
4. **Judge** (`judge.py`): empty, failed, off the subject, or contradicting another module. The next module steps in; contradictions are looked up a third time; what stays open is said.
5. **Answer**: one text from all findings. Figures that no finding holds are refused.
6. **Learn** (`experience.py`): who delivers and how fast, your opinion ("that was not helpful") and your wishes ("leave out the news for decisions").

A request that one module can handle alone still goes straight to it. Single lookups profit too: when a source is down, another module that can deliver the same answers.

### The agent
- "Figure out whether I can afford a Goa trip in January and still finish my thesis"
- The **Abilities** page of the web app lists every sentence like these; search it and choose one to put it into Chat
- "Show me how you worked that out", "Which abilities would you use to plan a wedding?"
- "What plans are waiting for me?", "Approve plan 3f2a" (it never changes anything before that)

### Deeper abilities
| Module | Say |
|---|---|
| Mnemosyne | "Prepare me for my thermodynamics exam on 20 January", "Show me a map of what you know about me" |
| Athena | "Check this claim against my papers: higher platinum loading raises power density", "What are my papers mostly about?" |
| Iris | "Find the events in my photos from March", "Pick the best shots from last week" |
| Hermes | "Prepare me for my meeting with Priya", "What did I promise people by email?" |
| Chronos | "Plan my week: thesis 6 hours by Friday, gym 3 times 1 hour, call the bank 20 minutes", "Where did my time go last week?" |
| Hephaestus | "Find the lightest cantilever beam 1.5 m long with 2 kN at the tip, deflection under 5 mm", "Cantilever beam 2 m ± 5 mm long with 5 kN ± 10% at the tip, 50x100 mm steel", "Fatigue life for stress 0, 180, -60, 220, 0 MPa in steel", "Topology optimise a cantilever 120x60x10 mm with 40% material", "Tune a PID for 1/(s^2+3s+2)", "Analyse the vibration in run.csv at 1500 rpm", "Size a drone 5 kg with 4 props 15 inch and a 444 Wh battery" |
| Prometheus | "What did wikipedia.org look like in 2010?", "What's in the terms of Spotify?", "Get the tables from <address>", "Learn the site docs.openfoam.com", "Follow news about solid-state batteries", "What do people think about framework laptops?" |
| Pluto | "Show my cash flow for 60 days", "How should I split 40000 a month between my goals?", "My payday is the 28th" |
| Apollo | "How is my health?", "Read my lab report thyrocare.pdf", "Can I take Combiflam with Ecosprin?", "Someone is choking", "Make a health report for my doctor", "How ready am I today?" |
| Artemis | "Plan project gearbox by 5 February: design 5 days; CAD 3 to 6 days after design; print 2 days after CAD", "Which habits will I miss?" |
| Dionysus | "Open the party room", "Plan a birthday party on 10 January for 20 people with 8000 rupees", "Let's play hangman", "Mocktails with mango", "What on my watchlist would I like most?", "Plan a movie marathon from 6 pm to midnight" |
| Ares | "Value these options: launch now: 60% gain 10 lakh, 40% lose 2 lakh; wait: gain 3 lakh", "Rank my priorities: salary is 3 times as important as location, location is twice as important as title", "Update my belief: I was 1% sure it is cracked; if it is, the test shows it 90% of the time, if not, 9%", "Game theory: I cut, they cut: 2, 2; I cut, they hold: 5, 1; I hold, they cut: 1, 5; I hold, they hold: 4, 4" |
| Metis | "Give me 5 ideas for a tech fest", "Write a screenplay about a clockmaker who sells time", "Do a deep review of thesis.docx", "Compare chapter3_old.docx with chapter3.docx" |
| Orpheus | "Make a sad Hindi lo-fi song about rain for a deep female voice", "Make a music video about a lonely satellite", "Turn my last script into a film", "Say welcome home in a wizard's voice", "Scan the metre of my last poem", "What rhymes with ocean?", "Check the pacing of my last story" |
| Oracle | "What drives my mood?", "What has changed in my life lately?", "Start an experiment: no coffee after 2 pm, measure sleep, for 20 days", "How is my experiment going?" |
| Tethys | "Why is my laptop so slow?", "When will my disk be full?" |
| Charon | "When should I go to Goa for 5 days between January and March?", "Make me a jet lag plan for New York on 3 May" |
| Demeter | "What can I cook for dinner?", "Let's cook dal tadka for 4", "Plan my meals for the week", "Is palak paneer good for me?" |
| Aeolus | "Simulate automation: when motion is detected in the hall, turn on the hall light, only after 7 pm", "How long does the bedroom take to cool to 24?", "Where am I wasting electricity?" |

### Newer abilities
Every one of these is explained in `god_function.md`; settings and what they need are in [docs/OPERATIONS.md](docs/OPERATIONS.md#underneath).

| Area | Say |
|---|---|
| Work in the background | "Research hydrogen storage options in the background", "Watch for internships in fuel cells", "What are you working on in the background", "Emergency stop", "Resume Hestia" |
| Workflows | The Work page (`/work`), "Record a workflow", "Suggest some workflows for me" |
| Mathematics and fluids | "Integrate x^2 from 0 to 3", "Solve y''+4y=0, y(0)=1, y'(0)=0", "Enthalpy of steam at 200 C and 10 bar", "Check the units of F = m*a with F in N, m in kg and a in m/s^2" |
| Design and simulation | "Minimise x^2+y^2 subject to x+y>=1 for x 0 to 5, y 0 to 5", "Mesh convergence: 0.95, 0.971, 0.9765 ratio 2", "Make an OpenFOAM case for a channel 1 m by 50 mm at 2 m/s with water" |
| Data and plots | "Analyse the data in run3.csv", "Fit voltage vs current in run3.csv", "Contour plot of x^2+y^2 for x -1 to 1, y -1 to 1" |
| Code | "Map your code", "Review your code", "Check your dependencies", "Make an SBOM for Hestia", "Run this code in the sandbox: ..." |
| Research | "Find scientific papers on membrane degradation since 2022", "Check the references in thesis.docx", "Make a literature matrix on humidification", "Log experiment: polarization test with temperature=70, data in run3.csv" |
| Office | "Check the spreadsheet budget.xlsx", "Make a spreadsheet with columns part, quantity, price, total = quantity * price", "Make a presentation about gears: ...", "Make an invoice for Asha Engineering: 3 x design review at 2000, GST 18%" |
| Files | "Sort my downloads by type", "Put the files back", "Find duplicate files in my downloads", "Save this workspace as thesis" |
| Media | "Transcribe the meeting monday.mp3", "Summarise demo.mp4", "What is on my screen", "Read the table in scan.png", "Read the drawing shaft.pdf"; captions and the camera on the Live page (`/live`) |
| Money | "Reconcile my expenses with statement.csv", "Review my subscriptions", "Show my money dashboard" |
| Health | "I take metformin 500 mg at 8:00 and 20:00", "Add lab result HbA1c 5.6 % (normal 4 to 5.6)", "Show my medical file", "Prepare me for my doctor appointment", "Give me a 30 minute home workout" |
| House | "How much will my solar panels make tomorrow", "Make a battery plan", "When should I run the washing machine", "Break down my electricity use by appliance", "Should I open the window" |
| Planning and learning | "Objective: finish the thesis by 30 April: chapters written to 6", "Reschedule my missed tasks", "Sort my inbox", "Stay in touch with Priya every 3 weeks", "Syllabus for thermodynamics: first law; second law; entropy", "Give me 5 exam questions on heat transfer" |
| Memory | "What was my address in March 2026", "Mark my address as private", "Search everything you know for the pump" |
| Your computers | "What can my computers do", "Show me my desktop's screen", the Board page (`/board`), a list that also works offline |

### Services on the internet
137 free services, most of them without a key. All of them, with the steps to each key: [docs/API_KEYS.md](docs/API_KEYS.md).
- "Where can I watch Interstellar", "live cricket score", "f1 standings", "when is the next episode of Severance"
- "Top songs of Arijit Singh", "who sings Kesariya", "find some free lofi music"
- "Nav of parag parikh flexi cap", "gold price today", "which branch is SBIN0000300", "inflation in India"
- "Where is flight AI101", "how is the traffic from Pune to Mumbai", "which area is 411058"
- "Properties of the compound methanol", "find a free copy of" a paper, "find datasets about PEM fuel cells", "is python 3.10 still supported"
- "Is this link safe https://...", "what is CVE-2024-3094", "any earthquakes near Delhi", "when is the next rocket launch"
- "Ask the cloud why bearings fail": one question to a large free model; nothing but the question is sent
- "Show my api keys", "how do I get a key for TMDB", "test my api keys"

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
- About 3 GB of free RAM for photo similarity search; it pauses itself when there is less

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

`python scripts/api_keys.py setup` goes through the most useful free keys one by one; [docs/API_KEYS.md](docs/API_KEYS.md) has all of them.

For Gmail and Calendar, put your Google OAuth client file at `config/google_credentials.json`
(see `config/google_credentials.example.json`).

---

## Running Hestia

**Faster on a laptop:** `python scripts/fast_mode.py` measures, `--apply` changes what helps, `--undo` puts it back. **Big screen:** open `/screen` on the web page.
More in [docs/OPERATIONS.md](docs/OPERATIONS.md#speed-and-voice).

**CLI**
```bash
python main.py
```

| Flag | What it does |
|---|---|
| `--config CONFIG` | Use another config file |
| `--voice` | Start in voice mode |
| `--calibrate-mic` | Tune barge-in, voice detection and the wake word for your microphone |
| `--enroll-voice NAME` / `--forget-voice NAME` | Teach Hestia a voice, or remove it |
| `--headed` | Show the browser window for this run |
| `--dry-run QUERY` | Show how a request would be routed, then exit without doing it |
| `--check-config` | Validate the config and exit |
| `--train-classifier`, `--label QUERY INTENT` | Train the intent classifier, or add a labelled example |
| `--try FILE` | Ask every request in a file and write the answers to `hestia_answers.txt`; a stopped run goes on where it was, `--again` starts afresh |
| `--shadow-report` | Compare each handler under trial with the current one, then exit |
| `--role ROLE` | Run one part on its own (`core`, `voice`, `jobs`) or all three supervised (`supervisor`); the default is one process |
| `--headless` | Everything except the terminal and the wake word, for a computer that serves your other devices |
| `--verbose` / `--quiet` | More or less logging |

**Web UI**

It starts with `python main.py` when `webui.enabled` is true, at http://localhost:5000.

It opens on a **Today** page (top priority, agenda, deadlines, habits, health, spending). It also has a live
**Activity** feed, search across memory, documents and photos (press `/`), a "Why this answer?" panel on replies,
live voice chat, photo questions by paste or drag, CSV/JSON export per module and a **Settings** page.

**Every device** (step by step: [docs/DEVICES.md](docs/DEVICES.md))

Hestia runs in one place, the hub, and your other devices connect to it. Open **Devices** in the web UI and choose *Add a device*:

| Device | What it gets | How |
|---|---|---|
| Phone, iPad, other computer | All of Hestia, as an app on the Home Screen; the same conversation everywhere; notifications | Scan the QR code or type the code at `/join` |
| TV | A page with the clock, weather, today's plan and whatever you send to it | Open `/tv` in its browser and approve the code it shows |
| Other computers, Android with Termux | You can search and fetch its files, open links, share the clipboard, control sound, lock or wake it | One file, `companion/hestia_companion.py`; Python is all it needs |
| iPhone and Android automations | Hand in location, battery, steps, sleep, weight and workouts; "Hey Siri, ask Hestia" | Shortcuts, Tasker or MacroDroid with a key of their own |

**"Hey Hestia" on a phone.** Under *Add a device* choose *"Hey Hestia" on a phone*:

- **Android**: a small app (`companion/android/hestia.apk`) listens in the background, also with the screen off. It makes calls, sends texts (after a yes), opens apps,
  sets alarms and timers, navigates, plays music, and reads reminders aloud.
- **iPhone, iPad** (iOS 18 or newer): the phone's own Vocal Shortcuts waits for "Hey Hestia" and starts a shortcut that talks to Hestia; the page lists the steps.
- **Any phone**: the headphones button in Chat, then *Hey Hestia*, works hands-free while the page is open.

Hestia's computer needs speech recognition (`faster-whisper` in requirements.txt).

Then say "send that to my phone", "where is my phone", "find the thesis pdf on any of my computers", "get report.docx from my desktop",
"show my agenda on the TV", "lock my desktop", "list my devices".

The other devices have to reach the hub. For home Wi-Fi set `webui.host: "0.0.0.0"`. For everywhere, and for notifications and the
microphone, which browsers only allow over https, use [Tailscale](https://tailscale.com): install it on the hub and your devices, run
`tailscale serve --bg 5000` and put the address it prints under `devices.address`. Don't open a port on your router.

Every device has its own key, made with a code that works once within ten minutes; *Remove* ends its access at once. A password
(`python scripts/hash_web_password.py`) is optional and lets a browser in without a code.

**Around the clock**

```bash
python scripts/always_on.py install     # starts with the computer and after a crash (Windows, macOS, Linux, Raspberry Pi)
docker compose up -d                    # or in Docker; see docker-compose.yml
```
Details, and what each system allows, are in [docs/OPERATIONS.md](docs/OPERATIONS.md#every-device).

**Voice**
```bash
python main.py --voice
```
Commands handled before NLU: "repeat that", "do not disturb [for 30 minutes]", "resume notifications",
"I'm in a noisy room", "quiet room". If the microphone or speech model can't load, Hestia falls back to typed input.

**Telegram (optional)**

It starts with `python main.py` when `telegram.enabled` is true and `TELEGRAM_BOT_TOKEN` is set in `.env`. List who may
use it in `telegram.allowed_chat_ids`. Buttons, file uploads, roles, voice notes in both directions and photo questions.

**API**
```bash
uvicorn api:app --port 8000      # /health, /health/modules, /health/status
```
With `sync.enabled: true`, `python main.py` also serves `/sync/pull` and `/sync/push` on port 5001. Set
`HESTIA_SYNC_API_KEY` first if it should be reachable from another machine.

---

## Configuration

Settings live in `config/laptop_config.yaml` (start from `laptop_config.example.yaml`):

- Language model (`ollama`), speech-to-text, text-to-speech and wake word
- Module switches and data paths
- Web UI host, port and password
- Google, Telegram and Todoist integrations
- Chronos time zone, reminder scheduler and holidays
- `prometheus` (watched pages, forms, your browser, search; older files may still have these under `hephaestus`)
- `hephaestus` (folders, tools, costs, the address of your 3D printer)
- Iris faces and camera (both off by default)
- `attention` (how many alerts are spoken an hour, muted kinds), `rules`, `plans` (where plans and the autonomy
  policy are kept) and `focus.hold_notifications`
- `tethys` (on by default; `allow_remote_changes` is off, so Telegram and other devices can look but not change)
- `team` (whether subjects may be looked up on the internet, how many modules work at once, time limits)
- `agent` (its model, most steps and time for one goal, and whether it may search the web by itself; off by default)
- `soteria` (the filter's lists and servers, the private network's port and address, how often the network is looked at)
- `aeolus` (the address of Home Assistant for each house, its fallback address, electricity price, alerts)
- `charon` (home city, passport country, currency, flight watching)
- `demeter` (for how many she cooks, diets, dislikes, when she says what should be eaten soon)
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
- Facts you haven't used for months are marked as possibly out of date, never deleted; contradictions are flagged.

### Photos (Iris)
1. Point Iris at your photo folders in the config.
2. Run captioning and indexing (videos are sampled into a few frames).

iPhone HEIC photos need `pillow-heif` (in `requirements.txt`). Photos that were skipped before it was installed
stay marked as done.

Optional extras switch themselves off when their libraries or models are missing:
- Semantic search, find similar, re-index (CLIP + Chroma)
- Face grouping (`iris.faces`, local only, off by default; needs OpenCV 4.5.4+ and two ONNX models)
- Camera object detection (`iris.camera`, off by default; needs `ultralytics`)

---

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q        # about 10,000 tests, no network needed
python scripts/smoke_test.py      # end-to-end check (needs Ollama running)
python scripts/check_saved_data.py   # find entries older versions saved wrongly (--apply repairs them)
```

- New to the code? [docs/START_HERE.md](docs/START_HERE.md) follows one request through it, [docs/MODULES.md](docs/MODULES.md) introduces each module, and the
  [code reference](docs/reference/README.md) has a page for every file (`docs/reference/search.html` finds any function).
- Every function has a Google-style docstring that says what it does, what goes in and what comes out; `tests/test_docstrings.py` refuses empty ones.
- `docs/reference/` and `docs/MODULES.md` are generated: run `python scripts/build_reference.py` after changing a docstring.
- `god_function.md` lists every intent with an example. It is generated: run `python scripts/build_module_guide.py`.
- `tests/test_docs.py` fails when these documents name a file, command or flag that doesn't exist.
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
- Your devices need the hub: when that computer sleeps or is off, they only show what they kept (today's page, history, notes) and hold your messages.
- iPhones and iPads don't let a web app work in the background. Notifications arrive, but location, steps and battery come only through Shortcuts automations.
  No phone lets Hestia read other apps' messages, or lock and control it from afar.
- An Echo only wakes for "Alexa", sends your words to Amazon, needs a tunnel that you keep open, and can't be spoken to by Hestia first. Requests must begin with a usual word (what, add, remind me ...).
- "Hey Hestia" wakes for anybody's voice, and speech recognition can mishear. Texts and changes to your computer therefore wait for a yes; calls start at once.
- Tethys works on Windows 10 and 11 only. Some operations need Windows Pro (Hyper-V, BitLocker, Sandbox) or hardware that supports them, Windows lets only you
  choose default programs, and it understands its own phrases, not any wording.
- Soteria makes attacks much harder; nothing makes a device unhackable. No program may change the security settings of a phone,
  tablet or TV, so there it measures what it can, guides you and lets you tick points off. The filter can't remove ads that an app
  shows from its own servers (YouTube, Instagram), and while the computer Hestia runs on is off, devices that depend on it have no internet.
- Aeolus needs [Home Assistant](https://www.home-assistant.io), which does the talking to Matter, Zigbee, Z-Wave, Thread, Wi-Fi,
  Bluetooth and MQTT devices. Its automations run only while Hestia runs.
- Charon never books, pays or cancels: it gives you links and keeps what you booked. It has no live prices or train status, its flight watch is a
  web search, and its visa answers are for tourists and need checking with the embassy.
- Apollo orders, compares and warns; he doesn't diagnose or prescribe. His medicine check knows the common dangerous mixtures, not all of them, so silence never means "safe". His limits are
  those of adults. In an emergency call 112; don't wait for a computer.
- Demeter goes by the ingredients a recipe names and the figures of a table of about 145 foods; brands differ, and "may contain traces" stands only on the packet.
  With a severe allergy, read every label. Apollo's cautions cover common conditions and medicines, not all, and don't replace your doctor or pharmacist.
- The party room is as reachable as Hestia is: guests must be in your Wi-Fi. The built-in quiz has 63 questions; Open Trivia adds more, mostly in English and about the West. "Name that tune"
  and the playlists know what Deezer knows, and a playlist is ordered by how well known the songs are, not by their speed.
- "Make me any file" covers what [OPERATIONS.md](docs/OPERATIONS.md) lists. What a language model writes is checked for form, not for truth, and code is never run. No finished .exe or phone apps, fonts, PSD or DWG.
- The studio lives on free services. Hugging Face gives five minutes of computing a day, which is a few songs or two or three moving shots; the rest of a film is a slow camera over still pictures.
  Without its token nobody sings: the words are spoken over Orpheus's own band. Free pictures without a key come one in 45 seconds, 768 pixels wide, with a small mark of Pollinations.
- The team's summary, and its plan for unusual goals, are as good as the language model that writes them. Without a model you get the findings one by one. Its judgement checks for empty, failed, off-topic and contradicting results; it can't tell a wrong fact that nobody contradicts.
- The agent is as good as the local model that plans for it. A larger model under `agent.model` plans better. Its figures are checked against
  what the modules said, its reasoning is not.
- Forecasts, readiness, habits and patterns need weeks of your own entries, and say so when there are too few. Engineering results are first
  estimates by textbook formulas, not a substitute for a proper check.
- Simulations need their programs: OpenFOAM and CalculiX aren't part of Hestia. Drawings, handwriting, videos and the camera need the vision model.
- Running code shut away needs Docker on Windows. Without it Hestia refuses, unless you allow the weak way.
- Hestia keeps and orders what you enter about your health. It doesn't diagnose, check doses or say whether medicines go together.
- Which machine used the electricity, who spoke in a meeting and which mail is fraud are estimates.
- It doesn't train language models. `scripts/export_training.py` only prepares the examples.
- The local model can still misread unusual requests. Say "that was wrong, I meant ..." to correct it.

---

## Philosophy

- Local-first over cloud-dependent
- Modular over monolithic
- Deterministic, traceable routing over opaque model-driven behaviour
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
