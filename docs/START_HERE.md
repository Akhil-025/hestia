# Start here: how Hestia works

For anyone who opens this code for the first time. You need some Python; you don't need to know anything about AI. Reading this takes about
fifteen minutes. At the end you know where things are, how a request travels, and how to add an ability of your own.

- [The idea in one minute](#the-idea-in-one-minute)
- [Follow one request through the code](#follow-one-request-through-the-code)
- [What is in which folder](#what-is-in-which-folder)
- [How the modules work together](#how-the-modules-work-together)
- [What happens without being asked](#what-happens-without-being-asked)
- [Where your data is](#where-your-data-is)
- [Your first ability](#your-first-ability)
- [How to read a docstring](#how-to-read-a-docstring)
- [Words used here](#words-used-here)
- [Questions newcomers ask](#questions-newcomers-ask)

---

## The idea in one minute

Hestia is one Python program on your own computer. You type or say something; she works out **what you mean**, asks the **part that knows about
it**, and answers.

- The parts are called **modules** and are named after Greek gods. Pluto looks after money, Apollo after health, Chronos after time, and so on.
  [MODULES.md](MODULES.md) introduces all of them.
- Everything you can ask for has a name, its **intent**. "remind me to call mum at 6" is `set_reminder`.
- **Hecate** decides which module answers. She uses a list and fixed rules, so the same request always goes the same way and you can ask why.
- A **language model** on your computer (through Ollama) helps to understand unusual wording and to write texts. It never decides alone
  what is changed, sent or deleted.

```mermaid
flowchart LR
    You([You]) --> In[Chat, voice, phone,<br>Telegram, Echo]
    In --> U[Understand:<br>which intent?]
    U --> R[Route:<br>which module?]
    R --> M[Module does it]
    M --> A[Answer]
    A --> You
```

---

## Follow one request through the code

Take "remind me to call mum at 6". Open the files beside this text.

| Step | What happens | Where |
|---|---|---|
| 1 | The words arrive. The web page, voice, Telegram, the phone and an Echo all end in the same function | `Hestia.process_text` in `main.py` |
| 2 | Shortcuts and controls such as "repeat that" are answered at once | `_try_local_command` in `main.py` |
| 3 | The words become an intent and its details: `{"intent": "set_reminder", "entities": {...}}`. Fixed phrases come first, the language model last | `HestiaNLU.understand` in `core/nlu.py` |
| 4 | The orchestrator takes over: it knows every module and guards every call | `HestiaOrchestrator.dispatch` in `modules/hestia/orchestrator.py` |
| 5 | Hecate names the module, here Chronos, and whether others should help | `HecateEngine.decide` in `modules/hecate/engine.py` |
| 6 | The safety rules are asked: may this person, from this device, do this? | `_act` in `modules/hestia/orchestrator.py`, `core/policy.py` |
| 7 | Chronos reads the time, saves the reminder and writes the answer | `ChronosEngine.handle` in `modules/chronos/engine.py` |
| 8 | The answer goes back the same way, and Mnemosyne remembers the exchange | `process_text` again |

Every module answers in the same form:

```python
{"response": "I'll remind you at 6 PM.", "data": {"id": 12}, "confidence": 0.95}
```

`response` is what you read or hear, `data` is for the web page, and `confidence` says how sure the module is, from 0 to 1.

**See it yourself.** Ask Hestia something, then say "why did you route that to chronos" or open the details under the answer in the web app. In the code, set a
breakpoint in `process_text` and step through.

**When something needs your yes**, the module answers with `needs_confirmation` and what to do after it. The orchestrator keeps that, and only
your next "yes" carries it out. Look for `core.skills.confirm`.

---

## What is in which folder

| Place | What is there | Begin with |
|---|---|---|
| `main.py` | Starts everything and connects the parts. No decisions are made here | `class Hestia`, `process_text` |
| `modules/` | One folder for each god. A module never imports another one | `modules/chronos/engine.py`, a typical one |
| `core/` | What several modules need: understanding, speech, dates, units, devices, safety | `core/nlu.py`, `core/skills.py` |
| `web_ui.py`, `templates/`, `static/` | The web app: addresses, pages, and the scripts and styles of the pages | `_register_chat_routes` in `web_ui.py` |
| `config/` | Settings and lists: the example sentences, tax rules, who owns what | `config/laptop_config.example.yaml` explains every setting |
| `contracts/events/` | The form of every message that modules send each other | any file, they are short |
| `companion/` | The small program for other computers, and the Android app | `companion/hestia_companion.py` |
| `scripts/` | Tools you run yourself: checks, exports, generators. Each explains itself with `--help` | `scripts/new_intent.py` |
| `tests/` | About 10,000 tests; none needs the internet or a language model | `tests/test_skills.py` |
| `docs/` | This documentation | [README.md](README.md) |
| `data/`, `logs/` | Your own data. Never commit or share them | |

**Inside a module** you mostly find the same files:

| File | What it holds |
|---|---|
| `engine.py` | The module's class. `handle(intent, entities, context)` is the only door |
| `skills.py`, `*_skills.py` | Abilities of one function each, with the phrase that calls them |
| `db.py` or `store.py` | The only code that touches the module's tables |
| `route.py` | Fixed phrases, for modules that must not guess (Tethys, Charon, Aeolus) |
| `manifest.yaml` | What the module owns, what others may ask it, and which messages it sends |

---

## How the modules work together

Modules don't know each other. That keeps each one small, and one that breaks doesn't take the others with it. There are four ways across:

1. **Events.** A module says what happened, whoever cares listens. Apollo publishes `workout.logged`; Artemis ticks off the habit.
2. **Questions.** `self.query` asks for facts, read-only. Dionysus asks Chronos when you are free.
3. **The team.** For a goal that needs several, Hecate splits it, lets modules work side by side, checks the results and writes one answer
   (`modules/hecate/conductor.py`).
4. **Plans.** To have another module *do* something, a module proposes a plan. It runs as far as your rules allow and otherwise waits for a yes.

`tests/test_boundaries.py` fails when somebody takes a short cut.

---

## What happens without being asked

- **Chronos** has a clock of his own for reminders (`modules/chronos/reminders.py`).
- **The heartbeat** (`core/heartbeat.py`) looks after everything regular: copies of the databases, watched pages, bills, summaries, self-checks.
- **Jobs** (`core/jobs.py`) are long work that survives a restart, such as making a film.
- **The attention engine** (`core/attention.py`) decides whether something is worth telling you now, or can wait in your inbox.

---

## Where your data is

Everything is in `data/`, a folder for each module. Most of it is in SQLite databases, which any SQLite viewer opens. Texts for the search by meaning are in
ChromaDB. Newer abilities keep small records in `data/<module>/book.db` through `core/book.py`, so they need no table of their own.

- "what data do you store about me" lists it.
- `python -m core.data_export` makes one file of everything ([OPERATIONS](OPERATIONS.md#export-everything-checkpoints-and-restore-coredata_exportpy)).
- Each table has exactly one owner, listed in `config/ownership.yaml`. Only the owner writes to it.

Times are stored in UTC. "Today" always means your own day (`chronos.timezone` in the settings).

---

## Your first ability

Most new abilities are one function. This one lets Chronos say how much of the year is over:

```python
from datetime import date
from typing import Any

from core.skills import Skills

SKILLS = Skills("chronos")


@SKILLS.add("chronos_year_progress", r"how much of the year is (?:over|left)")
def year_progress(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Say how much of the year is over.

    Args:
        engine (Any): Chronos.
        text (str): The request, as typed.
        m (dict): The named parts of the phrase; none here.

    Returns:
        tuple[str, dict]: The sentence, and the share from 0 to 1.
    """
    today = date.today()
    start = date(today.year, 1, 1)
    share = (today - start).days / (date(today.year + 1, 1, 1) - start).days
    return f"{share:.0%} of {today.year} is over.", {"share": share}
```

1. Put the function into `modules/chronos/skills.py`, which already has `SKILLS`.
2. Tell Hestia that the intent exists:
   ```bash
   python scripts/new_intent.py --module chronos --intent chronos_year_progress --example "how much of the year is over"
   ```
3. In `modules/hecate/intent_registry.py`, add `"chronos_year_progress": READ` to `_RISK_OVERRIDES`. `READ` only looks; `WRITE` changes something.
4. Bring the generated files up to date:
   ```bash
   python scripts/build_manifests.py
   python scripts/build_module_guide.py
   python scripts/build_reference.py
   python tests/hecate_golden.py --update
   ```
5. Write a test with an answer you know beforehand in `tests/test_skills.py`, and run `python -m pytest tests/ -q`.

Rules that save you trouble:

- A phrase must be the **whole** request. `how much of the year` alone would steal other sentences.
- For anything that can't be done, `raise ValueError("I need ...")` with a full sentence. Hestia says it to the user.
- Before you change or delete something, `return confirm(...)` from `core/skills.py`. The function runs again after the yes.
- Never import another module. Ask for what you need as described [above](#how-the-modules-work-together).

[CONTRIBUTING.md](../CONTRIBUTING.md) has the rules for larger changes.

---

## How to read a docstring

Every function explains itself in Google's style:

```python
def split(total: float, people: int) -> float:
    """What each person pays.

    Args:
        total (float): The bill.
        people (int): How many share it.

    Returns:
        float: The amount for one person.

    Raises:
        ValueError: If ``people < 1``.
    """
```

- The first line says what it does or gives. Functions that answer a request also show what you can say.
- **Args** are what goes in, **Returns** what comes out, **Raises** when it refuses.
- `self` is the object and is never explained. A name that begins with `_` is for use inside its own file.

The [code reference](reference/README.md) is made from these texts. `tests/test_docstrings.py` refuses a function that says nothing.

---

## Words used here

| Word | Meaning |
|---|---|
| **Intent** | The name of something you can ask for, such as `pluto_log_expense`. The first part is usually the module |
| **Entities** | The details in a request: amount, time, name |
| **NLU** | Natural language understanding: from words to intent and entities |
| **Engine** | The class of a module |
| **Skill, ability** | One function that answers one kind of request |
| **Orchestrator** | Calls the modules and guards every call |
| **Router** | Hecate, who chooses the module |
| **Registry** | The one list of all intents, `modules/hecate/intent_registry.py` |
| **LLM** | Large language model; here usually `mistral` in Ollama |
| **Embedding** | Numbers that stand for the meaning of a text, so that similar texts can be found |
| **RAG** | Answering from passages that were looked up first, with their source |
| **Event bus** | Passes events between modules (`core/event_bus.py`) |
| **Circuit breaker** | Lets a module rest after several failures in a row (`core/circuit_breaker.py`) |
| **Hub** | The computer Hestia runs on, when other devices are connected to it |
| **Companion** | The small program on another computer |
| **Golden file** | A saved result that a test compares with, such as `tests/snapshots/hecate_decisions.json` |

---

## Questions newcomers ask

**Do I need a graphics card, Ollama or API keys to work on the code?** No. The tests run without any of them.

**Why do so many functions catch every error?** One broken part must not stop the assistant. The error is logged, and the answer says that something is missing.

**Why are there two ways to add an ability, `handle` and skills?** `handle` with its list of intents is the older one. For new abilities, prefer a skill.

**Which settings exist?** `config/laptop_config.example.yaml` lists them with explanations. Yours are in `config/laptop_config.yaml`; keys go into `.env`.

**A request goes to the wrong module. Where do I look?** Say "why did you route that to ...". Then follow [Debugging a misroute](../CONTRIBUTING.md#debugging-a-misroute).

**How do I find a function?** Open `docs/reference/search.html` and type what it should do, such as "loan balance".
