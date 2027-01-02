# The modules, one by one

Written by `python scripts/build_reference.py` from `docs/modules.yaml` and each module's `manifest.yaml`; don't edit it by hand.

For each god: what is his or her business, how it works, what to say, and which files to open first. Every single ability is in [god_function.md](../god_function.md), every function in the [code reference](reference/README.md). New here? Read [START_HERE.md](START_HERE.md) first.

| Module | Looks after |
|---|---|
| [Hestia](#hestia-the-house-itself) | The relationship with you in the moment: sessions, attention, undo and system health. |
| [Hecate](#hecate-who-decides-who-answers) | Who handles what, and in what order: routing, plans and autonomy policy. |
| [Mnemosyne](#mnemosyne-who-remembers) | What Hestia knows about you and what happened. |
| [Athena](#athena-the-librarian) | Your library of sources: ingested documents, references and paper discovery. |
| [Iris](#iris-who-sees) | What is in your photos and videos. |
| [Hermes](#hermes-the-messenger) | Contact with the outside world: email, Google Calendar and Todoist. |
| [Chronos](#chronos-who-keeps-time) | Your time: reminders, timers, availability, time zones and the sky. |
| [Hephaestus](#hephaestus-the-engineer) | Engineering and technology: design calculations, CAD, FEM, CFD, simulation, control, circuits, manufacturing, code and machines. |
| [Prometheus](#prometheus-who-brings-the-web) | The web: search, answers with sources, browser, watched pages, feeds, archives, sites, shops, tables and web tasks. |
| [Pluto](#pluto-who-minds-the-money) | Your money: spending, budgets, bills, loans, investments, risk and tax. |
| [Apollo](#apollo-who-looks-after-your-health) | Your health: first aid, symptoms, vital signs, laboratory values, medicines, check-ups, risks, sleep, mood, food, training and your medical file. |
| [Artemis](#artemis-who-keeps-you-on-target) | What you intend and the work to do it: goals, habits, tasks and focus. |
| [Dionysus](#dionysus-who-makes-it-fun) | Fun and taste: parties, games, drinks, recommendations, lists, outings and recharge. |
| [Ares](#ares-the-strategist) | Decisions under uncertainty: options, analyses, playbooks and outcomes. |
| [Metis](#metis-who-thinks-before-anyone-writes) | The mind behind the works: ideas, concepts, figures, series and scripts; and utility writing: drafts, edits, style profile and translation. |
| [Orpheus](#orpheus-who-makes-things) | Creative works: songs, music videos, films, audiobooks, comics, pictures and voices; any other kind of file, and turning one into another; poems, lyrics, stories and their versions. |
| [Oracle](#oracle-who-looks-ahead) | Foresight across your life: correlations, risks, collisions and pace forecasts, from other modules' data. |
| [Tethys](#tethys-who-looks-after-the-laptop) | Looking after this Windows laptop: its settings, services, disks, drivers, programs, security, network, power, recovery and upkeep, always with your approval. |
| [Charon](#charon-the-ferryman) | Travel: trips, bookings, itineraries, travel papers and visas, trip budgets, companions, disruptions and loyalty points. It never books or pays. |
| [Aeolus](#aeolus-who-runs-the-house) | The house: smart home devices, automations, climate, energy, air, water, security, presence and rooms, through Home Assistant. |
| [Soteria](#soteria-who-keeps-you-safe) | Safety: how well each device is protected, the filter for ads, telemetry and malware sites, who is on the home network, your private network (VPN), and suspicious programs and files. |
| [Demeter](#demeter-who-feeds-you) | The kitchen: pantry, recipes, step-by-step cooking, meal plans, the shopping list, food safety and everything a cook knows by heart. She asks Apollo about your health before she suggests a dish. |

## Hestia, the house itself

Hestia is the assistant you talk to. Her part of the code keeps the conversation, the inbox, undoing, shortcuts, connected devices and long jobs. It also holds the orchestrator, through which every call to another module goes: it applies the safety rules, waits for your yes, and catches errors.

**Say, for example:** "what needs my attention" · "undo that" · "show my phone data" · "what data do you store about me" · "what needs my decision today"

| Read first | What it is for |
|---|---|
| [`modules/hestia/orchestrator.py`](reference/modules/hestia/orchestrator.md) | HestiaOrchestrator: routes queries through Hecate to registered modules. |
| [`modules/hestia/core_module.py`](reference/modules/hestia/core_module.md) | The abilities that belong to Hestia herself. |
| [`modules/hestia/platform_skills.py`](reference/modules/hestia/platform_skills.md) | Words for what runs underneath: long goals and jobs, things to keep an eye on, workflows, the emergency stop and the log of consequences, model choice and cost, tools from other programs, backups, briefings and repairs. |
| [`modules/hestia/device_skills.py`](reference/modules/hestia/device_skills.md) | Your other devices in words: what they report, sending things between them, and errands for a computer that runs the companion. |
| [`modules/hestia/desk_skills.py`](reference/modules/hestia/desk_skills.md) | What Hestia does herself at the desk: the few things today that only you can decide; a last check of finished work, which trusts nobody's word; a look at her own mistakes that turns repeated corrections into rules; and the regular jobs that go with all of it. |

- Not its business: any domain data (notes, profile and preferences belong to Mnemosyne)
- Keeps in `data/`: `inbox.db`, `metrics/`, `logs/`, `hecate/plans.db`, `hecate/jobs.db`, `hecate/book.db`, `ledger/`, `vault/`, `devices/`, `hecate/autonomy.json`

## Hecate, who decides who answers

Hecate stands at the crossroads. For one request she names the module, from the registry first and by rules after that. For a goal that needs several modules she leads them as a team: she splits the goal, lets modules work at the same time, hands findings on, checks the results, finds a stand-in when one fails, and writes one answer.

**Say, for example:** "what did you check before answering that" · "teach me thermodynamics" · "who is good at what" · "show how the team worked"

**Keep in mind:** She has no data about you, only what she learned about which module helps with what.

| Read first | What it is for |
|---|---|
| [`modules/hecate/intent_registry.py`](reference/modules/hecate/intent_registry.md) | Single source of truth mapping every canonical, NLU-facing intent name to the module that owns it. |
| [`modules/hecate/engine.py`](reference/modules/hecate/engine.md) | Hecate, who decides which module answers a request. |
| [`modules/hecate/conductor.py`](reference/modules/hecate/conductor.md) | Hecate as the head of the team. |
| [`modules/hecate/lesson.py`](reference/modules/hecate/lesson.md) | A lesson, taught by the whole team under Hecate: Mnemosyne brings what you already know and told her, Athena the documents, the facts and the order of the ideas, Iris the drawing, Orpheus the narration, Metis another explanation when one didn't land and a judgement of answers in your own words. |

- Not its business: any domain logic

## Mnemosyne, who remembers

Every fact you tell Hestia is kept with where it came from. Facts, talks and notes are linked into a web, so a question can follow connections instead of only matching words. Longer talks are summed up from time to time. When a new fact contradicts an old one, she asks. She also makes quizzes and study cards from what you learn.

**Say, for example:** "remember that my bike needs service in March" · "what connects to entropy" · "quiz me on thermodynamics" · "show my memory web" · "today's lesson"

| Read first | What it is for |
|---|---|
| [`modules/mnemosyne/engine.py`](reference/modules/mnemosyne/engine.md) | MnemosyneEngine: unified entry point for memory, goals, and summarisation. |
| [`modules/mnemosyne/db.py`](reference/modules/mnemosyne/db.md) | SQLite3 wrapper for Mnemosyne database. |
| [`modules/mnemosyne/memory_web.py`](reference/modules/mnemosyne/memory_web.md) | Mnemosyne's memory web: everything Hestia remembers, connected the way a mind connects things. |
| [`modules/mnemosyne/extensions.py`](reference/modules/mnemosyne/extensions.md) | The user-facing half of the extended Mnemosyne features, kept out of engine.py (already ~1200 lines) as a mixin that ``MnemosyneEngine`` inherits |
| [`modules/mnemosyne/tutor_skills.py`](reference/modules/mnemosyne/tutor_skills.md) | Four weeks of evening lessons of about 20 minutes. |

- Not its business: document contents (Athena); goals (Artemis); reminders (Chronos); paper discovery (Athena)
- Keeps in `data/`: `hestia.db`, `chroma/`
- Others may ask: `allergies`, `context_facts`, `device_location`, `diet`, `last_answer`, `location_label`, `preference`, `recall`, `recent_notes`, `recent_talk`, `study_topics`
- Tells others: `location.changed`
- Listens to: `fact.observed`, `paper.discovered`, `topic.followed`, `topic.unfollowed`

## Athena, the librarian

Athena reads your documents, cuts them into passages and finds passages by words and by meaning at the same time. An answer is written only from the passages found, and each sentence is checked against its source. A second index, the scout, knows the files on all drives. She also finds papers and shows which of your documents cite each other.

**Say, for example:** "scan my whole laptop and drives for documents" · "make a pdf report on heat transfer" · "any new papers on my topics" · "who cites attention is all you need" · "review the contract lease.pdf, I am the tenant"

| Read first | What it is for |
|---|---|
| [`modules/athena/engine.py`](reference/modules/athena/engine.md) | AthenaEngine — the single public entry point Hestia calls. |
| [`modules/athena/services/query_service.py`](reference/modules/athena/services/query_service.md) | Full query pipeline — fixed for Hestia (relative imports). |
| [`modules/athena/local_rag.py`](reference/modules/athena/local_rag.md) | Hybrid retrieval engine: dense embeddings (ChromaDB) + sparse BM25. |
| [`modules/athena/scout.py`](reference/modules/athena/scout.md) | Athena Scout: index every document on the laptop and on any connected drive, so Hestia can answer from files you have forgotten you have. |
| [`modules/athena/grounded.py`](reference/modules/athena/grounded.md) | Grounded answers from your documents. |
| [`modules/athena/contract_skills.py`](reference/modules/athena/contract_skills.md) | A contract read from your side: what you give and get, the clauses that carry the most risk with their exact words, what a normal contract would have and this one hasn't, and what to ask a lawyer. |

- Not its business: web pages not yet ingested (Prometheus); learning state (Mnemosyne); writing (Metis)
- Keeps in `data/`: `athena/`
- Others may ask: `evidence_bundle`, `find_file`, `library_documents`, `passages`, `reference_for`
- Tells others: `document.ingested`, `paper.discovered`, `topic.followed`, `topic.unfollowed`

## Iris, who sees

Iris takes in photos and videos, describes them with a vision model on this computer, reads text in them, groups faces if you allow it, and measures parts beside a thing of known size. When she sees a receipt, food or a machine part, she tells the module that knows what to do with it.

**Say, for example:** "what is on my screen" · "find the events in my photos from March" · "type up my handwritten notes in page1.jpg" · "name the places in my photos"

| Read first | What it is for |
|---|---|
| [`modules/iris/iris_engine.py`](reference/modules/iris/iris_engine.md) | IrisEngine: single entry point for Iris image/video/audio ingestion and search. |
| [`modules/iris/ingestion.py`](reference/modules/iris/ingestion.md) | Iris ingestion and deduplication using IrisDB (sqlite3, no ORM). |
| [`modules/iris/analyser.py`](reference/modules/iris/analyser.md) | Look at pictures and videos: describe them, read their text and find similar ones. |
| [`modules/iris/identify.py`](reference/modules/iris/identify.md) | Iris: what is this, and how big is it? |

- Not its business: what content means for money, engineering or health
- Keeps in `data/`: `iris/`
- Others may ask: `export_review`, `image_text`, `media_index`, `recording_text`
- Tells others: `food.detected`, `part.detected`, `receipt.detected`

## Hermes, the messenger

Hermes is the only one who touches Gmail, Google Calendar and Todoist. He reads and sorts mail, drafts answers, finds times for meetings and notices when nobody replied. Nothing is sent, booked or deleted without your yes, and a guard looks at each mail once more before it goes out.

**Say, for example:** "what's on my calendar today" · "sort my inbox" · "who hasn't replied to me yet" · "prepare me for my meeting with Priya" · "check my promise log"

**Needs:** A free Google sign-in (docs/API_KEYS.md).

| Read first | What it is for |
|---|---|
| [`modules/hermes/engine.py`](reference/modules/hermes/engine.md) | HermesEngine: Gmail and Google Calendar integration module. |
| [`modules/hermes/workflows.py`](reference/modules/hermes/workflows.md) | email templates, follow-ups and meeting load |
| [`modules/hermes/guard.py`](reference/modules/hermes/guard.md) | The send guard. |
| [`modules/hermes/promise_skills.py`](reference/modules/hermes/promise_skills.md) | The log of promises, yours and other people's, kept from email and notes; and a brief before each meeting with somebody from outside. |

- Not its business: reminders (Chronos); goals and local tasks (Artemis)
- Keeps in `data/`: `hermes/`, `hermes_state.json`, `google_token.json`
- Others may ask: `mail_waiting`, `mail_with`, `open_tasks`, `promises_due`, `upcoming_events`
- Tells others: `alert.raised`, `email.reply_overdue`

## Chronos, who keeps time

Reminders are kept in a small database and looked at every 30 seconds, so they work without the language model. Chronos understands rules such as "every second Friday", knows your holidays, time zones, the weather and the sun, plans backwards from a deadline and finds free time.

**Say, for example:** "remind me to call mom tomorrow at 9am" · "what does my day look like tomorrow" · "will the rain ruin my plans today" · "where did my time go last week"

| Read first | What it is for |
|---|---|
| [`modules/chronos/engine.py`](reference/modules/chronos/engine.md) | ChronosEngine: time, date, weather, and reminder module. |
| [`modules/chronos/reminders.py`](reference/modules/chronos/reminders.md) | ReminderService: the scheduling brain behind Chronos reminders. |
| [`modules/chronos/recurrence.py`](reference/modules/chronos/recurrence.md) | Pure (no I/O, no DB, no network) helpers for Chronos's recurring reminders. |
| [`modules/chronos/agenda.py`](reference/modules/chronos/agenda.md) | Pure helpers behind two Chronos features that combine several sources |

- Not its business: email; outside delivery; tasks
- Keeps in `data/`: `chronos/`
- Others may ask: `coming_reminders`, `day_load`, `due_reminders`, `free_slots`, `free_time_today`
- Tells others: `alert.raised`, `reminder.fired`
- Listens to: `location.changed`

## Hephaestus, the engineer

Calculations are written as small functions with named inputs in SI units; the same function shows the formula and the steps. From a sentence such as "a flange with six holes" he makes a 3D model, checks it for printing, prepares meshes and simulations, and starts programs such as FreeCAD if they are there. Code, machines and data analysis are his too.

**Say, for example:** "make a drawing of bracket.stl" · "enthalpy of steam at 200 C and 10 bar" · "what engineering tools do you have" · "review your code" · "what moved in sales.csv"

**Keep in mind:** Results are first estimates from textbook formulas and don't replace a proper check.

| Read first | What it is for |
|---|---|
| [`modules/hephaestus/mech/core.py`](reference/modules/hephaestus/mech/core.md) | The calculator framework: a calculator declares its parameters (dimension + the words people use for them), and ``solve`` works out from plain English which number is which. |
| [`modules/hephaestus/mech/calcs_mech.py`](reference/modules/hephaestus/mech/calcs_mech.md) | Strength of materials and machine elements. |
| [`modules/hephaestus/mech/workshop.py`](reference/modules/hephaestus/mech/workshop.md) | The workshop: turns a Hestia request into an engineering result. |
| [`modules/hephaestus/engine.py`](reference/modules/hephaestus/engine.md) | HephaestusEngine: engineering and technology. |
| [`modules/hephaestus/science_skills.py`](reference/modules/hephaestus/science_skills.md) | Mathematics, fluids, units, data, plots and checks of simulations, in words. |
| [`modules/hephaestus/maker_skills.py`](reference/modules/hephaestus/maker_skills.md) | Two jobs for the workshop. |

- Not its business: the live web (Prometheus); your library (Athena); changing Windows (Tethys)
- Keeps in `data/`: `hephaestus/`
- Others may ask: `calculation_review`
- Tells others: `alert.raised`

## Prometheus, who brings the web

Prometheus searches several services at once, reads the best pages, writes an answer and checks each statement against its source. He can use your own browser's tabs, watch pages and prices, follow feeds, and do tasks on websites step by step; anything final waits for your yes. Every address is checked before it is opened.

**Say, for example:** "summarise this page" · "compare my open tabs" · "headlines from every source about batteries" · "follow news about solid-state batteries" · "what changed at my competitors"

| Read first | What it is for |
|---|---|
| [`modules/prometheus/engine.py`](reference/modules/prometheus/engine.md) | PrometheusEngine: everything Hestia does on the web. |
| [`modules/prometheus/web.py`](reference/modules/prometheus/web.md) | One careful way to fetch an address that came from you or from a page: only public addresses, every redirect checked again, a limit on size and time. |
| [`modules/prometheus/nav/answer.py`](reference/modules/prometheus/nav/answer.md) | The answer engine: search -> read -> rank -> write -> verify. |
| [`modules/prometheus/nav/agent.py`](reference/modules/prometheus/nav/agent.md) | The web agent: does multi-step tasks in a real browser - search several sites, compare, fill forms, add to cart, look things up behind your logins (when connected to your own browser) - by observing the page and choosing one action at a time with the local model. |
| [`modules/prometheus/monitor.py`](reference/modules/prometheus/monitor.md) | Page monitors for Hephaestus (scheduled checks, change detection). |
| [`modules/prometheus/market_skills.py`](reference/modules/prometheus/market_skills.md) | Markets, seen from the outside: companies that show a reason to buy this week, what changed at your competitors, and a hard question weighed from both sides. |

- Not its business: your library (Athena); finance (Pluto); whether a link or file is dangerous (Soteria); engineering (Hephaestus)
- Keeps in `data/`: `prometheus.db`, `prometheus_forms.json`, `prometheus/`, `web_pages.db`, `web_tasks.db`, `web_agent_policy.json`, `research/`
- Others may ask: `flight_status`, `link_state`, `page_text`, `recipe_page`, `web_results`

## Pluto, who minds the money

Expenses, bills, loans and investments are in one database. Around it are many small calculators: budgets, tax by the rules in config/india_rules.yaml, risk, forecasts, retirement. The figures come from formulas; the language model only explains them. Pluto never moves money.

**Say, for example:** "log an expense of 500 rupees for groceries" · "can I afford a 60000 phone" · "show my money dashboard" · "how much 80C room do I have left" · "13 week cash forecast"

**Keep in mind:** General information, not financial advice.

| Read first | What it is for |
|---|---|
| [`modules/pluto/engine.py`](reference/modules/pluto/engine.md) | PlutoEngine coordinator with dependency injection and health checks. |
| [`modules/pluto/db.py`](reference/modules/pluto/db.md) | Database connections with pooling and context managers. |
| [`modules/pluto/personal_finance.py`](reference/modules/pluto/personal_finance.md) | Personal finance manager with improved error handling, caching, and LLM client. |
| [`modules/pluto/wealth.py`](reference/modules/pluto/wealth.md) | Second batch of planning tools, building on ``fpwm.py``. |
| [`modules/pluto/risk.py`](reference/modules/pluto/risk.md) | Pluto Risk: an Aladdin-style risk view of your own portfolio |
| [`modules/pluto/treasury_skills.py`](reference/modules/pluto/treasury_skills.md) | Thirteen weeks of money in and out, once as expected and once with your largest customer a month late, and the unpaid invoices it needs for that. |

- Not its business: reading receipt images (Iris); goals (Artemis); decisions (Ares)
- Keeps in `data/`: `pluto/`, `pluto.db`
- Others may ask: `bills_due`, `budget_left`, `daily_spending`, `month_spending`, `receipt_look`, `spend_spike`
- Tells others: `alert.raised`, `expense.logged`
- Listens to: `receipt.detected`

## Apollo, who looks after your health

Apollo keeps sleep, moods, training, food and measurements, compares them with your own usual values, and explains laboratory reports. First aid and the check for urgent symptoms work without internet and without a language model. He knows common dangerous mixtures of medicines and says when something belongs to a doctor.

**Say, for example:** "I slept 7.5 hours, pretty good quality" · "first aid for burns" · "my blood pressure is 128 over 82" · "am I training too much"

**Keep in mind:** He orders, compares and warns; he doesn't diagnose or prescribe. In an emergency call 112.

| Read first | What it is for |
|---|---|
| [`modules/apollo/engine.py`](reference/modules/apollo/engine.md) | ApolloEngine: personal health tracking module for workouts, sleep, mood, weight, hydration, and health goals — plus AI-generated feedback and health summaries. |
| [`modules/apollo/aid.py`](reference/modules/apollo/aid.md) | First aid and warning signs, as data. |
| [`modules/apollo/vital_skills.py`](reference/modules/apollo/vital_skills.md) | Vital signs for you and your family, your body in figures, heart zones, and whether your body is fighting something. |
| [`modules/apollo/insights.py`](reference/modules/apollo/insights.md) | Pure, dependency-free helpers for Apollo's analytics. |
| [`modules/apollo/db.py`](reference/modules/apollo/db.md) | The health records: sleep, moods, workouts, weight, water, meals, pain and goals (SQLite). |

- Not its business: habits and goals (Artemis)
- Keeps in `data/`: `apollo/`
- Others may ask: `allergies`, `daily_metrics`, `food_check`, `health_signals`, `mood_days`, `recent_mood`
- Tells others: `workout.logged`
- Listens to: `food.detected`

## Artemis, who keeps you on target

Habits, goals, tasks and focus sessions are kept in one file. Artemis counts streaks fairly (breaks and pauses are allowed), notices when a goal falls behind, plans projects by their critical path, and ticks habits off by herself when another module reports it, such as a workout from Apollo.

**Say, for example:** "track a new habit called drink water" · "what are my goals" · "which habits will I miss" · "how much have I focused this week" · "which skill should I prove next to become a design engineer in Pune"

| Read first | What it is for |
|---|---|
| [`modules/artemis/tracker.py`](reference/modules/artemis/tracker.md) | Persistent tracker for habits and goals. |
| [`modules/artemis/engine.py`](reference/modules/artemis/engine.md) | ArtemisEngine: JSON-backed habit and goal tracker, plus AI-generated motivation and productivity coaching. |
| [`modules/artemis/drift.py`](reference/modules/artemis/drift.md) | Is a goal on track? |
| [`modules/artemis/career_skills.py`](reference/modules/artemis/career_skills.md) | The one skill to prove next for the job you want: real openings are counted, compared with what your resume shows, and the gap that opens the most doors becomes a project for two weekends. |

- Not its business: money targets (Pluto); health targets (Apollo)
- Keeps in `data/`: `artemis/`
- Others may ask: `active_goals`, `focus_sessions`, `habit_history`
- Tells others: `focus.ended`, `focus.started`, `goal.at_risk`, `habit.completed`
- Listens to: `apollo.workout_logged`, `decision.made`, `dionysus.item_finished`, `orpheus.words_logged`

## Dionysus, who makes it fun

He recommends films, music and books that fit your taste and learns from what you didn't like. For parties he plans food, guests and costs, and runs games on everybody's phones: the rules and secrets stay on this computer, the phones only show what each player may see.

**Say, for example:** "what's on my watchlist" · "let's play hangman" · "how much food do we need for the party" · "where can I watch Interstellar"

| Read first | What it is for |
|---|---|
| [`modules/dionysus/engine.py`](reference/modules/dionysus/engine.md) | Dionysus, who looks after films, music, outings and fun. |
| [`modules/dionysus/arcade.py`](reference/modules/dionysus/arcade.md) | The party room: guests join with their phones, the TV or a laptop shows the game, and this file keeps the rules. |
| [`modules/dionysus/party_skills.py`](reference/modules/dionysus/party_skills.md) | The party planner: when, who, how much of everything, what is left to do, the invitation, and who owes whom afterwards. |
| [`core/party_web.py`](reference/core/party_web.md) | The party on the web. |

- Not its business: calendar booking (Chronos); nutrition (Apollo)
- Keeps in `data/`: `dionysus/`
- Others may ask: `activity_options`
- Tells others: `item.finished`
- Listens to: `risk.raised`

## Ares, the strategist

Ares lays out options, risks and plans. The language model finds the points, and arithmetic does the weighing: tables with weights, simulations, Bayes. He writes down what you decided and how sure you were, and asks later how it turned out, so he can tell you how good your judgement is.

**Say, for example:** "how have my past decisions turned out" · "what playbooks do I have" · "remind me to revisit my job decision in 2 weeks" · "rank my GATE options: M.Tech, PSU, private job" · "which deals are going cold"

| Read first | What it is for |
|---|---|
| [`modules/ares/engine.py`](reference/modules/ares/engine.md) | Ares, who helps you to decide and to plan. |
| [`modules/ares/matrix.py`](reference/modules/ares/matrix.md) | a weighted decision matrix with "what would change the answer" |
| [`modules/ares/simulate.py`](reference/modules/ares/simulate.md) | Lightweight Monte Carlo for numeric decisions. |
| [`modules/ares/journal.py`](reference/modules/ares/journal.md) | The decision journal for decisions you log by hand: what you decided, why, what you expect, and when to look back. |
| [`modules/ares/verdict_skills.py`](reference/modules/ares/verdict_skills.md) | Ares on plans, past choices and deals: attacking a plan until its weakest assumption shows, with a cheap test decided beforehand; a fuller entry in the decision journal, looked back on after 90 days; how sure you were against how often you were right; and open deals judged by what the buyer did, not by how hopeful your notes sound. |

- Not its business: executing the steps of a decision
- Keeps in `data/`: `ares.db`
- Others may ask: `decision_constraints`
- Tells others: `decision.made`, `fact.observed`

## Metis, who thinks before anyone writes

One half finds ideas by real techniques, works out characters, figures and scripts. The other half looks after everyday writing: corrections, shortening, tone, your own style. Spelling of units and references is checked by rules, so those corrections are certain.

**Say, for example:** "give me 5 ideas for a college tech fest" · "synonyms for robust" · "do a deep review of thesis.docx" · "what's my writing style profile" · "analyse the customer feedback in reviews.csv"

| Read first | What it is for |
|---|---|
| [`modules/metis/engine.py`](reference/modules/metis/engine.md) | MetisEngine: writing-assistance module (grammar/spelling correction, clarity, style, tone, rewriting, content drafting, summarising, citation formatting, consistency checks, readability, and writing stats). |
| [`modules/metis/checks.py`](reference/modules/metis/checks.md) | Metis' deterministic checks: technical and academic writing (units, acronyms, figure/table/equation and citation references, numbers, style), British/American spelling, and word-level diffs of an edit. |
| [`modules/metis/muse_skills.py`](reference/modules/metis/muse_skills.md) | Metis as the mind behind the works: ideas by real techniques instead of a plain list, concepts, characters, series, scripts and storyboards that Orpheus can film, and names, hooks and slogans. |
| [`modules/metis/document.py`](reference/modules/metis/document.md) | Proofread a whole document file: Word (.docx), Markdown, plain text, or LaTeX (text paragraphs only). |
| [`modules/metis/listen_skills.py`](reference/modules/metis/listen_skills.md) | Texts that other people or your own notes hold: what customers complain about most, in their words, and a task you did once turned into steps for somebody on their first day. |

- Not its business: finished fiction and verse, sound and pictures (Orpheus); email threads (Hermes); reference records (Athena)
- Keeps in `data/`: `metis/`
- Others may ask: `film_script`, `voice_profile`
- Tells others: `fact.observed`

## Orpheus, who makes things

Orpheus writes poems and stories, and in the studio makes songs, pictures, films and audiobooks. Heavy work goes to free services and runs as a job, so the laptop stays usable. He also makes almost any kind of file, from slides to 3D models, and turns one kind into another.

**Say, for example:** "write me a poem about the ocean" · "make a podcast about black holes" · "make a music video about a lonely satellite" · "what kinds of files can you make" · "make a week of posts from idea.m4a"

**Needs:** The free Hugging Face key for singing and moving pictures (docs/API_KEYS.md).

| Read first | What it is for |
|---|---|
| [`modules/orpheus/engine.py`](reference/modules/orpheus/engine.md) | OrpheusEngine: creative writing module for poems, lyrics, short stories, brainstorming, creative prompt generation, name generation, and working with text the user already wrote — continuing it in-voice, critiquing it, or rewriting it in a different style. |
| [`modules/orpheus/studio.py`](reference/modules/orpheus/studio.md) | Where songs, films, music videos, audiobooks, comics and pictures are made. |
| [`modules/orpheus/forge.py`](reference/modules/orpheus/forge.md) | "Make me anything": finds out what kind of thing a wish means and in which formats, has its content written, and builds the file. |
| [`modules/orpheus/voices.py`](reference/modules/orpheus/voices.md) | A company of actors: characters from a giant to a small girl, in more than twenty languages. |
| [`modules/orpheus/compose.py`](reference/modules/orpheus/compose.md) | A small band without the internet: chords, bass, drums and a melody, worked out from the kind of music and the mood and played by this program itself. |
| [`modules/orpheus/content_skills.py`](reference/modules/orpheus/content_skills.md) | A week of posts out of one voice note: the strongest passages with their times, turned into pieces that sound like you and hold nothing you didn't say. |

- Not its business: utility prose (Metis)
- Keeps in `data/`: `orpheus/`
- Others may ask: `creation_versions`
- Tells others: `fact.observed`, `words.logged`

## Oracle, who looks ahead

Oracle has no records of her own about your days. She asks the others and looks for patterns: what goes with good days, when too much falls together, whether a goal will be reached. She notes her forecasts and checks later whether they were right.

**Say, for example:** "what drives my mood" · "which habits help my mood" · "what has changed in my life lately"

**Keep in mind:** She needs weeks of entries and says so when there are too few.

| Read first | What it is for |
|---|---|
| [`modules/oracle/engine.py`](reference/modules/oracle/engine.md) | The Oracle: the only place where data from several modules is combined. |
| [`modules/oracle/skills.py`](reference/modules/oracle/skills.md) | The Oracle's deeper foresight: what goes with your good days once weekends and trends are taken out, what has changed in your life lately, and self-experiments that can tell cause from coincidence. |
| [`modules/oracle/store.py`](reference/modules/oracle/store.md) | The Oracle's own records: progress snapshots (for pace forecasts), every forecast it made with its outcome (for calibration), and the insights it raised. |

- Not its business: habits or goals (Artemis); health logs (Apollo); money (Pluto); reminders (Chronos)
- Keeps in `data/`: `oracle/`
- Others may ask: `schedule_risk`
- Tells others: `forecast.updated`, `insight.created`, `risk.raised`

## Tethys, who looks after the laptop

Everything she can change in Windows is in a fixed catalogue with its exact command and, where possible, the way back. She shows the command, waits for your yes, runs it, checks the result and writes it down. Requests are matched against phrases, never guessed.

**Say, for example:** "why is my laptop so slow" · "when will my disk be full" · "undo the last laptop change" · "what can you change on my laptop"

**Keep in mind:** Windows 10 and 11 only. Refused from phones, Telegram and Echo speakers unless you allow it.

| Read first | What it is for |
|---|---|
| [`modules/tethys/catalog.py`](reference/modules/tethys/catalog.md) | The commands Tethys may run, and how a sentence is matched to one. |
| [`modules/tethys/engine.py`](reference/modules/tethys/engine.md) | Tethys looks after this Windows laptop: services, disks, files, drivers, programs, security, network, power, start-up, development tools and the rest of ``modules/tethys/ops/``. |
| [`modules/tethys/route.py`](reference/modules/tethys/route.md) | Decides, without a language model, whether a request is for Tethys and what it asks. |
| [`modules/tethys/ops/windows.py`](reference/modules/tethys/ops/windows.md) | Windows itself: settings, features, services, accounts, UAC, policy, registry, shell, power (sections 1, 9 and 11). |

- Not its business: machine status, large files and code tools (Hephaestus); finding and indexing documents (Athena); reminders and timers (Chronos)
- Keeps in `data/`: `tethys/`
- Others may ask: `desktop_capabilities`, `office_artifact_check`
- Tells others: `alert.raised`

## Charon, the ferryman

Trips, bookings and papers are kept together. Charon notices bookings that overlap, papers that run out, and visas that are needed (from config/countries.json), plans days by distance, and shares costs among travellers.

**Say, for example:** "plan a trip to Goa from 3 to 8 January" · "my passport expires on 3 March 2031" · "show my travel bookings" · "when is the best time to visit Ladakh"

**Keep in mind:** He never books or pays. Check visa answers with the embassy.

| Read first | What it is for |
|---|---|
| [`modules/charon/engine.py`](reference/modules/charon/engine.md) | Charon looks after your trips from the first idea to the last refund: where and when, who comes, what is booked, what to do each day, which papers you need, what it costs, and what to do when something is cancelled. |
| [`modules/charon/planning.py`](reference/modules/charon/planning.md) | Trips, the plan for each day, facts about places, and who comes along. |
| [`modules/charon/bookings.py`](reference/modules/charon/bookings.md) | Bookings from the search to the refund, and help when something is late, cancelled, missed or lost. |
| [`modules/charon/papers.py`](reference/modules/charon/papers.md) | Passports, visas and other papers; what a trip costs and who owes whom; loyalty points and preferences; and figures about past trips. |

- Not its business: your expenses as a whole (Pluto); outings near home (Dionysus); the weather where you are (Chronos); your email and calendar (Hermes)
- Keeps in `data/`: `charon/`
- Others may ask: `itinerary_constraints`
- Tells others: `alert.raised`

## Aeolus, who runs the house

Aeolus talks to Home Assistant on your own network, which talks to lamps, locks and sensors of nearly every maker. He keeps readings, turns sentences into automations, finds waste of electricity and warns of leaks or smoke. Doors, locks and heaters always need a yes.

**Say, for example:** "which lights are on" · "at sunset turn on the porch light" · "where am I wasting electricity" · "should i open the window"

**Needs:** Home Assistant.

| Read first | What it is for |
|---|---|
| [`modules/aeolus/engine.py`](reference/modules/aeolus/engine.md) | Aeolus runs the house: it controls and watches devices, runs automations, and explains electricity, water, air and security. |
| [`modules/aeolus/bridge.py`](reference/modules/aeolus/bridge.md) | Talks to Home Assistant, the free hub that runs in your house and already speaks Matter, Thread, Zigbee, Z-Wave, Wi-Fi, Bluetooth and MQTT, and links to Google Home, Apple Home and Alexa. |
| [`modules/aeolus/commands.py`](reference/modules/aeolus/commands.md) | Turns a sentence into something to do in the house, finds the devices it means, and builds the Home Assistant calls. |
| [`modules/aeolus/automation.py`](reference/modules/aeolus/automation.md) | Automations for the house: reading them from a sentence, and deciding when they run. |

- Not its business: this laptop (Tethys); the weather outside (Chronos); the electricity bill as an expense (Pluto)
- Keeps in `data/`: `aeolus/`
- Others may ask: `endpoint_capabilities`
- Tells others: `alert.raised`

## Soteria, who keeps you safe

Soteria checks devices point by point and repairs what you allow; each change can be undone. She runs the filter against ads, telemetry and malware sites for the whole Wi-Fi, watches who joins the network, sets up your own VPN, looks at suspicious files and keeps a locked box for important ones.

**Say, for example:** "check the security of my laptop" · "who is on my wifi" · "is setup.exe safe" · "raise the shields"

**Keep in mind:** She makes attacks much harder. Nothing makes a device unhackable.

| Read first | What it is for |
|---|---|
| [`modules/soteria/engine.py`](reference/modules/soteria/engine.md) | Soteria keeps your devices, your network and your privacy safe. |
| [`core/shield.py`](reference/core/shield.md) | What makes a computer hard to attack: a fixed list of checks, and for most of them a change that can be undone. |
| [`modules/soteria/dns.py`](reference/modules/soteria/dns.md) | The filter for the home Wi-Fi. |
| [`modules/soteria/fortress.py`](reference/modules/soteria/fortress.md) | The part of Soteria that stands guard: the bubble round this computer, the false doors and papers, the seal on sensitive places, camera and microphone, leaked accounts, the safe box with copies of your documents, and rules for children's devices. |

- Not its business: single settings of this laptop you name yourself (Tethys); locks, alarms and cameras of the house (Aeolus); API keys and passwords of Hestia (the vault)
- Keeps in `data/`: `soteria/`
- Others may ask: `destination_review`
- Tells others: `alert.raised`

## Demeter, who feeds you

Demeter knows what is in the pantry and when it runs out, suggests dishes from it, and leads through a recipe step by step with timers, also by voice. Before she suggests anything she asks Apollo what you must not eat.

**Say, for example:** "what should I use up first" · "plan my meals for the week" · "my curry is too salty" · "is chicken left out for 3 hours safe"

**Keep in mind:** With a severe allergy, read every label.

| Read first | What it is for |
|---|---|
| [`modules/demeter/engine.py`](reference/modules/demeter/engine.md) | Demeter runs the kitchen: what is in the pantry, what to cook with it, how to cook it step by step with your hands in the dough, what to buy, what to eat this week, and whether something is still safe to eat. |
| [`modules/demeter/recipes.py`](reference/modules/demeter/recipes.md) | Recipes: the built-in ones, your own, those of TheMealDB and those on a web page, all in one shape |
| [`modules/demeter/cook.py`](reference/modules/demeter/cook.md) | Cooking a dish step by step, hands free. |
| [`modules/demeter/plan_skills.py`](reference/modules/demeter/plan_skills.md) | A week of meals that suits you, the shopping for it, when to begin so that everything is ready together, and what Apollo thinks of a dish. |

- Not its business: allergies, conditions, medicines, calorie goals and logged meals (Apollo); restaurants, outings and an idea without a recipe (Dionysus); what groceries cost (Pluto); timers outside the kitchen (Chronos); opening web pages (Prometheus)
- Keeps in `data/`: `demeter/`
- Others may ask: `dinner_today`, `pantry_availability`
- Tells others: `alert.raised`
