# After the first set-up on the laptop

- **Hearing**: a recording with only noise is no longer turned into words. Her own list of program names, film credits and sentences in a loop are dropped.
- `python scripts/hearing_check.py` names the recordings that hold no sentence and doesn't count them; `--mend` reads only those again.
- **Talking over her** is off when the microphone hears her louder than you (`barge_in.force: true` switches it back on). `--calibrate-mic` says when your voice is too soft.
- **Understanding**: broken details from the small model are thrown away, and a few more free wordings have a fixed meaning.
- The light browser steps aside when it is slower than Chromium. `api_keys.py setup` also asks for Gemini and OpenRouter.

---

# What was worth taking from the list of 96 repositories

Run `pip install -r requirements.txt` once; three small packages are new. Say these to try it:

- **Hephaestus**: "optimise a combined brayton sco2 orc cycle at 1200 C", "sco2 brayton cycle 200 bar 700 C", "orc for a 120 C heat source condensing at 35 C", "root locus of 1/(s(s+2)(s+4))", "nyquist plot of 1/(s+1)^3",
  "bifacial pv output in Pune 5 kW tilt 20 on concrete", "design a pump impeller for 50 m3/h 20 m 2900 rpm" (with an STL).
- **Ares**: "compare job offers: Pune: salary 12, commute 40; Chennai: salary 15, commute 90; weights: salary 3, commute 1". It also says how firm the winner is.
- **Pluto**: "import my mutual fund statement" (CAMS/KFintech). The password is asked for in the terminal, never in the chat. Funds now count with their real value in your net worth.
- **Mnemosyne**: study cards come back when FSRS-6 says so, instead of SM-2. Your cards keep their progress.
- **Apollo**: "import my run from morning.gpx" (GPX, TCX, FIT). **Athena**: "find membrane humidity in my zotero library". **Tethys**: "mirror my phone screen" (needs scrcpy).
- **Everyday words** that only the language model understood: "what should I revise today", "how long did I study today", "how did I use my laptop today", "back up hestia", "split 12000 among 7 people", "forecast my expenses next month".
- **Opens any program you have** by its name ("open whatsapp"). Until now she knew eight, and "open calculator" needed the language model.

Mended: "brayton cycle pressure ratio 12 turbine inlet 1300 C" took 12 for the turbine's efficiency and said the machine can't run.

What was done with each of the 96, and why, is in `docs/REPOSITORIES.md`.

---

# A light browser, and an idle one that closes

- **Chromium closes after five idle minutes.** The code for that existed, but nothing called it, so once Hestia had opened a web page, Chromium stayed in memory until she was closed. This needs nothing from you.
- **Optional: a light browser for reading pages** (Obscura 0.2.9). `python scripts/light_browser.py --install`, then restart. It reads pages that need JavaScript with 40 to 110 MB instead of some 600, and up to three at once.
  Chromium still fills in forms, clicks, and reads whatever the light one can't.

Details and limits are in `docs/OPERATIONS.md`, under "The light browser".

---

# Hermes, part two

- **Reminds you before appointments**, 10 minutes ahead unless you change it. Until now nothing did.
- Mail for later ("email Raj tomorrow at 9 am saying ..."), a mail that comes back ("remind me of this mail tomorrow"), and standing rules ("always archive mail from Flipkart").
- Finds bills, parcels, tickets and files in your mail; shows a whole conversation; "give me my mail briefing".
- Sends files from the laptop, writes to several people or a group, and turns a mail into a task.

What to say is in `docs/EMAIL.md`.

---

# Hermes does your mail and calendar

Hermes could only list subjects, and mostly not even that. What was wrong, and is mended:

- **"No unread mail" when she couldn't look.** A Google project in "Testing" loses its sign-in every 7 days. The error was hidden. She now says so, and "connect google" opens the sign-in.
- **No Google, no Hermes.** Mail now also works with an app password (`python scripts/connect_mail.py`), which doesn't end weekly. Your calendar works on the laptop without any account.
- **"Cancel my meeting with Raj tomorrow" could clear the whole day,** without asking. She now takes out the one you name, and asks first.
- **Invented dates.** "Plan a meeting 2nd Feb 2027" now asks for the time, and never makes one up.
- **An ended sign-in could hold up the start,** because Hestia waited for a browser. She starts at once now.

New: open, summarise, answer, forward, file and find mail; save attachments; sign-in codes; leave newsletters; be told when somebody writes; write to a person by name;
next appointment, free or not, move and cancel by name, and "add this to my calendar" from a mail. Everything to say is in `docs/EMAIL.md`.

---

# Other AI apps can use Hestia

Until now Hestia used AI models. Now AI apps on your laptop (Claude, Claude Code, Cursor and others) can use her, over MCP. Start her, then run
`python scripts/hestia_mcp.py --setup claude` and reopen the app. Everything else is in `docs/MCP.md`.

- Six tools give access to everything that is open, for about 2,000 tokens.
- Her calculators and public facts are open. Everything of yours is closed until you say, for example, "let AI apps read my calendar" or "let AI apps calculate with my money".
- "Calculate with" is new: an app learns *yes* or *between 10,000 and 20,000*, never the number.
- Changes wait for your "approve request 3". An app can't approve itself.
- Every answer has a receipt, and `hestia_check` finds numbers that the AI got wrong.
- Hestia can also use servers that speak only the newest version of MCP.

---

# Hestia works for the model on the internet, and with it

Until now a question to a free model went out alone, and its answer came back unchecked. Hestia's own abilities took no part. Now they do:

| When | What Hestia does |
|---|---|
| Before | adds the date and how this kind of question is best answered (engineering, software, comparison, how-to), and the rules you taught her; for anything new she searches the web first |
| During | lends the model her calculators and public look-ups: steam tables, cycles, fatigue life, unit checks, circuits, share prices, papers, web search and more, up to three in one answer |
| After | works out every plain sum again and has mistakes corrected, removes formula marks so that it can be read aloud, and names the sites |
| A short question after it | "and for aluminium?" works, because the last public answer is sent along |
| No service answers | what she found goes to the model on your laptop |

An example: for "why does a turbine lose power when the condenser pressure rises from 0.1 to 0.3 bar" the model asks for both cycles, Hestia
calculates 39.4% and 36.2%, and the model explains these numbers and not guessed ones.

**What leaves the laptop:** your question and public facts. Only the 31 abilities in `TOOLS` (`core/aide.py`) can be asked for; none reads your mail,
files, money or memory, and none changes anything. Every result and the whole text pass the check for private words. "What did you send to the cloud"
shows all of it, word for word.

- Technical how-to questions such as "how do I calculate the area of a circle" go out now; before, the word "I" kept them on the laptop.
- An answer that needs a calculation takes two rounds, so it is a few seconds slower and uses two of your free requests.
- Sums with units between the numbers aren't checked, because the units may hide a factor.
- Also mended: on the 1st of a month the money dashboard said that it knew nothing about your money.
- Tried with a pretended model on the internet, and with the real calculators.

---

# Everyday requests that work

Your log of 28 to 31 December showed ordinary requests going to the wrong ability. They now have fixed rules, so the language model no longer guesses.
[docs/EVERY-DAY.md](docs/EVERY-DAY.md) is a one-page guide for using Hestia from morning to night.

| You said | It went to | Now |
|---|---|---|
| close calculator, close the app | the state of your devices | the window closes; unsaved work is asked about |
| give me recommendation for the right movie | making a film | a recommendation |
| what is the stock price of TCS today | a forecast | the price and today's change |
| what is the news in Mumbai (17 to 25 seconds) | a web search and the model | headlines straight from a feed |
| pause the music | pausing a habit | the music pauses |
| wake me up at 6:30 | 6:30 in the evening | 6:30 in the morning |

- **New:** volume, mute, brightness, play, pause and skip, closing and minimising windows, screenshots, lock and sleep, battery, opening folders, empty
  Office files, plain sums, share prices, headlines, "play ...", and a to-do list that needs no Todoist.
- **Talk in the room:** after an answer she took everything she heard for an order. Now it has to sound like a request, answer her question, or begin
  with "Hestia".
- **Wrong guesses:** the model's choice counts only when something in your words speaks for it. Otherwise it is ordinary conversation.
- **Briefings** are spoken at 07:30 and 21:30. Change or empty the times under `briefings:` in the config.

**Two faults from the last updates are mended.** The free services on the internet were never used, because the check for private words couldn't read
what Hestia knows and so let nothing out. The names of your contacts didn't reach the speech recognition either, for the same reason.

Tried here without Windows, Ollama, a microphone or the internet: sound, windows, brightness, prices, news and playing were tested with stand-ins.

---

# She hears you properly

One fault threw correct requests away: "Open WhatsApp", "Open Notepad" and "Hestia, open WhatsApp" were understood and then deleted, because they
looked like Hestia's own hint to the speech model. That is mended, with the other things that made her mishear:

| Before | Now |
|---|---|
| The first sound of a sentence was cut off | the third of a second before you were noticed is kept |
| A request ended ten seconds after she began to wait | the ten seconds begin when you begin to speak |
| Every sentence went through the noise filter, after the browser had already cleaned it | the plain sound is read first; the filter is only for a second try |
| Accented or short English could be written as Hindi | when it could be either, both are read and the surer one counts |
| Seven app names were expected | also your people, contacts, devices and taught words, in English and Hindi |
| A guess counted like a clear sentence | an unsure reading is tried again; "Thank you" out of silence is dropped |
| A soft voice stayed soft | the loudness is evened out |

A name that sounds the same is spelt your way ("Preeya" becomes "Priya"). A different name is never changed: "Rohit" doesn't become "Mohit".

| Say | You get |
|---|---|
| when you hear notion bad, I mean Notepad | she puts it right from now on |
| what words do you correct | the list |
| stop correcting Notepad | it is forgotten |

## Find the best model for your voice

Stop Hestia, leave Ollama running, and run `python scripts/hearing_check.py`. You read up to twelve sentences; each speech model listens to the same
recordings, and you see the wrong words and the seconds. `--apply` changes the model only when another is clearly better and quick enough, `--undo`
goes back, `--delete` removes the recordings. They never leave the laptop.

## Limits

- A clear sentence takes as long as before. An unsure one, or one that could be English or Hindi, takes one or two more readings.
- Tried with a pretended speech model, not with a real one or your microphone.

---

# Free AI from the internet, without your information

Questions about the world can now be answered by large free models: Groq first, then Google Gemini, then OpenRouter. When one reaches its limit or
fails, it rests for ten minutes and the next one answers. When none is left, the model on your laptop answers as before.

## Do this once

1. Get free keys at https://console.groq.com/keys, https://aistudio.google.com/apikey and https://openrouter.ai/settings/keys.
2. Run `python scripts/api_keys.py setup`, or write them into `.env` as `GROQ_API_KEY`, `GEMINI_API_KEY` and `OPENROUTER_API_KEY`.
3. Restart Hestia. Without keys nothing changes.

## What goes out, and what doesn't

- Understanding your request, your data, your devices and every module's work stay on the laptop.
- Only a question that stands on its own goes out ("why do bearings fail"), without your name, memory or earlier talk.
- It stays when it says "I" or "my", names a relative, touches money, health or a password, holds an address, number or file name, or holds a
  name, place or fact that Hestia knows about you. When in doubt, it stays. When she can't read what she knows, nothing goes out.
- "Ask the cloud ..." with something of yours in it shows you the exact text and waits for a yes.
- The same check now guards pictures, voices, songs, stories and quick translation from the internet.

| Say | You get |
|---|---|
| what did you send to the cloud | every text that went to a language model, word for word |
| switch the cloud off | nothing goes to these services any more, until you switch it on |

## Limits

- A name that you never told Hestia can't be recognised. "Why is Ravi late" would go out if she doesn't know Ravi.
- The services see your internet address. Google may use what free users send to improve its products.
- Web searches, weather, mail and Telegram work as before; this check is not for them.
- Not tried with real keys.

---

# Twenty regular jobs, each in its own module

The twenty agents from Nelson Lee's article (idea and list by Alex Prompter) are now abilities of the module whose subject they are. You still only
call Hestia. The prompts were not copied: what can be calculated is calculated, and the language model only words or judges the rest.

| Module | Job | Say |
|---|---|---|
| Hestia | Chief of staff | what needs my decision today |
| Hestia | Quality controller | check the finished work report.docx against data.pdf |
| Hestia | Agent coach | what should you learn from my corrections, then "adopt rule 1" |
| Hermes | Meeting strategist | brief me on today's external meetings |
| Hermes | Promise keeper | check my promise log; promise 3 is done |
| Pluto | Finance chief | 13 week cash forecast from statement.csv; add an unpaid invoice to Asha: 45000 due 20 January |
| Prometheus | Lead researcher | find leads for vibration sensors sold to pump makers |
| Prometheus | Competitor watcher | watch the competitor NAME: address; what changed at my competitors |
| Prometheus | Research analyst | weigh the evidence: do heat pumps pay off in a mild climate |
| Ares | Red team | break my plan: ... |
| Ares | Decision journal | log a decision: chose A over B because C, expect D by 1 June, 70% sure, type career; look back at my decisions; how good is my judgement |
| Ares | Deal coach | deal with NAME: 4 lakh, contact ..., problem: ...; which deals are going cold |
| Athena | Contract reader | review the contract lease.pdf, I am the tenant |
| Artemis | Career agent | my resume is resume.pdf; which skill should I prove next to become a design engineer in Pune |
| Metis | Customer listener | analyse the customer feedback in reviews.csv |
| Metis | Process writer | write a procedure for the weekly report: I open ..., then ... |
| Orpheus | Content studio | make a week of posts from idea.m4a |
| Hephaestus | App builder | build a tested tool that ..., then "build the tool NAME" and "use the tool NAME: ..." |
| Hephaestus | Data analyst | what moved in sales.csv |
| Mnemosyne | Private tutor | start an evening course in CFD, project: ...; today's lesson; course answer: ... |

"Show my routines" lists them with their times. All are off. "Turn on the routine cash forecast at 7:30" asks first, and then it runs by itself while Hestia runs.
Nothing is sent, paid, published or deleted by any of them.

## What changed in what you had

- "Log a decision" without details now also asks what you turned down, by when, and how sure you are. "Log decision ..." works as before.
- A workflow may keep to days of the month: `when: {at: "09:00", dates: [1]}`.
- Rules you adopt go into the prompt when you talk with Hestia.
- "Analyse ... in FILE" goes to Metis instead of Hephaestus when it names customers, feedback, reviews, complaints or tickets.

## Limits

- Tried with pretended mail, web pages and model answers only. Not tried with your Gmail, the live internet, Ollama, a real recording or Windows.
- Mail is read as previews, so a promise or question further down a long mail is missed.
- There is no CRM and no Gmail draft folder behind it: you type deals in, and drafts are shown for you to copy.
- Contract clauses, skills in adverts and complaints are found by wording. Unusual wording is missed. It is no legal or financial advice.
- Plan attack, tested tools, the course and the posts need Ollama. On Windows, tested tools also need Docker Desktop.

---

# The website, redrawn

- The painted scenes, painted portraits, gold and glow are gone. The pages use the flat Greek prints that were already in the project, and their colours.
- The home page opens with the date, a field to ask, and what is coming up from your own data. Click a line to open it.
- The 22 gods stand in four groups (study, planning, tools, life). Each has a mark in the colour and shape it has on the big screen.
- New typefaces, stored on your computer: Eczar for headings and Mukta for text. Both have Hindi letters.
- Light and dark are now one setting for all pages. Buttons say what they do instead of showing emoji.
- If an installed app or a browser still shows the old look, reload the page once or twice.

---

# Faster, a real voice, and the big screen

## Do this once

    pip install -r requirements.txt
    python scripts/fast_mode.py            # only measures what you have
    python scripts/fast_mode.py --apply    # gets the faster parts, compares, changes what helps
    python scripts/fast_mode.py --undo     # puts your settings back

Start Ollama first and have about 5 GB free. Then restart Hestia and open `/screen` on her page, for example http://127.0.0.1:5000/screen
(the port is the one of your chat page).

## What is new

| Part | What it does |
|---|---|
| Language model | `qwen3.5:4b` replaces yours only when it is clearly faster on your laptop and understands about as many of twelve test requests. It stays loaded, so no answer waits for it |
| End of a sentence | She judges by the sound whether you have finished, from a fifth of a second of silence on. Half a sentence ("remind me to ...") gets more time |
| Voice | Kokoro speaks English and Hindi without the internet. It starts with the first part of a sentence. If your processor is too slow for it, she keeps the old voice and says so |
| "On it" | Said when nothing came within 0.9 seconds, once |
| Hinglish | Whisper listens for English and Hindi only, and Hindi is written in Latin letters, which the rest of Hestia understands |
| Big screen | `/screen`: a turning figure of characters, with its own shape and colour for each of the 22 gods. Whoever works appears with the name of the work around it. Your reminders, habits, money, body and laptop stand at the sides. Key `f` fills the screen; `/screen?listen` starts listening |
| Money aloud | "1,000 rupees", not "rupees 1,000.00". Stars, links and file paths aren't read out any more |

## Limits

- The speeds were measured on a small server, not on your laptop. `fast_mode.py` tells you yours.
- Not tried: a real microphone and loudspeaker, Windows, the real `qwen3.5:4b`, and recognising spoken Hindi. The letters-to-Hinglish step was tried on written sentences.
- The small speech model for two languages hears English slightly less well than `small.en`. For English only, set `stt.model_size: "small.en"` and `stt.language: "en"`.
- A figure costs the processor a little while it moves. Close the page when you need all of it.

---

# Repairs after the audit

The audit of over a million requests listed 53 problems. This version repairs them, except for what is under Limits.
Back up your old folder first, extract this one next to it, and copy your own config and `data` over.

## Do this once

    pip uninstall webrtcvad
    pip install -r requirements.txt

- **Telegram:** the bot starts only when your own chat id is in `telegram.allowed_chat_ids`. The number 123456789 from the example no longer counts.
- **Data folder:** Hestia now always uses the `data` folder next to `main.py`. If you used to start her from another folder, move the `data` folder you find there.
- **Prompt mode:** `nlu.prompt_mode` is now `retrieval` unless your config says otherwise. If yours says `legacy`, remove the line: that prompt is too long for a small model.

## What behaves differently

| Before | Now |
|---|---|
| "Don't log 500 for lunch" logged it | Nothing is done, and she says so. The same for "what if I said", "my friend told me to" and "if it rains" |
| Many reminder times were wrong without a word | Half past, quarter to, "in an hour and a half", 05/01 as 5 January, "kal subah 7 baje". A time that is over is named as such |
| "I took 20 paracetamol" could go to small talk | First aid and the emergency numbers at once, without the language model |
| Guests could ask for your money, notes and mail | Guests get the house, the time, the weather and first aid |
| "Undo that" could undo something older | It undoes the last thing, additions too. If that can't be put back, it says so and stops |
| No corrections | "No, it was 300", "delete my last expense" |
| A yes on the phone confirmed a question asked on the laptop | Only the place that was asked can answer |
| "Yaar, facts about Bhutan thanks" needed the language model | Courtesies, slips of the keyboard and everyday Hinglish are understood without it |
| "50 for tea and 200 for lunch" was one expense | Two |
| Net worth left out savings and loans | Counted. Holdings without a quantity are named |
| Long calculations blocked the conversation | After 8 seconds they go on, and the result comes to the Hestia inbox |
| Offline, a module said "something went wrong" | It says that the internet or the language model can't be reached |

## Limits

- Not tried on Windows, a phone, a TV or an Echo, nor with Gmail or a real language model. A stand-in answered for the model.
- chromadb, lightgbm and orjson have known weaknesses without a repaired release. Don't open files or models for them that you didn't make.
- Parts of the code still repeat each other. Only times, money and text in pictures now have one shared place.
- Without the language model, about one misspelt request in six is still not understood. She then asks or says so.

---

# Steps 5 to 9, and repairs to steps 0 to 4

Extract to a new folder and copy your own config and data over. Back up the old data first. Existing job queues are upgraded when Hestia starts.

## What to say

| Say | You get |
|---|---|
| run the pv project on "C:\lab\readings.csv" called Reflector test and draft to guide@example.com | Workbook with live formulas and a chart, report, slides, PDFs and an email draft. Nothing is sent |
| in the pv project exclude session S2 and make the deck eight slides | A new revision; what didn't change is reused, old revisions stay |
| plan my study week for gate with 10 hours | Sessions in your free time, weak topics repeated. Needs "syllabus for gate: topic; topic" once |
| sort out my deadlines: thesis 6 hours by friday; assignment 2 hours by tomorrow | What fits and what is short |
| turn the receipt "C:\photos\bill.jpg" into an expense | What it says, then an offer to log it. The same receipt isn't logged twice |
| check my trip to Pune from 10 to 12 January under 15000 | Clashes, deadlines and budget. Nothing is booked |
| weekly meals and shopping within 1500 rupees | Allergy and budget check, then an offer to plan |
| pause the tv, set the tv volume to 20, open netflix on the tv, press home on the tv | Control through Home Assistant |
| show the hardware checklist | 15 things to try on your devices |

The study, deadline, receipt, trip and meal requests change nothing until you say "approve plan" and its number.

The PV file needs the columns `setup`, `tilt_deg`, `Pm_W` and `G_W_m2`. `session`, `time` and `fault` are optional. A setup with "bare" or "reference" in its name is the baseline.

## Try on Windows

From the hestia_files folder:

    python -m tools.check_windows            only looks
    python -m tools.check_windows --change   also makes seven small changes and undoes each

The report is saved in data\tethys\reports.

For the TV, set up Home Assistant as in docs/DEVICES.md and add "Android TV Remote" and "Sony Bravia TV" there.

## Repaired

- A plan interrupted by a crash forgot its finished steps and could repeat a change.
- After the laptop slept, two workers could finish the same background job.
- Replies such as "I couldn't save that" counted as done inside a plan.
- "Press home on the TV" acted on the laptop's screen.
- The home overview question failed as soon as a hub was connected.
- After a change Windows accepted but didn't make, Tethys said "Done".
- Three backtester tests failed because of a stand-in in the test suite. The backtester itself was fine.
- The workbook commands had no examples for the language model.

## Limits

- Tested on Linux with LibreOffice 24.2 and PowerShell 7. Windows commands themselves were pretended; only the checks ran for real.
- The PV report cites no literature. Its 95 % ranges treat readings as independent.
- 23 Windows operations can't be read back. Hestia then says what to look at.
- Study hours, travel fares and shop prices are never guessed.
- FEATURES.md lists what the plan asked for and isn't built.
