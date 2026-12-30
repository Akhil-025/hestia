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
