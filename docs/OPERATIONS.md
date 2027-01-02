# Operating Hestia

Everything here is about keeping an installation healthy and keeping the code safe to change. Nothing in it changes what Hestia does for you.

## Undo, the Hestia inbox, focus mode, daily score

- "undo that" puts back what the last destructive action (delete a note or all notes, forget a fact, remove a habit, goal, bill,
  face data...) removed, for 30 minutes (`undo.window_minutes`); "what can I undo" lists them. Only the removed rows
  come back; anything written since is kept.
- "what needs my attention": reminders, bills, streaks at risk, reviews due, changed pages and held alerts, from
  every module. "mark everything as seen" clears it. Stored in `data/inbox.db`.
- "focus mode for 2 hours" / "deep work mode": alerts are held (reminders still come through unless
  `focus.allow_reminders: false`).
- "what's my score today": habits, water and spending for today, with the parts shown.

## The team (Hecate)

Hecate leads several modules when one isn't enough. You don't need to call her; these requests go to the team by themselves:

| You say | Who works on it |
|---|---|
| "Teach me thermodynamics" ("as a beginner") | Mnemosyne, Athena, Iris, Orpheus, Metis |
| "Help me decide whether to buy a car" | Ares, Pluto, Chronos, Artemis, Mnemosyne, Prometheus |
| "Plan a trip to Goa in January under 20000 and check whether I can afford it" | Charon, Pluto, Chronos, Artemis, Mnemosyne |
| "Research solid state batteries and make a presentation about it" | Athena, Prometheus, Mnemosyne, then Orpheus |
| "I want to start a chai stall", "prepare me for my interview at Tata Motors", "tell me everything about graphene" | whoever can help |
| Three or more requests in one sentence | each module its part, at the same time |
| "Hecate: ..." or "use every module to ..." | planned for exactly this goal |

- **Lessons.** Answer with a letter or in your own words. "Explain it differently", "read it to me", "next", "stop the lesson", "continue the lesson", "my lessons". A wrong answer is explained from the mistake; if what it rests on is shaky, the lesson goes back there. What stayed unclear comes back at the end and in the next lesson on that subject.
- **Watching.** `/team` shows each task live: who does it, what it builds on, what came back, who stepped in. "Show how the team worked" says the same.
- **What it may do.** Look things up and make new files. Changes that the team thinks of itself wait for "approve plan". What you order yourself in one sentence is done, except sending and deleting, which ask.
- **Privacy.** A subject that mentions you, a relative ("my wife"), a bank or a doctor isn't looked up on the internet (a bare name isn't recognised as private), and answers that hold something about you are written by the model on this computer. `team.web: false` keeps every subject here.
- **Teaching her.** "That was helpful" or "that was not helpful"; "always include the weather for trips"; "leave out the news for decisions"; "who is good at what" shows what she learned. It is kept in `data/hecate/team.json`; delete the file to start afresh.
- **Stopping.** "Stop the team", or the emergency stop. After `team.max_seconds` she answers with what is there.

## The agent

- "figure out ..." or "agent: ..." gives it a goal. Unlike the team it asks one thing after another and decides anew after each answer, which suits open questions. It picks from every ability, asks one thing at a time, and answers.
  After 45 seconds it goes on in the background and tells you when it is done. "how is the agent doing" shows the steps so far.
- It only looks things up. Whatever would save, send, change or delete becomes a plan that waits for "approve plan 3f2a", whatever levels you
  have set under "what can you do without asking me". Text it reads, such as an email, can't make it act.
- Every figure in its answer must come from a module's reply. If the model makes one up, you get the replies themselves instead.
- `agent.model` can name a larger model than the rest of Hestia uses; that helps most. `agent.web: true` lets it search the web without asking.
- Which abilities helped is kept in `data/hecate/toolbox.json`; delete it to start afresh. Turn the agent off with `agent.enabled: false`.

## Deeper abilities that need data

| Ability | Needs |
|---|---|
| "what drives my mood", "what has changed lately" | 20 days of daily entries. Spending is only used with `oracle.use_spending: true` |
| Self-experiments | At least four pairs of days with the measure logged; 20 days is a good length |
| "how ready am I", "am I training too much" | A week of sleep, a month of workouts |
| "show my cash flow" | Your savings, income, bills and some logged spending |
| "what on my watchlist would I like" | Four rated films, and `OMDB_API_KEY` in `.env` for genres and directors |
| "when will my disk be full" | About a week; free space is noted in the background |
| "simulate automation", "how long does the bedroom take to cool" | A day, or several days, of history in Aeolus |
| Rhymes and exact stresses | `pip install pronouncing` |
| Topology optimisation | `pip install scipy` |

## Underneath

What runs in the background, and how to keep it in check. Everything here works without setting anything up, unless it says otherwise.

| What | How |
|---|---|
| Emergency stop | "Emergency stop", or the red button on `/work`. Jobs are cancelled and nothing changes until "resume Hestia", also after a restart. Medicine and movement reminders go on |
| Rules | `policy.rules` in the config: who may do what, and when. A mistake in them means nothing is changed until it is repaired |
| The log | "Show me the audit log". Every change is a line that builds on the one before, so a changed or missing line is noticed (`data/ledger/`) |
| Jobs | They go on after a restart without repeating finished steps, and wait while the computer is busy or on a low battery (`resources`) |
| Workflows | Files in `workflows/`, made on `/work`. A workflow that changes something runs only after you approve it, and editing takes the approval away |
| Routines | Twenty regular jobs in eleven modules; "show my routines" lists them. Switching one on writes a workflow that you approve with the same yes |
| Passwords and keys | `python scripts/vault.py put NAME`, then write `vault:NAME` in the config instead of the value |
| Encrypted backups | "Make an encrypted backup", or `backup.encrypted: true`. Write down `python scripts/backup.py phrase`; without it nobody can open them |
| Models | `models` in the config: a small and a large local one, and one on the internet with a monthly limit. It is off, and private text is never sent to it |
| Another computer's models | Run `python companion/hestia_companion.py allow models` there, let Ollama listen on your home network (`OLLAMA_HOST=0.0.0.0`), and name the computer in `devices.compute` |
| AI apps that use Hestia | `mcp_server` in the config, `scripts/hestia_mcp.py`, and [MCP.md](MCP.md) |
| Tools of other programs | `mcp.servers` in the config, for programs that speak the Model Context Protocol |
| Code in the sandbox | On Linux it works as it is. On Windows install Docker Desktop, once `docker pull python:3.12-slim`, or set `sandbox.allow_weak: true` for code you trust |
| Other languages | `stt.model_size: small` and `stt.language: hi` (or `mr`, or `auto`). Captions on `/live` have their own choice |
| Measurements | `/api/metrics` for Prometheus; `telemetry.enabled` for OpenTelemetry |
| Is it still as good? | `python scripts/benchmark.py --save` once, then without `--save` after a change; `--model` also tests the language model |

What the newer abilities need:

| Ability | Needs |
|---|---|
| Transcribing meetings and videos | `faster-whisper`; the model is downloaded at first use. `ffmpeg` for unusual formats |
| Drawings, handwriting, video pictures, camera, screen | The vision model in Ollama. Printed text and tables with lines also work with Tesseract alone |
| Buttons in Windows programs | `pip install pywinauto` |
| Solar, battery and climate plans | `aeolus.location`, `aeolus.solar: {kwp: 3, tilt: 18, facing: 180}`, `aeolus.battery: {kwh: 5, kw: 2.5}`, `aeolus.time_tariff: [{from: "18:00", to: "23:00", price: 12}]` |
| Which machine used what | A meter that reports the watts of the whole house at least once a minute |
| Papers, references, journals, vulnerabilities | The internet. Only the search words, or package names and versions, are sent |
| Seeing another computer's screen | `python companion/hestia_companion.py allow screen` there; the person at it is asked each time |
| One clipboard on all computers | `python companion/hestia_companion.py allow clipboard_sync` on each. What looks like a password stays where it is |

In these commands use the place where you saved the companion on that computer. It has changed: download it again from the Devices page on your other computers; it keeps its connection.

## Every device

New here? [DEVICES.md](DEVICES.md) connects the laptop, phone, iPad, TV and other computers step by step.

The hub is the computer Hestia runs on. `core/devices.py` keeps the devices and what they hand in under `data/devices/`; `core/device_web.py`
decides what each key opens; `core/device_links.py` passes readings on (location to Mnemosyne, health to Apollo, photos to Iris).

**Keys.** `owner` (your browsers) opens everything. `tv` opens only the TV page. `sync` (companion, automations) only hands things in and
fetches its own errands; `ask` can also put questions, and so can read your data through the answers. Only hashes are stored. Without a screen:
`python scripts/devices.py add | add --for companion | tv CODE | list | remove NAME`.

**Reaching the hub**

| Way | Set | Good for |
|---|---|---|
| Home Wi-Fi | `webui.host: "0.0.0.0"`; allow port 5000 for *private* networks when the firewall asks | Trying it out, a TV. Traffic isn't encrypted, and there are no notifications and no microphone |
| Tailscale | `tailscale serve --bg 5000`, then `devices.address: https://NAME.ts.net` | Everything, from anywhere. `webui.host` can stay `127.0.0.1` |

A TV that can't run Tailscale uses the home Wi-Fi address. Never forward the port on your router.

**What each system allows**

| | Use Hestia | Notifications | Hands in by itself | You can control it |
|---|---|---|---|---|
| Windows, macOS, Linux | yes | yes | battery, storage, file names (companion) | files, links, clipboard, sound, lock; sleep and shut-down once allowed there |
| Android | yes | yes | with Hestia's app: battery, storage, steps, screen time, sleep and heart (Health Connect), place | links, messages, ring, volume, speech; Termux adds the clipboard |
| iPhone, iPad | yes | from iOS 16.4, after *Add to Home Screen* | what a Shortcuts automation sends | no |
| TV | TV page | with `devices.tv_alerts` | no | what it shows |

On iPhone and iPad, add Hestia to the Home Screen first and type the code inside that app: it doesn't share its sign-in with Safari.

**The companion** (`companion/hestia_companion.py`) opens no port and keeps its own list of what is allowed, whatever the hub asks.
`folders PATH ...` sets what can be searched, `allow shutdown` and `deny lock` change the list, `leave` disconnects. Files that look like
keys or passwords are never listed or sent. Received files go to `Downloads/Hestia`. An errand that isn't picked up within two minutes is dropped.
Its log is `~/.hestia-companion/companion.log`.

**Automations** send `POST /api/device/report` with `Authorization: Bearer KEY` and JSON: `battery`, `charging`, `steps`, `sleep_hours`, `weight_kg`,
`workout_minutes`, `water_ml`, `heart_rate`, `location {lat, lon}` and optionally `day` (YYYY-MM-DD). Health figures are totals for that day; sending the day
again corrects them. `POST /api/device/file?name=x.jpg` with the file as the body adds a photo to Iris or a file to the shelf, and `POST /api/device/ask` with `text` answers in plain text.

**"Hey Hestia" on a phone** (`core/wake_phrase.py`, `core/phone_actions.py`)

- *What is sent.* The phone notices when somebody starts to speak and sends the first 1.7 seconds to your hub, which looks for the words and answers yes or no. Without
  them the sound is dropped and nothing is stored or logged. Only after a yes does the rest of the sentence go. Nothing goes to Google or Apple, except when the hub has no
  speech recognition and the web page uses the browser's, and what an iPhone's own dictation does.
- *In the page.* It works while the page is in front, because browsers take the microphone away otherwise. It needs https. `/?listen` starts it at once.
- *The Android app* needs Android 8. After a restart, tap its notification once: Android gives no app the microphone before that. Some makers (Xiaomi, Oppo, Vivo, Samsung) also need
  "autostart" or "unrestricted battery" in the app's settings. It listens all the time, so expect it to use battery. *Use the assistant button for Hestia* makes holding the power or home button start a request.
  `companion/android/build.sh` builds it again; keep `signing.jks`, since Android only updates an app signed with the same key, and don't publish it.
- *Refused permissions.* From Android 15 on, an app from outside the Play Store can't be given "Display over other apps" or texts until you open its page in the phone's settings, tap the three dots and
  choose "Allow restricted settings" (the dots appear after the first refusal). Without texts, the app opens the message for you to send. On OnePlus, Oppo and Realme also turn on
  "Allow background activity" and "Allow auto launch" under the app's Battery usage.
- *Phone numbers.* The app uses the phone's contacts. For the page and for iPhones, say "Priya's number is 98765 43210", or share your contacts as a .vcf file to the shelf.
- *Changing the computer from a phone.* Tethys refuses that by default. To allow it for one phone, open Devices **on the hub itself** and press *Trust like this computer*. Hestia still asks before each change,
  but anybody who holds that phone, or speaks near it, can then answer.
- *It doesn't wake.* Speak the words and the request without a long pause, and check that `stt` works on the hub: the headphones button in Chat should understand you.

**Notifications** go out when Hestia speaks up by itself, not while you have it open somewhere (unless urgent) and not during do-not-disturb. They are
encrypted for the one browser; Apple's, Google's, Mozilla's or Microsoft's service only passes them on. If you also use Telegram, mute one of the two on the Devices page.

**Around the clock.** `python scripts/always_on.py install` runs `main.py --headless` with Task Scheduler, launchd or systemd; add `--voice` to keep
"Hey Hestia" on that computer. `devices.keep_awake: true` stops it from falling asleep by itself, but a closed lid still does: change that in the power settings,
or use a small computer that stays on. `requirements-hub.txt` is the light set for a Raspberry Pi or Docker; without PyTorch, Athena (documents) stays off. The
language model may run on another computer: `ollama.host`.

**Trouble**

| You see | Do |
|---|---|
| The phone can't open the address | Same Wi-Fi? `webui.host` set and Hestia restarted? Firewall? `python scripts/always_on.py status` |
| "Browsers allow notifications only over https" | Use the Tailscale address, and connect again there: a key belongs to one address |
| A new phone isn't told anything | Devices, *Turn on notifications*, and the phone's own settings for Hestia |
| "Hestia no longer knows this computer" | It was removed; make a new code and `join` again |

**Amazon Echo** (`core/alexa.py`; set-up in [DEVICES.md](DEVICES.md#part-10-amazon-echo-alexa)). With `alexa.enabled`, a server of its own listens on `127.0.0.1:5055` for your tunnel. It has one
address, `POST /`, and accepts only requests that carry Amazon's signature, are at most 150 seconds old and name your `alexa.skill_id`; everything else gets an empty 400 and is counted. Requests run as user
`alexa`: `alexa.keep_private` lists modules or intents that stay silent there, `alexa.allow` opens abilities of Hestia herself, and the orchestrator asks that list before every call, also when several modules work together. "is alexa connected" shows the state.

## Changing the laptop (Tethys)

- Looking runs at once. A change is shown with its PowerShell and waits for "yes" (two minutes). One that can destroy
  data (formatting, deleting a partition, turning protection off) needs a phrase typed exactly.
- Hestia never runs as administrator. When a change needs those rights, Windows shows its own permission prompt.
  Run Hestia from your own account; if you give another account's password at that prompt, personal settings
  changed in that step belong to the other account.
- Passwords and BitLocker keys are typed or shown in a Windows console, never in the chat or the history.
- "show my laptop changes", "show laptop change 12", "undo the last laptop change", "undo laptop change 12". This undo has
  no time limit and is separate from "undo that". Hestia says before each change if it can't be undone.
- "take a laptop snapshot called clean" records settings, drivers, services, programs, accounts and more; "what changed on my
  laptop", "check for unauthorized changes", "restore laptop snapshot clean" (takes back Tethys's own changes only) and
  "make a laptop report" use it. A snapshot is not a backup of your files. For big changes also say "create a
  restore point".
- "run powershell: ..." or "run powershell as admin: ..." runs a command you write, after showing it. "save laptop script
  tidy: ...", "run laptop script tidy", "schedule laptop script tidy every day at 2:30 am", "save laptop routine evening: enable
  dark mode; clear the dns cache".
- A change that takes over 20 seconds goes on in the background, and an alert gives the result. Don't close Hestia meanwhile.
- Everything is kept in `data/tethys/`. Telegram and other devices can only look, unless `tethys.allow_remote_changes` is true.
  Turn the module off with `tethys.enabled: false`.

## Work on the screen

Try it once after an update: `python -m modules.tethys.hands.check` (with `--model` also the language model). It opens the calculator, types a sum and says what works.

- **How to ask.** As you talk to Hestia anyway: "open notepad, type hello and press ctrl s". It counts as work on the screen when you name steps there, or a program and something to do in it. Everything else goes to its module as before.
- **She asks the others.** "Put my agenda for tomorrow in Word" goes to Chronos first, "type my shopping list" to Demeter, and so on through every module, by way of Hecate. During a job they only look things up; nothing is changed there. "Write a letter to ..." is written by the language model on this computer.
- **What she sees.** The names of the buttons, boxes and texts in one window, from the same Windows interface that screen readers use. No picture is taken. Programs that don't name their controls (some games and old CAD tools) can only be used with keys and typing.
- **Who works out the steps.** Nobody, when you name them. For the rest, the model in Ollama. A small one manages short jobs; for longer ones say "use the cloud for screen work" (free models with your key, see `docs/API_KEYS.md`). They get your request and the names in the window, without passwords, codes and card numbers, and without what your modules answered.
- **What she asks first.** Buttons that send, post, buy, delete, install, allow or sign out; Enter where that sends or runs something; "OK" under a question about such a thing; closing windows; websites and data you didn't mention. A yes counts for that one step in that one window.
- **What she never does.** Touch windows for passwords, banks, payments or Windows security, type into password fields, or type something that looks like a card number or key.
- **How to stop her.** Esc twice, move the mouse, or "hands off" from any device. Starting works only at the computer itself, unless `tethys.allow_remote_changes` is true.
- **On your other devices.** "Open notepad and type hello **on my desktop**", "**on my phone**, open WhatsApp and tap Asha". Said to the phone itself, it is about the phone. What each device needs first is in `docs/DEVICES.md`, Part 11. A routine is done on the device where she learned it.
- **From the phone to the laptop.** "On my laptop, open ..." works from a phone that you marked as trusted on the Devices page, or for all with `tethys.allow_remote_changes`.
- **Routines.** "Remember those steps as morning setup" keeps what she just did. "Learn my standup: open teams, click Calendar" writes it down. After that, "standup" is enough. They run without a model and stop when a button is gone.
- "What did you do on my screen" lists the last jobs. Settings are under `tethys.hands`.

On Windows there are two ways of reading a window, and the second (PowerShell) takes over by itself when the first fails. On Linux it needs X11 and `sudo apt install xdotool x11-utils python3-gi gir1.2-atspi-2.0 at-spi2-core`.

**Voices.** `speaker_id` now uses a small neural network that ships with Hestia. A voice you taught before still works with the older measure; run `python main.py --enroll-voice NAME` again for the better one.

## The house (Aeolus)

Setup, once:

1. Install Home Assistant (free) on a Raspberry Pi, a small PC or a virtual machine, and add your devices there. It also
   connects Matter, Thread, Zigbee, Z-Wave, Bluetooth and MQTT devices, and shares them with Google Home, Apple Home and Alexa.
2. In Home Assistant open your profile, Security, "Long-lived access tokens", create one and put it in `.env` as
   `HOME_ASSISTANT_TOKEN`. Never type it in the chat.
3. Set `aeolus.homes.home.url` in `config/laptop_config.yaml`, such as `http://homeassistant.local:8123`, and restart Hestia. Set
   `aeolus.my_name` to your name in Home Assistant for "when I leave".
4. Say "is home assistant connected", then "list my smart home devices".

Good to know:

- Unlocking, opening a garage or gate and disarming the alarm always ask first, and no automation may do them. An alarm code
  belongs in Home Assistant, never in the chat.
- Automations are checked every `aeolus.poll_seconds` and only while Hestia runs. Put one that must never be missed (a leak, a
  heater) in Home Assistant itself. An automation that runs 30 times in an hour is paused and you are told.
- "let Riya control lights with telegram 123456789" limits that Telegram chat to lights. The number must also be in
  `telegram.allowed_chat_ids`. A chat you never limited can control everything, but still has to say yes for locks. The bot starts only when at least one chat id is given.
- Electricity and water need a meter or smart plugs that count. History starts on the day Aeolus is connected; habits need about
  a week and unusual use about two. For slab prices set `aeolus.tariff`.
- The `/home` page of the web UI shows rooms, people, electricity, air and automations, with buttons.
- A second property is a second entry under `aeolus.homes` with its own `url` and `token_env`; say "switch to the home farmhouse".
- Everything is kept in `data/aeolus/`. Turn the module off with `aeolus.enabled: false`.

## Your safety (Soteria)

Open the Soteria page or say "check the security of my laptop". Looking changes nothing. A change is listed first, made after your
yes, written down and can be undone. It is made only from the computer Hestia runs on, or from a device you marked as trusted, so a
lost phone can't switch your protection off (`soteria.allow_remote_changes`).

**This computer.** "Secure my laptop" lists the changes with their side effects; "to the maximum" adds the strict ones, such as
memory integrity and protected folders, which can slow games or stop unknown programs from saving. Leave something out with
"except". Windows asks for administrator rights once. Disk encryption, Secure Boot, Tamper Protection and the BIOS are yours to
switch on; the page says where.

**The fortress.** "Raise the shields" does the most important things after one yes: safe settings, the bubble, the five guards and the
watch over the network. "Which layers of protection do I have" lists every layer and the sentence that raises it; the Soteria page shows the same.

**The bubble** is a wall of firewall rules around this computer, in four levels:

| Say | What it does | How long |
|---|---|---|
| "raise the bubble" | Nobody gets in except your own home devices, and only to Hestia. File sharing and remote control are shut towards the internet | until you open it |
| "kill switch" | Nothing leaves except through the VPN tunnel. Connect the tunnel first ("open the tunnel") | 5 minutes on trial, then "keep the kill switch" |
| "lockdown" (or "ADX", "Kyln") | Everything is shut; only the programs on a short list, such as your browser and Hestia, get out. Allow another with its path in quotes: `allow "C:\Games\game.exe" through` | 5 minutes on trial, then "keep the lockdown" |
| "isolation" (or "phantom zone") | No traffic at all, for when you think somebody is inside. Hestia works on this computer only | the time you say, else 30 minutes |

- "Open the bubble" restores the firewall exactly as it was. Windows itself takes a trial back when its time is over, also if Hestia has crashed.
- Stuck without Hestia? On Windows: Windows Security, Firewall & network protection, Restore firewalls to default. On Linux: `sudo nft delete table inet hestia_bubble`. A Mac has no bubble yet.
- Another firewall, such as the one in Norton or McAfee, switches the Windows firewall's rules off. Then the bubble has no effect.

**The guards.** "Post the guards" starts them; "stand down the guards" removes every trace of them.

- *False doors*: ten ports only an attacker would try. Whoever knocks is reported with address and name.
- *False papers*: four hidden files such as "! passwords old.xlsx" in Documents, Desktop and Pictures. If one changes, something is encrypting your files: the program that was writing most is frozen and you are asked. "Let the frozen program go on", or "end the frozen program". Leave those files alone yourself.
- *The seal*: administrators, root certificates, proxy, hosts file and name servers are compared every 15 minutes. It also reports a remote control program such as AnyDesk.
- *Camera and microphone*: each program that uses them for the first time. *USB sticks*: scanned when plugged in.

**The safe box.** "Set up a safe box" keeps encrypted copies of Documents, Desktop and Pictures on another disk or in a cloud folder, once
a day, 30 versions back. Run `python scripts/backup.py phrase` in Hestia's folder and write the phrase on paper; she never says it in a chat. Without it nobody opens the box, and on a new computer it is all you
need. "Restore thesis from my safe box" puts files into "Restored by Hestia" and overwrites nothing. If many files turn into noise at once, she warns and throws no old copy away for 45 days.

**You as the target.**

- "Watch me@example.com for leaks" asks XposedOrNot now and every day; your address goes there, so it asks first.
- "Check the passwords in passwords.csv" reads an export of your browser. Only the first five characters of a fingerprint of each password leave the computer. Shred the file afterwards. Never type a password into the chat; the page has a field for it that keeps nothing.
- "Is this a scam: ..." and the message. It counts known tricks (KYC, digital arrest, parcels, jobs, UPI PIN); a clean result is no proof.
- "Open a safe browser for sbi.co.in" starts your browser with an empty profile and without add-ons, deleted afterwards. "Open setup.exe in the sealed room" uses Windows Sandbox, which only Windows Pro has.
- "Run a full virus scan", "what is out of date", "what is my laptop talking to", "shred old.pdf". On an SSD, shredding can't promise that no trace stays; disk encryption can.

**Family rules.** "Protect the tablet for my children", "block social media on the tablet", "bedtime for the tablet 9:30 pm to 6:30 am",
"remove the family rules from the tablet". They work through the filter below, so only on your Wi-Fi, and they don't show which sites a child tried.

**The tunnel for foreign Wi-Fi.** Cloudflare WARP, free and without an account. "Set up a tunnel" says how. It encrypts, but doesn't change your country; for that, Proton VPN's free plan works with the kill switch too.

**Against McAfee, Bitdefender, Norton and Kaspersky.** Their usual parts are here: scans (by Defender), ransomware protection, firewall, web filter, scam check, VPN
with kill switch, leak watch, camera guard, safe browser, shredder, backup, update check, family rules. Not here: a virus engine of her own, a look inside
encrypted pages, a store for passwords (use Bitwarden, free), insurance and a hotline. Don't install one of them beside Defender just to have more: two virus scanners get in each other's way.

**What stays true.** Nothing is unbreakable. Somebody who has your unlocked laptop, your recovery phrase, or an administrator's rights gets past all of this,
and so does a call that talks you into paying. Lock the screen, install updates, and use two-step login on your e-mail.

**Other computers.** Join them with the companion, then run this there:

```bash
python companion/hestia_companion.py allow security
```

It fetches the list of checks (`core/shield.py`) once, at that moment; run it again after updating Hestia. The hub can only name a point on that list, never send a
command, and the person at that computer is asked before every change.

**Phone, tablet, TV, router.** Their makers let no program change these settings. The page lists where each one is and you tick it off.
In Hestia's Android app (1.2 or newer, now 1.3; install `companion/android/hestia.apk` over the old one), switch on "Let Hestia check this phone's security": it then measures the screen lock, the
update, apps with far-reaching rights and apps from outside a store, and can open the right settings page.

**The filter for ads, telemetry and malware sites**

1. Say "block ads on my Wi-Fi". It downloads the HaGeZi lists (about 510,000 names) and starts on port 53 of this computer.
2. In the router, reserve this computer's address and enter it as the DNS server for your devices. Leave the second DNS empty and switch off the router's IPv6 DNS. "How do I set up my router" names your addresses.
3. Switch the Wi-Fi of each device off and on. "What have you blocked today" shows whether they arrive.

- While this computer is off or asleep, those devices have no internet. To go back, set the router's DNS to automatic.
- Something doesn't work: "pause the ad blocker for 10 minutes". If that helps, look under "Most blocked" on the page and "unblock" the site.
- "The filter can't start": another program has port 53. On Windows that is usually Internet Connection Sharing (mobile hotspot, WSL, Docker).
- Questions go to Quad9, or Cloudflare when Quad9 doesn't answer, always encrypted. Kept for 90 days: numbers per day and device, and blocked names. Sites you visit aren't written down.
- It can't remove ads an app shows from its own servers (YouTube, Instagram, Hotstar). In a browser, uBlock Origin does.

**The home network.** "Who is on my Wi-Fi" lists devices; "scan my network" also tries 14 well-known doors on them. "Watch my network"
looks every ten minutes for new devices and a swapped router, every six hours whether this computer's protection still stands, and
daily for new programs that start by themselves. "Cut off the TV from the internet" works through the filter only; to throw a stranger out, change the Wi-Fi password.

**Your private network (VPN)**

1. Install [WireGuard](https://www.wireguard.com/install/) here and on the phone.
2. Say "set up my VPN", then forward the UDP port it names (51820) in the router to this computer.
3. Say "add my phone to the VPN" and scan the code on the Soteria page. Add "for everything" to send all traffic through your home on foreign Wi-Fi.

- That port is the one exception to never opening ports: WireGuard doesn't answer without a valid key, so it can't be seen from outside. Don't forward any other port to Hestia.
- If your provider shares one internet address among customers (CGNAT, common in India), nobody can call in. Ask for a public address, or use Tailscale as under "Every device" and enter this computer's Tailscale address as DNS server in its admin console; the filter then works everywhere.
- A lost device: "remove my phone from the VPN".

**Malware.** Defender does the scanning ("run a full Defender scan"). "Check for malware" looks at what starts by itself, how it is
signed and what Defender found; "is setup.exe safe" checks one file; "quarantine setup.exe" takes it away and can give it back.

Everything is in `data/soteria/`; `soteria.enabled: false` turns the module off. Undo its changes first if you want them gone.

## The web (Prometheus)

Everything on the web is Prometheus's; Hephaestus is left with engineering and technology. Old names of abilities, options under
`hephaestus:` in your config, and the files `data/hephaestus.db` and `data/hephaestus_forms.json` are taken along by themselves.

- **Feeds.** "Follow" and a site, `r/name`, a GitHub project, a YouTube channel or "news about" something. Hestia looks every hour; what is
  new waits in the inbox until you ask "what's new in my feeds". A feed that doesn't answer is asked less and less.
- **Keeping things.** "Save <address> for later" keeps the text, so it can be read without the internet. "Make an e-book of my saved pages"
  gives an EPUB for the phone or iPad. Tables, lists and files go to `data/prometheus/made/`.
- **Learning a site.** "Learn the site <address>" reads at most 80 pages below that address, slowly and only where its robots.txt allows.
  "Ask <site> ..." then answers from this copy; "forget the site <site>" deletes it.
- **What asks first.** Downloading several files, and asking the Internet Archive to keep a page, because that copy is public.
- **What is refused.** Addresses in your own network, also when a public link redirects there.
- **What to take with a pinch of salt.** Shop checks and opinions count signs and words; they are hints. Terms are judged by the volunteers
  of ToS;DR or, for an address you give, by twelve known clauses. Pages built by scripts may look empty.

## The workshop (Hephaestus)

- **3D printer.** Put its address under `hephaestus: engineering: printer: {url: "http://192.168.1.50:7125"}` for Klipper. For OctoPrint use its
  address and put its key into `.env` as `OCTOPRINT_API_KEY`. Pausing and cancelling ask first.
- **Boards on USB** need `pip install pyserial`. Close the Arduino IDE's monitor before you say "read the arduino"; opening the port restarts most boards.
- **Drawings** are made from STL, OBJ or 3MF and carry only the overall sizes.
- **Results are calculations, not approvals.** Each says what it assumes. Controller gains, battery packs and anything people stand under or fly over
  need a check by someone who knows the machine.

## Travel (Charon)

- Set `charon.home_city`, `charon.passport_country` (two letters) and `charon.currency`. No key is needed.
- Weather comes from Open-Meteo, places from Wikivoyage and OpenStreetMap, safety advice from gov.uk, and visa rules from the
  Passport Index data. Answers are kept for when you're offline, with their date.
- Only the place or the country is sent to those sites, never your bookings or documents.
- Booking references, document numbers and loyalty numbers are stored encrypted when encryption at rest is on. Turn it on
  before saving a passport number.
- What you spend on a trip also goes into Pluto unless `charon.log_to_pluto` is false.
- Reminders cover check-in, departures, expiring documents and points. In the day before a flight Charon searches the web for its status
  (`charon.watch_flights`); trust the airline over it.
- Everything is kept in `data/charon/`. Turn the module off with `charon.enabled: false`.

## Health (Apollo)

- **Begin with three sentences:** "my health profile: 24 years, male, 175 cm, O+, non-smoker, active, no parents with diabetes", your allergies and conditions ("add allergy: penicillin"), and
  your medicines ("I take metformin 500 mg at 8:00 and 20:00"). Everything else gets better with them.
- **`/apollo`** holds first aid, a beat for CPR, guided breathing, a form for measurements and today's medicines. Open it once on your phone: from then on first aid and breathing work without
  the internet and without Hestia. This needs the app over https, as in [DEVICES.md](DEVICES.md).
- **Measurements:** "my blood pressure is 128 over 82", "mom's sugar was 140 fasting", "show my blood pressure". A watch or band that writes to Health Connect sends resting pulse, oxygen, sleep
  and steps through the Android app; after a week he can answer "am I getting sick".
- **Laboratory reports:** put the PDF in Downloads and say "read my lab report" and its name. He shows what he read and saves it after a yes. Photos need Tesseract
  (Windows: the installer of UB Mannheim, then `pip install pytesseract`); PDFs don't.
- **Medicines:** "can I take Combiflam with Ecosprin", "check my medicines". The rules are on your computer; only when they know nothing about two medicines is the American register openFDA asked,
  with the two names and nothing about you.
- **What goes out:** the name of an illness to MedlinePlus, a research question to Europe PMC, a rough place to Open-Meteo. Your figures, reports and answers never leave the computer.
- **What he says unasked:** a medicine that is due or runs low, two or more figures that are away from your usual (once a day), and once a month a check-up without a recent note.
- **Privacy:** measurements, questionnaires, cycle and profile are encrypted when encryption at rest is on. "Delete my medical file" removes them all after a yes. A report or card you make is an
  ordinary file; delete it when it has done its work.
- **Numbers** are Indian: 112, ambulance 108, poison centre 1800 116 117, Tele-MANAS 14416, tobacco quitline 1800 11 2356 (all checked in December 2026).

## The studio (Orpheus and Metis)

- **Once:** `pip install edge-tts` (it is in requirements.txt) and ffmpeg (Windows: `winget install Gyan.FFmpeg`, then start Hestia again). "What can the studio do" shows what is ready and what is missing.
- **Keys, in the order in which they help** (steps in [API_KEYS.md](API_KEYS.md); all free, no card):
  1. `HF_TOKEN` (Hugging Face): a singer for your songs, and moving shots in films.
  2. `GROQ_API_KEY`: better and faster words for songs and films, and lyrics that appear when they are sung.
  3. `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`: far more pictures, faster and without a mark.
  4. `GEMINI_API_KEY`: voices that act a mood, and another writer.
- **Make something:** by voice or in the chat ("make a short film about a robot who learns to make chai"), or on `/studio`, where language, singer, music, look, shape and length can be chosen. Works are
  made one after the other in the background, survive a restart, and are announced when they are ready. "Stop making the film" stops them.
- **Who does what:** Metis thinks ("give me 5 ideas for …", "develop a concept for a film about …", "create a villain who …", "write a screenplay about …"). Orpheus makes ("turn my last script into a film",
  "turn my last song into a music video", "make that song again but slower").
- **When a service is down or used up** the next one is asked, and at last a simpler way on your computer: spoken words over his own band, painted landscapes, a slow camera. The work says who made what.
- **What goes out:** the wish and the words that were written for it. Texts of yours that are continued, judged or rewritten stay here (`creative.own_text`). A file you want read aloud goes to the Edge
  voices only after a yes. `creative.cloud: false` keeps everything at home.
- **What isn't made:** sexual content, and the voice of a real person. Describe the voice instead.
- **Your computer** only cuts the film: about a minute for a film of one minute. With the RTX card the compressing runs on it.
- **Hindi and other Indian scripts:** the words are drawn into the film when this computer can join their letters; otherwise they are in the `.srt` file beside it, which every player shows.
- Works are in `data/orpheus/works/`, with subtitles and script beside each film. Before you publish one, look at the terms of the service that made it, and say that it was made with AI.
- **Volunteers' Spaces change.** If one is gone, name another in the config under `creative.spaces`; it needs a function `generate` with `prompt`, `lyrics` and `audio_duration`, or `image_to_video`.

## Any other file (Orpheus)

- **Say what and, if you like, in which format:** "make a flowchart of how a login works as pdf and svg", or choose "Any other file" on `/studio`. Files are kept there with a button to save them,
  and in `data/orpheus/works/`. "What kinds of files can you make" shows the list below.
- **Your own words:** put them after a colon ("make a pdf: Dear Sir, …" only gives them a form), or name a file ("make 20 flashcards from chapter3.pdf"). Texts from your files, letters and CVs are worked on
  by the model on your computer; other wishes go to the free models on the internet first, which write better.
- **What a model wrote** is checked for form, not for truth: a PDF opens, code is valid Python, JavaScript, JSON, YAML or XML, a drawing can be drawn. The code is never run by Hestia. Facts, quiz answers and
  sizes are yours to check. Charts use only numbers that you give.
- **Pages, games and apps** are one HTML file that can't reach the internet. Opened from Hestia, they are shut away from her own pages.
- **3D models** are made of simple bodies pushed into each other (no holes). For exact parts, holes and gears ask Hephaestus: "make a bracket 40x40x30 mm, 4 mm thick, 5.5 mm holes".
- **Turn one kind into another:** "convert report.docx to pdf", "convert data.csv to excel", "convert song.wav to mp3", "convert video.mp4 to gif", "convert photo.heic to jpg", "merge a.pdf and b.pdf",
  "extract pages 3 to 8 from book.pdf", "compress photo.jpg", "zip the folder thesis", "unzip notes.zip". The original stays as it is. LibreOffice (free) keeps the layout when Word or slides become a PDF;
  without it the words, headings and tables are kept.
- **Not possible:** finished .exe or phone apps (she writes the program or a web app), whole fonts, private formats such as PSD, DWG or SolidWorks, and papers that pass for official ones.

| Kind | Formats | Example |
|---|---|---|
| Notebook | ipynb | "make a jupyter notebook about linear regression" |
| Project | zip | "make a flask project for a book club" |
| Flashcards | apkg, html, pdf, csv, xlsx, docx, json | "make 20 flashcards about entropy" |
| Quiz | html, pdf, docx, json, md, txt, odt | "make a question paper on fluid mechanics" |
| Puzzle | pdf, png, svg, jpg | "make a crossword about machines" |
| Certificate | pdf, png, svg, jpg | "make a certificate for Riya for winning the robot race" |
| Business card | pdf, png, svg, jpg | "make a business card: Asha Rao, design engineer, Voltix" |
| Invitation | pdf, png, svg, jpg | "make an invitation for a house warming on 9 January" |
| Name tags | pdf, png, svg, jpg | "make name tags for the Tech Fest: Riya, Amit, Neha" |
| Menu | pdf, png, svg, jpg | "make a menu card for a chai stall" |
| Infographic | pdf, png, svg, jpg | "make an infographic about saving water" |
| Flyer | pdf, png, svg, jpg | "make a flyer for a tech fest on 12 March in Pune" |
| Banner | pdf, png, svg, jpg | "make a linkedin banner for a mechanical engineer" |
| Bar code | pdf, png, svg, jpg | "make a bar code for BOLT-M8-40" |
| Calendar file | ics | "make an ics file for guitar class every Monday at 6 pm" |
| Contact | vcf | "make a vcard: Asha Rao, asha@voltix.in" |
| Calendar | pdf, png, svg, jpg | "make a printable calendar for 2027" |
| Subtitles | srt, vtt | "make subtitles: Welcome to the lab. Today we test a fuel cell." |
| Diagram | pdf, png, svg, jpg, drawio, mmd | "make a flowchart of how a login works" |
| Map | kml, gpx, geojson, csv | "make a map of the forts near Pune" |
| Chart | png, svg, pdf, xlsx | "make a bar chart of sales: jan 10, feb 20, mar 15" |
| Notes | mid, musicxml, pdf | "make a midi of a calm piano piece" |
| Sound effect | mp3, wav | "make a coin sound effect" |
| Speech | mp3, wav | "make an mp3 saying the shop opens at nine" |
| Meme | jpg, png, webp | "make a meme of a tired cat saying monday again" |
| Sticker | webp, png | "make a sticker of a happy samosa" |
| Colouring page | pdf, png, jpg | "make a colouring page of a dragon" |
| Animation | gif, mp4, webp | "make a gif of a bouncing ball" |
| Icon | svg, png, ico, pdf, webp, jpg | "make an app icon of a flame in a house" |
| 3D model | glb, stl, obj, 3mf, scad, png | "make a 3d model of a chess pawn" |
| Drawing | dxf, pdf, svg, png | "make a dxf of a 100 by 60 mm plate with four 6 mm holes" |
| Presentation | pdf, docx, pptx, html, md, txt, epub, tex, rtf, odt | "make a presentation about hydrogen storage as pdf and pptx" |
| App | html | "make a snake game" |
| Table | xlsx, csv, tsv, json, yaml, xml, sqlite, sql, html, md, pdf, docx | "make a csv of ten test users" |
| Program | any language | "make a python script that renames photos by date" |
| Picture | png, jpg, webp, pdf, bmp | "make a png of a red bicycle" |
| Data file | json, yaml, xml, toml, ini | "make a yaml config for a docker compose web server" |
| Document | pdf, docx, pptx, html, md, txt, epub, tex, rtf, odt, png, jpg | "make a 6 page report about fuel cells as word and pdf" |

## The party room (Dionysus)

- **Open it:** say "open the party room" and yes, or press the button on `/party`. Guests scan the QR code, or open the address and enter the five letters. They need no app and no account, only your Wi-Fi.
- **The phones must reach Hestia:** `webui.host` has to be `0.0.0.0`, as for your own phone ([DEVICES.md](DEVICES.md)). If a guest network keeps guests apart from your computer, they need the main Wi-Fi.
- **What guests can reach:** the page `/play` and nothing else, and only while the room is open. It closes when you say "close the party room", after eight hours, or when Hestia restarts. After eight wrong
  codes in a minute an address has to wait. "Let nobody else in" locks the door; "Send out" removes somebody. If you share Hestia over a tunnel, the room can be reached through it too while it is open.
- **What is kept:** names, points and drawings live in memory only and are gone when the room closes.
- **The big screen:** "show the party on the TV" puts a link on the TV page; press OK on the remote. On any other screen open `/party/screen`. Press "Switch the sound on" once, or browsers keep songs silent.
- **Run the evening** from `/party` on your phone: start a game, go on, judge the buzzer, end it. "Play along" opens the guests' page for you. By voice: "start a quiz about India in the party room",
  "play name that tune with Arijit Singh on the phones", "start tambola in the party room", "stop the party game".
- **Players:** quiz, name that tune and tambola from 1; draw, buzzer, would you rather and movie match from 2; impostor, bluff and most likely to from 3; charades from 4; mafia from 5. At most 40.
- **In the chat:** "let's play hangman", "tell me a riddle", "play trivia about science". While a game is open its short answers belong to it; "stop the game" ends it, and so do twenty quiet minutes.
- **The planner** writes invitations and calendar files but sends nothing. Secret Santa writes one file for each person and keeps no list, so a lost file means a new draw.
- **What goes out:** the subject of a quiz to Open Trivia, an artist or kind of music to Deezer, a drink or ingredient to TheCocktailDB. Guests' names never leave the computer.
- **Drinks:** Apollo checks allergies and medicines first. The count of alcohol is a rough figure, and no answer ever says that you may drive.

## The kitchen (Demeter)

- **Tell Apollo first what you can't eat:** "add allergy to peanuts", "add condition high blood pressure", and your medicines ("I take atorvastatin 10 mg at 9 pm").
  Demeter keeps none of it. She asks him before she suggests, plans or starts a dish: an allergy rules it out, a condition or medicine adds a caution. "What should I
  avoid eating" shows what he goes by. If he is switched off she says that nothing was checked.
- **Diet and dislikes** are hers: "my food preferences: vegetarian, no mushrooms, 3 people". The same can stand in the config under `demeter`.
- **Cooking:** "let's cook dal tadka for 4", then "next", "back", "repeat", "how much salt", "start the timer", "I'm done cooking". These short words count only while
  something is on the stove. Open `/kitchen` on a phone or tablet beside the stove; its screen stays on only over https or on the hub itself (see
  [DEVICES.md](DEVICES.md)). "Let's cook upma on the TV" shows each step there.
- **At the end** the ingredients leave the pantry, and Apollo logs your serving after a yes.
- **Recipes:** 29 are built in and work without the internet. TheMealDB is asked for others; only the dish or the ingredient is sent. "Save the recipe from" and an address
  reads the description most recipe sites carry; if a page has none, paste the text after "save this recipe:". "Invent a dish with" uses the local model; what it makes up is
  checked for allergies, salt and size, and marked as never cooked.
- **Dates in the pantry** are estimates unless you give one ("best before 3 January"). Once a day, from `demeter.remind_hour`, she names what should be eaten soon.
- **Figures** are for raw ingredients from public food tables (USDA, IFCT 2017). Temperatures and storage times follow the USDA; cooked rice follows the stricter UK advice.
- Everything is kept in `data/demeter/`. Turn the module off with `demeter.enabled: false`.

## Finding and repairing wrongly saved entries (`scripts/check_saved_data.py`)

    python scripts/check_saved_data.py            # report only
    python scripts/check_saved_data.py --apply    # stop Hestia first; each database is backed up, then repaired

Versions before 26 December 2026 saved some entries wrongly: workouts as "general, 30 min", moods and investments with
the command in them. `--apply` repairs those from your own stored words. It also lists goals due on the last day of a
month, goals with steps and changed permissions for you to check, and never changes them. The originals are kept as
`<database>.before_repair_<time>.db`.

## Plans, autonomy, alerts and rules

- "what plans are waiting for me" lists proposals (from modules, Pluto's autopilot, rules) and plans paused at a
  step that needs a yes; "approve plan 3f2a", "show plan 3f2a", "cancel plan 3f2a", "undo the plan you just ran".
  Plans live in `data/hecate/plans.db` and survive a restart.
- "what can you do without asking me" shows each action's level and the trust it has earned; "you can log water
  without asking" raises one (never above "confirm" for sending, paying, deleting or external calls); "ask me
  before logging water" puts it back. Permission needs wording like "without asking" or "on your own" and an action you name: a question such as
  "can you control my lights?" changes nothing. Stored in `data/hecate/autonomy.json`.
- "what needs my attention most" ranks what modules raised; "stop reading out price alerts" / "read out price
  alerts again". At most `attention.max_spoken_per_hour` are spoken; urgent ones always are. State is in
  `data/attention.json`.
- "when I finish a focus session, log a glass of water", "list my rules", "delete rule 2". Rules are in
  `data/event_rules.json`; a rule fires at most once a minute and never on events its own action raised.
- A focus session from Artemis turns do-not-disturb on for its length (`focus.hold_notifications: false` to stop).
- Moved data is copied once on start: reminders, holidays and places from Mnemosyne to Chronos, paper topics to
  Athena, goals from Mnemosyne to Artemis, Pluto's decision journal to Ares. The old tables stay untouched.

## What does Hestia keep about me? (`core/data_inventory.py`)

    python -m core.data_inventory          # by module: databases, tables, row counts, dates covered, sizes
    python -m core.data_inventory --json

Or ask "what data do you store about me". Counts and dates only, never contents.

## Export everything, checkpoints and restore (`core/data_export.py`)

    python -m core.data_export export                     # data/exports/hestia_export_<time>.zip
    python -m core.data_export checkpoint "before X"      # labelled; never pruned automatically
    python -m core.data_export verify <archive.zip>       # checksums + SQLite integrity of every database
    python -m core.data_export restore <archive.zip> --yes   # stop Hestia first; current data is exported first
    python -m core.data_export prune --keep 5

Secrets are never exported. Stop Hestia before exporting if you need the ChromaDB index files to be exactly
consistent; the SQLite databases are always consistent snapshots.

## Logs

`HESTIA_LOG_FORMAT=json` gives one JSON object per line; `HESTIA_LOG_FILE=logs/hestia.log` adds a rotating file
(`HESTIA_LOG_MAX_MB`, `HESTIA_LOG_BACKUPS`). Old files in `logs/` are deleted daily after `logging.retention_days`
(default 30; the newest three of each kind are kept). By hand: `python -m core.log_setup prune --days 30 --dry-run`.

When one module fails 3 times in 10 minutes you get a single alert (spoken, and on Telegram if it is on), then
nothing more about that module for an hour; tune or disable under `metrics.alerts`.

## Is it healthy? (`core/status.py`)

    python -m core.status                 # every check, with a quick Ollama probe
    python -m core.status --no-network    # skip the probe
    python -m core.status --deep          # also a full integrity check of every database
    python -m core.status --json

Ask Hestia "run a system health check" (the `system_health` intent), or poll `GET /health/status` (states and short details only;
no paths, database names or secrets). It reports what quietly stops working: backups that stopped, a full disk, missing libraries,
tax figures past their review date, an oversized NLU prompt, a module that fails often or is slow.

## Backups (`core/db_backup.py`)

The databases under `data/` are the only copy of your expenses, goals, bills and memories.

* A verified snapshot of every `*.db` is taken once a day, from `backup.start_hour` (default 02:00) on, and catches up if the laptop was asleep.
  Snapshots live in `data/backups/<database>/`, are integrity-checked before they are kept, and the newest `backup.keep` (default 7) are retained.
* They are SQLite online-backup snapshots, so they are consistent even while Hestia is writing.
* A failed backup is logged and spoken once; a database that was busy is retried on the next tick.

        python -m core.db_backup run
        python -m core.db_backup list
        python -m core.db_backup selftest     # backs up, restores into a temp folder and compares table by table: proof restore works
        python -m core.db_backup verify data/backups/<db>/<file>.db.bak
        python -m core.db_backup restore data/backups/<db>/<file>.db.bak data/<db>.db --yes     # STOP HESTIA FIRST
        python -m core.db_backup prune        # apply the retention rules now

  Retention is tiered: the newest `backup.keep` (7), plus the newest of each of the last `backup.keep_weekly` (4) weeks and
  `backup.keep_monthly` (6) months. Set `backup.mirror_dir` to a second disk and each verified snapshot is copied there and
  verified again; a failed mirror copy is spoken and shown by `python -m core.status`.

  A restore verifies the backup, keeps `<db>.before-restore-<time>` as a safety copy, and removes stale `-wal`/`-shm` files. Run `selftest`
  now and then, and copy `data/backups/` to another disk (set `backup.dir`) so one dead disk is not the end.

## Tax and scheme figures (`config/india_rules.yaml`)

Slabs, rebates, surcharge, capital-gains rates, the Cost Inflation Index, deduction limits, PPF/EPF rates, gratuity limit and advance-tax dates are data,
not code. **After each Budget (February) and on 1 April:** edit the YAML, update `financial_year`, `as_of` and `review_by`, update the matching defaults in
`modules/pluto/rules.py` (`tests/test_pluto_rules.py` fails until the two agree), and run the tests. After `review_by`, tax answers add a "figures may be out of
date" note and `core.status` warns. A broken or partial YAML falls back, section by section, to the built-in defaults with a logged warning.
`python -m modules.pluto.rules check` validates the file and shows the review date; `diff` lists what you changed from the defaults.

## Dependencies

`requirements.txt` stays the human-edited list. `scripts/freeze_lock.py` records the exact versions of everything in it, as installed where Hestia works:

    python scripts/freeze_lock.py            # write requirements.lock (do this after a green test run)
    python scripts/freeze_lock.py --check    # exit 1 if the environment has drifted from the lock
    pip install -r requirements.lock         # reproduce it elsewhere, in a fresh venv

Unpinned libraries do move under you: with a current pandas, numpy and chromadb a few tests behave differently than on the machine they were written on.

## Line endings

The tree mixes CRLF and LF files (and two files mix both). `python scripts/setup_repo_hygiene.py` reports it; `--gitattributes` creates a `.gitattributes`
only if you have none; `--normalize --apply` rewrites mixed files to their majority ending. In git, follow with `git add --renormalize .`.

## Changing the code safely

* **Feature guard.** `tests/snapshots/intent_snapshot.json` lists every routable intent and its module. `tests/test_intent_snapshot.py` fails if one disappears or
  moves, and if intents changed without a `REGISTRY_VERSION` bump. `python scripts/update_intent_snapshot.py` records additions.
* **Routing guard.** `tests/snapshots/hecate_decisions.json` holds a digest of Hecate's decisions over a large grid (every intent, confidence, query shape, module set, with and
  without the classifier). Hecate's tiers are one method each; any change in a decision fails `tests/test_hecate_golden.py`. After an *intended* routing change:
  `python tests/hecate_golden.py --update`.
* **Wiring guard.** `tests/test_orchestrator_wiring_order.py` pins the order modules are registered in (first match wins), for every combination of optional modules.
* **No silent failures.** `tests/test_no_silent_broad_except.py` fails on `except Exception: pass`; log it instead.
* **Adding an intent.** `python scripts/new_intent.py --module pluto --intent pluto_my_thing --example "do my thing" --alias "my thing"` edits the registry (and bumps the
  version), the NLU prompt, the aliases and the snapshot, regenerates `nlu_examples.yaml`, and prints the handler stub you still need to write.

* **Documentation guard.** `tests/test_docs.py` fails when a document names a file, command or `main.py` flag that doesn't exist, and when
  `god_function.md` is out of date (`python scripts/build_module_guide.py` rewrites it).
* **Shared-connection guard.** `tests/test_logged_faults.py` fails if a store opens a cross-thread SQLite connection without `SafeConnection`.

## The command centre and your phone's data

`/command` shows every device with its state, your phone's day, this computer, protection, the network, the house, background work, your
day and what needs your attention. It refreshes every ten seconds. "Details" on a device opens its buttons, 7, 30 or 90 days of charts, a table and everything it reports.

**Phone to Hestia** (Android app 1.3 or newer)

1. Install `companion/android/hestia.apk` over the old app. Nothing has to be connected again.
2. Open it. Under "This phone's data" press Allow for each part. Screen time opens an Android list: choose Hestia and switch it on. If the switch is grey, open the app's settings, the three dots at the top right, "Allow restricted settings".
3. For sleep, heart rate, weight and workouts, let your watch's or health app share with Health Connect (in OHealth or Google Fit, look for Health Connect in the settings), then press Allow for Health Connect.
4. On OnePlus, also allow "Allow background activity" and "Allow auto launch" in the app's battery settings, or the sending stops after a while.

| Sent | Needs |
|---|---|
| Battery, storage, memory, network, ringer mode, security update | Nothing |
| Steps | Physical activity |
| Screen time, time in each app, unlocks, mobile data and Wi-Fi used | Usage access |
| Sleep, heart rate, weight, workouts, distance, energy, water | Health Connect, Android 14 or newer |
| Where the phone is | Location, "Allow all the time" |

- Android sends every quarter of an hour, also while the app is closed, and may delay it while the phone sleeps. Opening the app, "sync my phone" or "Get phone data now" sends at once. Without a connection to Hestia nothing is lost: up to seven missed days go with the next one.
- Away from home the phone reaches Hestia only through Tailscale or your private network. Without either, it catches up when you are back on your Wi-Fi.
- A day sent again is corrected, not added. Steps, sleep, weight, workouts and water also go to Apollo. If a watch or an import counted more steps, that number stays.
- Kept for 400 days in the device database in `data/`; removing the phone on the Devices page deletes its days. Messages, calls, notifications and what you type are never read.
- An iPhone or iPad can send steps, sleep and battery with a Shortcuts automation (Devices page). Apple lets nothing read its screen time.

Ask: "what is my screen time today", "how much time did I spend on Instagram this week", "how many times did I unlock my phone", "show my phone data".

## The web pages

Fonts, charts and the graph library are part of Hestia (`static/fonts`, `static/vendor`), so no page loads anything from the internet and
all of them work offline at home. After an update, open pages take the new version by themselves; if one looks odd, reload it once.
The sidebar and the jump list (Ctrl+K) must name the same places, which `tests/test_soteria.py` checks. Today shows a card for the house,
the next trip, devices and background work only when there is something to show.

## The big screen (`/screen`)

`templates/screen.html` with `static/gods.js` (the figures) and `static/voice.js` (the voice chat, the same as on the chat page). The orchestrator
tells the event bus `at_work` which module began and ended; `core/web_live.py` passes that on as `work` and `voice`. A new module needs a line in
`WHO` in `static/gods.js` with its own colour and shape; a test checks it. With "reduce motion" switched on in the system, the figures stand still.

## Speed and voice

- `python scripts/fast_mode.py` measures; `--apply` changes what helps; `--undo` puts back only what it changed. The last result is in `data/fast_mode.json`.
- `python -m core.kokoro_voice say hello` gets the voice and writes `data/voice_test.wav`. Below 1.15 seconds of speech in one second Hestia uses Piper or the Windows voice.
- She cuts you off: set `stt.smart_end: false`; then she waits for a second of silence, as before.
- She says "On it" too often: raise `tts.acknowledge_after`, or set it to 0.
- The graphics card is needed for something else: `ollama.keep_alive: "5m"` frees it five minutes after the last answer.

## Trying out many requests

    python main.py --try docs/test_prompts.txt

asks every line of a file and writes the answers to `hestia_answers.txt`, each with the time it took, the module that
answered and any error. Ctrl+C stops it; the same command goes on where it was, and `--again` starts from the
beginning. Nothing is spoken, and nothing that asks for a yes is carried out.

## After an update

    pip install -r requirements.txt

An update can need new packages. Hestia names the missing ones in the log at the start and in "run a system health check".

## Common problems

| What you see | Why, and what to do |
|---|---|
| "My language model didn't answer in time" / Ollama error 500 | Usually too little free memory; the log now holds Ollama's own reason ("Ollama says: ..."). Close programs, or use a smaller model in `ollama.model`. |
| Every answer takes 10 seconds or more | "How busy is the computer" shows whether memory or the graphics card is full. Speech recognition, the photo model and the language model share the graphics card. |
| "Athena ... didn't start" | The sentence names the cause. Usually a package is missing: `pip install -r requirements.txt`. Leave out `-U`: it can replace the graphics-card build of PyTorch with the slow one. |
| "Photo similarity search is paused" | It needs about 3 GB of free RAM. Captions and text search still work. |
| "No results found" for every web search | DuckDuckGo or Bing may be refusing automated requests. Get a free key for TinyFish or Tavily: `python scripts/api_keys.py set TINYFISH_API_KEY`. |
| "HEIC photos can't be read" in the log | `pip install pillow-heif` |
| "I don't have an operation for that" | Tethys only knows its own phrases. "What can Tethys do about disk?" lists them; "run powershell: ..." covers the rest. |
| "That needs a free key from ..." | Ask "how do I get a key for ...", or see [API_KEYS.md](API_KEYS.md). |
| "Today's ... free requests are used up" | Hestia keeps to each service's free limit (counted in `data/apis/usage.json`). It goes on tomorrow. |
| "I can't reach home" | Home Assistant is off, or `aeolus.homes` has the wrong address. Try the address in a browser. |
| "refused my access token" | Create a new long-lived token in Home Assistant and replace `HOME_ASSISTANT_TOKEN` in `.env`. |
| An action went to the wrong module | "Why did you route that there?", then see "Debugging a misroute" in CONTRIBUTING.md. |

## Performance (`core/metrics.py`)

The orchestrator records every module call: count, errors, circuit-breaker skips and latency (p50, p95, max) per module and per intent, in memory. The heartbeat logs one
`module metrics:` line an hour (and a warning for a module that fails over 20% of calls or has a p95 over 5 s); `core.status` and `system_health` show the same.
With `metrics.persist` (on by default) that line is also appended to `data/metrics/metrics-<date>.jsonl` (30 days kept);
`python -m core.metrics report --days 7` shows the trend per module.

## Pluto Risk (`modules/pluto/risk.py`)

Edit `config/pluto_risk.yaml` to change how investment types map to asset classes, the stress scenarios, liquidity days,
default limits, the benchmark (Nifty 50 by default) and the risk-free rate. A broken section falls back to the built-in
default with a logged warning. Price history is cached for an hour. Your own limits are stored in Pluto's database.

## Importing step counts (Apollo)

"Import my steps from <file>" reads any of these:

- a CSV with a date column and a steps column (any order; extra columns are ignored);
- a Google Fit Takeout export: the daily-activity CSVs or the "All data" JSON;
- an Android Health Connect export database (`.db`);
- a `.zip` containing any of the above.

Days are placed in your own timezone. When the same day appears in two files (Takeout ships both an all-days CSV and
per-day files), the larger figure is kept, and totals from different apps are kept apart rather than added together.

## The light browser

Hestia reads a web page in three steps: a plain request, then the light browser when the page needs JavaScript, then Chromium. The light one is
[Obscura](https://github.com/h4ckf0r0day/obscura) (Apache-2.0), a separate program. Without it everything works as before.

| | |
|---|---|
| Install | `python scripts/light_browser.py --install` (about 73 MB to download, 150 MB on the disk) |
| Try | `python scripts/light_browser.py --test` |
| Remove | `python scripts/light_browser.py --remove` |
| Switch off | `browser: {light: false}` in the config |

Measured on Linux against Chrome: 42 and 107 MB instead of 569 and 673 MB for two real pages (GitHub and PyPI), about 30 instead of 460 MB for small ones. It isn't always faster.

What keeps it safe:

- The installer takes one fixed version and compares its fingerprint (SHA-256) with the one in `core/light_browser.py`. A changed file isn't installed. Updates therefore come with a new Hestia, not by themselves.
  The packages called "obscura" on npm and PyPI are other programs; don't install those.
- It opens only http and https addresses, and none in your own network. It gets none of Hestia's keys, and ends after every page.
- Text that a page hides is left out, because hidden text is where a page puts orders for an AI. White text on white, or text moved off the screen, is not noticed.
- "Loading ...", robot checks and empty pages are never taken for content; Chromium reads those. A site that fails twice goes straight to Chromium for a day.
- Its disguise mode ("stealth") isn't used. Sites that don't want programs may say no.

Pages that Hestia watches for changes are always read in Chromium, because two browsers read a page a little differently and that would look like a change.
