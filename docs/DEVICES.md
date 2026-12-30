# Connecting your devices, step by step

For Hestia on a Windows laptop with an Android phone (written for a OnePlus 13R), an iPad or iPhone, a TV (written for a Sony BRAVIA 2 with Google TV), an Amazon Echo and other computers.
Do Part 1 first, then only the parts for the devices you have. Each part ends with a check, so you know it works before you go on.

| Part | For | Time, roughly |
|---|---|---|
| [1](#part-1-prepare-the-laptop) | The laptop Hestia runs on | 20 minutes |
| [2](#part-2-your-oneplus-or-another-android-phone) | Android phone | 15 minutes |
| [3](#part-3-ipad-or-iphone) | iPad, iPhone | 10 minutes |
| [4](#part-4-tv-sony-bravia-2) | TV | 15 minutes, 30 with remote control |
| [5](#part-5-other-computers) | Other computers | 10 minutes each |
| [6](#part-6-keep-it-running) | Running all day | 5 minutes |
| [7](#part-7-protect-everything) | Security, ad filter, watching the network | 20 minutes |
| [8](#part-8-use-it) | What to say and where to look | |
| [9](#part-9-when-something-doesnt-work) | Problems | |
| [10](#part-10-amazon-echo-alexa) | Amazon Echo (Alexa) | 5 minutes as a speaker, 40 to talk to Hestia |

**In this guide**, "the laptop" is the computer Hestia runs on. "Terminal" means a command window in Hestia's folder with your Python
environment switched on (`.venv\Scripts\activate`).

---

## Part 1: Prepare the laptop

### 1.1 Start Hestia

1. In the terminal, run:
   ```bash
   python main.py
   ```
2. On the laptop, open <http://localhost:5000>.

**Check:** the Today page opens.

### 1.2 Choose how your devices reach the laptop

| | Tailscale (recommended) | Home Wi-Fi only |
|---|---|---|
| Works away from home | Yes | No |
| Encrypted | Yes | No |
| Notifications and microphone in the browser | Yes | No, browsers need https for them |
| Extra app on each device | Yes, free for personal use | No |
| TV | Yes on Google TV, with the Tailscale app; on most others no | Yes |

You can use both at once. Either way, **don't open port 5000 on your router.**

#### Tailscale

1. Install [Tailscale](https://tailscale.com/download) on the laptop and sign in.
2. In the terminal, run:
   ```bash
   tailscale serve --bg 5000
   ```
   The first time it may show a link where you switch on https for your account. Open it, allow it, and run the command again.
3. It prints an address such as `https://laptop.tail1234.ts.net`. Copy it.
4. Open `config/laptop_config.yaml` and put it under `devices`:
   ```yaml
   devices:
     address: "https://laptop.tail1234.ts.net"
   ```
5. Restart Hestia.
6. Install the Tailscale app on your phone and iPad, sign in with the **same account** and switch it on. Leave it on.

**Check:** on the phone, with Wi-Fi off, open the address from step 3. Hestia asks for a code. That is right; you make one in Part 2.

#### Home Wi-Fi

1. Open `config/laptop_config.yaml` and set:
   ```yaml
   webui:
     host: "0.0.0.0"
   ```
2. Restart Hestia.
3. When the Windows firewall asks about Python, allow **private networks** only.
4. In the router, reserve the laptop's address so that it never changes.

**Check:** on another device in the same Wi-Fi, open the address that the laptop's Devices page shows under *Add a device*.

---

## Part 2: Your OnePlus, or another Android phone

There are two pieces. You can use either, but together they do everything.

| | Hestia's app | Hestia in the browser |
|---|---|---|
| "Hey Hestia" with the screen off | Yes | No |
| Calls, texts, alarms, opening apps | Yes | Partly |
| Sends steps, screen time, sleep | Yes | No |
| Command centre, chat, all pages | No | Yes |

### 2.1 Install the app

1. On the laptop, open **Devices**, then **Add a device**, then **"Hey Hestia" on a phone, hands-free**, then **Android**.
2. On the phone, open the address shown there, ending in `/hestia.apk`, and install the app. Android asks whether the browser may install apps, and may warn that it doesn't know the maker. You got it from your own laptop, so allow it.
3. Open the app, type the **address** and the **code** from the laptop, and press **Connect**. The code works once, for ten minutes.

Updating later: install the new file over the old app. You don't have to connect again.

**Check:** the phone appears under Connected on the Devices page.

### 2.2 Let it listen

1. Press **Start listening** and allow the microphone, calls, contacts and texts.
2. Press **Allow opening apps** and **Keep it running** and allow both.
3. If Android refuses or a switch is grey: press **Open the app's settings**, tap the three dots at the top right, choose **Allow restricted settings**, and try again. The dots appear only after it has refused once.
4. **OnePlus, Oppo, Realme:** press **Open battery settings**, open **Battery usage**, and switch on **Allow background activity** and **Allow auto launch**. Without this the phone stops the app after a while.

The laptop does the speech recognition, so `faster-whisper` from `requirements.txt` must be installed there.

**Check:** lock the phone and say "Hey Hestia, what time is it" in one breath.

After the phone restarts, tap Hestia's notification once. Android gives no app the microphone before that.

### 2.3 Let it send the phone's data

In the app, under **This phone's data**, keep **Send this phone's data** ticked and press **Allow** for each item you want:

| Item | What Android asks | Then |
|---|---|---|
| Steps | Physical activity | Allow |
| Screen time, for each app too | Opens a list called Usage access | Choose Hestia and switch it on. If it is grey, use *Allow restricted settings* as in 2.2 |
| Mobile data and Wi-Fi used | Nothing extra | Comes with screen time |
| Sleep, heart, weight and workouts | Health Connect | Allow all. Your watch's or health app must also share with Health Connect; look for it in that app's settings |
| Where the phone is | Location | Choose *Allow all the time* |

Then press **Send now**.

**Check:** open **Command centre** on the laptop. The phone shows today's screen time and steps, and "data sent just now". Steps start at the first look, so today's number may be too low; tomorrow's is right.

- The phone sends about every 15 minutes, also when the app is closed. Android may delay it while the phone sleeps.
- Without a connection nothing is lost: up to seven missed days go with the next one.
- Messages, calls, notifications and what you type are never read.

### 2.4 Hestia in the phone's browser

1. On the laptop: **Devices**, **Add a device**, **Phone, iPad or computer, to use Hestia on it**.
2. Scan the QR code with the phone's camera.
3. In Chrome's menu, choose **Install app** or **Add to Home screen**.
4. With a Tailscale address: open **Devices** there and press **Turn on notifications**.

This code gives full use of Hestia, so use it only for your own devices.

### 2.5 Let Hestia check the phone's security (optional)

In the app, tick **Let Hestia check this phone's security**. Then say "check the security of my phone" or open the Soteria page. It only looks. For each point, *Open on the phone* takes you to the right settings page.

---

## Part 3: iPad or iPhone

### 3.1 Use Hestia on it

The order matters here, because the Home Screen app doesn't share its sign-in with Safari.

1. In Safari, open the address from the laptop's Devices page (**Add a device**, **Phone, iPad or computer, to use Hestia on it**), ending in `/join`.
2. **Before typing the code**, choose Share, then **Add to Home Screen**.
3. Open Hestia from the Home Screen and type the code there.
4. With a Tailscale address and iOS or iPadOS 16.4 or newer: open **Devices** in it and press **Turn on notifications**.

**Check:** on the laptop, press *Message* for the iPad in the Command centre. It arrives as a notification.

### 3.2 "Hey Hestia"

Apple lets no app listen by itself. From iOS 18 on, Vocal Shortcuts can do it: on the Devices page choose **"Hey Hestia" on a phone, hands-free**, then **iPhone or iPad**, and follow the steps there. On older systems, say "Hey Siri, Hey Hestia".

### 3.3 Send steps, sleep and battery

1. On the laptop: **Devices**, **Add a device**, **iPhone or Android automation, for health and location**.
2. Copy the key. It is shown only once.
3. In the Shortcuts app, build the shortcut shown on that page and run it under Automation, for example every evening.

Apple lets nothing outside read an iPad's or iPhone's screen time.

---

## Part 4: TV (Sony BRAVIA 2)

There are two separate things. Do 4.1 first; 4.2 is optional.

| | What it gives | Needs |
|---|---|---|
| 4.1 Hestia's page on the TV | Clock, weather, today's plan and whatever you send to it | A browser on the TV |
| 4.2 Hestia as the remote control | Power, volume and play or pause by voice | Home Assistant |

Hestia's phone app isn't made for a TV, so don't install it there.

### 4.1 Hestia's page on the TV

**First, a browser.** Press HOME, open **Apps** and look for **Browser** or **Web Browser**. If there is none, search the TV's Play Store for "browser" and install one made for TVs, such as TV Bro.

**Then choose the address:**

- *Home Wi-Fi (simplest).* `webui.host` must be `"0.0.0.0"` (1.2). The address is the laptop's home address followed by `:5000/tv`, such as `http://192.168.1.10:5000/tv`. Type the `http://` too.
- *Tailscale.* Install Tailscale from the TV's Play Store and choose **Log in**. Scan the QR code with your phone and sign in with the same account. The address is then `https://laptop.tail1234.ts.net/tv`. If the Play Store doesn't offer it for your TV, use home Wi-Fi.

**Connect it:**

1. Open the address in the TV's browser. The TV shows a code.
2. On the laptop: **Devices**, **Add a device**, **TV**. Type the code and press **Connect**.
3. In the TV's browser, save the page as a favourite. The connection stays, so next time you only open the favourite.

**Check:** say "show my agenda on the TV". It appears on that page within a few seconds.

Good to know:
- You see it only while that page is open. It can't appear over Netflix or a film.
- Google TV may start its screensaver after a while. Under Settings, System, look for Ambient mode or Screensaver to change that.
- Visitors can read the page. `devices.tv_shows` in the config sets what appears.
- "Open youtube.com on the TV" shows the link there; press OK on the remote to open it.

### 4.2 Hestia as the remote control

Hestia reaches the TV through [Home Assistant](https://www.home-assistant.io), a free program that runs all the time on a small computer, on the laptop or in Docker. If you don't have it, set it up first and connect it to Hestia as in [OPERATIONS.md](OPERATIONS.md#the-house-aeolus).

1. In the router, reserve the TV's address so that it never changes.
2. On the TV, open Settings, **Network & Internet**, and look for **Remote start** and **IP control**, sometimes under *Home network*. Switch both on.
3. If IP control offers **Authentication**, choose *Normal and Pre-Shared Key* and set a key of your own.
4. In Home Assistant: Settings, Devices & services, **Add integration**, **Sony Bravia TV**. Enter the TV's address and the key, or the PIN the TV shows.
5. **If that doesn't work:** some newer BRAVIA models have no pre-shared key setting, and Home Assistant then says that IP control is off or the TV isn't supported. Add the integration **Android TV Remote** instead. The TV shows a code, and you type it in Home Assistant.
6. In Home Assistant, name the TV "TV".

**Check:** say "turn off the TV", then "turn on the TV".

### 4.3 Privacy on the TV

Say "check the security of the TV" or open the Soteria page and tick off the points. The most important ones are switching off what the TV reports about what you watch, and switching off ADB under Developer options.

---

## Part 5: Other computers

For computers Hestia should search, message, lock or check. They need Python 3.9 or newer.

1. On the laptop: **Devices**, **Add a device**, **Computer that Hestia can control and search**.
2. The page shows three commands with your address and code filled in. Run them on the other computer. They fetch the companion, connect it, and let it start with the computer.
3. It asks which folders Hestia may search. Name only those; files that look like keys or passwords are never listed.

**Check:** say "list my devices", then "find budget on any of my computers".

Some things stay off until you allow them **on that computer**:

| To allow | Run there |
|---|---|
| Security checks and fixes | `python hestia_companion.py allow security` |
| Seeing its screen (it asks each time) | `python hestia_companion.py allow screen` |
| Shutting it down | `python hestia_companion.py allow shutdown` |
| Working on its screen for you (Part 11) | `python hestia_companion.py allow hands` |
| One clipboard on all computers | `python hestia_companion.py allow clipboard_sync` |

`deny` instead of `allow` takes it back, and `leave` disconnects the computer.

---

## Part 6: Keep it running

Your devices need the laptop on and awake.

1. In the terminal, run:
   ```bash
   python scripts/always_on.py install
   ```
   Hestia then starts with Windows and after a crash. Add `--voice` if the laptop should also listen for "Hey Hestia".
2. In `config/laptop_config.yaml`, set:
   ```yaml
   devices:
     keep_awake: true
   ```
3. In Windows: Control Panel, Power Options, **Choose what closing the lid does**, plugged in: **Do nothing**.

**Check:** restart the laptop, sign in, wait a minute and open Hestia on the phone. `python scripts/always_on.py status` says more if it doesn't answer.

---

## Part 7: Protect everything

Everything here shows you what it would do and waits for your yes.

1. **The laptop:** say "check the security of my laptop", then "secure my laptop". Windows asks for permission once. Try "secure my laptop to the maximum" only after a few days without problems; it can slow games or stop programs from saving.
2. **The network:** say "scan my network", then "watch my network". You hear about new devices from then on.
3. **Ads and telemetry, for the whole home:**
   1. Say "block ads on my wifi" and then yes. Windows asks for permission for the firewall.
   2. Say "how do I set up my router" and follow the steps. They name your own addresses.
   3. Switch the Wi-Fi of each device off and on.
   4. **Check:** after a few minutes, "what have you blocked today" gives a number.

   While the laptop is off, devices that use the filter have **no internet**. To go back, set the router's DNS to automatic.
4. **Lost a device?** Open **Devices** and press **Remove**. Its access ends at once. If it was in your VPN, also say "remove my phone from the vpn", and remove it from your Tailscale account.

If you use Tailscale, you don't need Hestia's own VPN. It is described in [OPERATIONS.md](OPERATIONS.md#your-safety-soteria).

---

## Part 8: Use it

**Command centre** (`/command`) shows every device live, your phone's day and what needs attention. *Details* opens a device's buttons and its charts.

| You want | Say |
|---|---|
| An overview | "List my devices" |
| Battery | "How much battery does my phone have?" |
| Find it | "Ring my phone", "Where is my phone?" |
| Screen time | "What is my screen time today?", "How much time did I spend on Instagram this week?" |
| Everything the phone measured | "Show my phone data", "Sync my phone" |
| Pass something on | "Send that to my phone", or the Shelf on the Devices page |
| Get a file | "Get report.docx from my desktop" |
| Control a computer | "Lock my desktop", "Pause the music on my desktop" |
| Use the phone (say it to the phone) | "Call Mom", "Set an alarm for 7", "Navigate to the station" |
| Change the laptop | "Why is my laptop so slow?", "Turn on dark mode" |

Changes to the laptop are refused when they come from a phone. To allow them for one phone, open Devices **on the laptop** and press **Trust like this computer**. Whoever holds that phone can then change the laptop too, though Hestia still asks each time.

---

## Part 9: When something doesn't work

| You see | Do |
|---|---|
| A device can't open the address | Tailscale: is it on, on both, with the same account? Home Wi-Fi: same network? `webui.host` set and Hestia restarted? Firewall? |
| The code is refused | It works once, for ten minutes. Make a new one |
| No button for notifications | They need the https address from Tailscale. Connect again at that address; a key belongs to one address |
| "Hey Hestia" doesn't react | Speak the words and the request in one breath. Is the app listening? Test the laptop's speech recognition with the microphone in Chat |
| It stops listening after a while | The battery settings in 2.2, step 4 |
| The phone's numbers are old | Open the app and press **Send now**; it says what is wrong. Then check the battery settings and Tailscale |
| The TV's page doesn't load | Type `http://` in front for the home address. Same Wi-Fi as the laptop? Try a different browser on the TV |
| "Turn off the TV" does nothing | That needs Home Assistant (4.2); Hestia's page alone can't control the TV |
| "Not allowed on the phone yet" | Press **Allow** for that item in the app (2.3) |
| No sleep or heart rate | The watch's or health app must share with Health Connect |
| The internet is gone at home | The filter's laptop is off, or its address changed. Set the router's DNS to automatic |
| "Hestia no longer knows this phone" | It was removed. Make a new code and connect again |
| Something else | Say "module status", or look in the log |

More detail on every topic: [OPERATIONS.md](OPERATIONS.md).

---

## Part 10: Amazon Echo (Alexa)

An Echo can help in three ways. They don't depend on each other; take the ones you like. All are free.

| | What you get | Effort |
|---|---|---|
| [10.1](#101-the-echo-as-hestias-loudspeaker) | Hestia speaks through the Echo | 5 minutes |
| [10.2](#102-talk-to-hestia-through-the-echo) | "Alexa, ask my hestia what is on today" | 40 minutes, once |
| [10.3](#103-lamps-and-plugs-for-both) | The same lamps and plugs for Alexa and Hestia | Only with Home Assistant |

**What an Echo can't do**, whatever you set up:

- It listens for "Alexa" only. "Hey Hestia" keeps working on the phone and the laptop. Amazon doesn't let anybody change that or use the Echo's microphone.
- Hestia can't start speaking on it by herself, except as a loudspeaker (10.1). Reminders still reach your phone.
- What you say to an Echo goes to Amazon, as always with Alexa. For anything private, use the phone or the laptop.

### 10.1 The Echo as Hestia's loudspeaker

1. Say: "Alexa, pair".
2. On the laptop: Settings, Bluetooth & devices, **Add device**, Bluetooth, and choose the Echo.
3. Click the loudspeaker symbol in the task bar and choose the Echo for sound.

**Check:** on the laptop, let Hestia read an answer aloud. It comes out of the Echo. Next time, "Alexa, connect to my laptop" is enough.

### 10.2 Talk to Hestia through the Echo

You make a small skill at Amazon that only your own account can use. It is never published. The skill sends your words through a tunnel to a separate address on
the laptop that takes nothing but signed requests from your skill. Hestia's web pages can't be reached through it.

**A. Make the skill**

1. In the terminal, run:
   ```bash
   python scripts/alexa_skill.py
   ```
   It writes `alexa_model.json` and says what you will call Hestia: "my hestia". Amazon wants two words. For another name: `--name "home hestia"`.
2. Open <https://developer.amazon.com/alexa/console/ask> and sign in with the **same Amazon account as your Echo**. The developer account is free and asks for no card.
3. **Create Skill**. Name: `Hestia`. Language: the one your Echo speaks, in India **English (IN)**. If the Echo has another English, choose that one, or it won't find the skill.
4. Type of experience: **Other**. Model: **Custom**. Hosting: **Provision your own**. Template: **Start from Scratch**.
5. Left side: **Interaction Model**, **JSON Editor**. Drop `alexa_model.json` there, press **Save**, then **Build**. Wait for "Build successful".
6. Left side: **Endpoint**. Choose **HTTPS**. Copy **Your Skill ID**; it begins with `amzn1.ask.skill.`. Leave the page open.

**B. Switch it on in Hestia**

7. In `config/laptop_config.yaml`, add:
   ```yaml
   alexa:
     enabled: true
     skill_id: "amzn1.ask.skill.YOUR-NUMBER"
   ```
8. Restart Hestia and say "is alexa connected". She should say that no Echo has asked yet.

**C. Open the tunnel**

9. Make a free account at <https://ngrok.com>, install ngrok from the Microsoft Store, and copy your authtoken from its dashboard. In the terminal:
   ```bash
   ngrok config add-authtoken YOUR-TOKEN
   ngrok http 5055
   ```
   Port 5055 is the address for the Echo, **not** 5000.
10. It shows an address such as `https://something.ngrok-free.app`. It is yours and stays the same.
11. Back on the **Endpoint** page: paste it under **Default Region**. Below it choose *My development endpoint is a sub-domain of a domain that has a wildcard certificate from a certificate authority*. **Save Endpoints**.
12. Tab **Test**: change *Off* to **Development**.

**Check:** say "Alexa, open my hestia". She answers "Hestia here. What can I do?" Say "what time is it".

**How to talk to it**

| Say | |
|---|---|
| "Alexa, ask my hestia what is on today" | One question |
| "Alexa, ask my hestia to remind me to call mum at six" | One order |
| "Alexa, open my hestia" | A conversation, until you say "stop" |

- Begin each request with a word such as *what, how, add, remind me, play, turn, show, make*. Amazon doesn't pass on free sentences without one. If she doesn't catch it, she says so.
- Alexa waits eight seconds at most. When an answer takes longer, Hestia says so and asks whether to tell you now; say "yes".
- The tunnel must be open: keep the window with `ngrok http 5055`, or start it with Windows (Task Scheduler). The laptop must be on.

**What stays off the Echo.** Anyone in the room can ask it, and it can't tell who you are. So money, mail, health, travel papers, your memory, decisions, security and changes to the laptop are never
answered there, nothing you once told Hestia is used in conversation, and doors and heaters aren't touched. Your day (reminders and appointments), the kitchen, the lamps, the web and
engineering are open; put `chronos` or `chronos_get_agenda` on the list if visitors shouldn't hear your appointments. A "yes" only counts for a question asked on the Echo a moment before. To change the list:

```yaml
alexa:
  keep_private: [pluto, hermes, apollo, soteria, tethys, mnemosyne, oracle, ares]   # replaces the list; this one lets Charon answer
  allow: [briefing]                                                                  # abilities of Hestia herself
```

**If it doesn't work**

| The Echo says or does | Do |
|---|---|
| "I can't find a skill" or starts something else | Same Amazon account? Same English? Is *Test* on **Development**? Was the model built? |
| "There was a problem with the requested skill's response" | Is ngrok open and Hestia running? Does the endpoint use port 5055? Say "is alexa connected" to Hestia |
| Hestia says that requests were refused | The skill ID in the settings isn't the one on the Endpoint page, or the laptop's clock is wrong |
| "I didn't catch that" | Begin with another word from the list |

Alexa+, Amazon's newer assistant, treats skills a little differently. If it answers by itself instead of calling Hestia, use "Alexa, open my hestia".

**To stop:** close ngrok, set `alexa.enabled: false`, and delete the skill in Amazon's console.

Don't use Tailscale Funnel for this if you followed Part 1: both would share one address, and Hestia's own pages could end up on the internet.

### 10.3 Lamps and plugs for both

If you use Home Assistant (4.2), it can share its lamps, plugs and scripts with the Echo, so "Alexa, turn on the desk lamp" and "Hey Hestia, turn on the desk lamp" do the same. Its free ways are *Emulated Hue* (lamps and
switches, on your own network) and the Matter bridges of its community. Hestia sees every change, whoever asked for it.

---

## Part 11: Hestia works on the screen of any device

You ask in the same words everywhere; the device decides only where it happens: "open notepad and type hello", "... on my desktop", "on my phone, open WhatsApp and tap Asha".

| Device | What it needs | What she can do |
|---|---|---|
| The laptop Hestia runs on (Windows) | Nothing. Try it with `python -m modules.tethys.hands.check` | Any program: open, click, type, keys, scroll |
| Another Windows computer | The companion (Part 5), then on it once: `python hestia_companion.py allow hands` | The same |
| A Linux computer | The same, plus `sudo apt install xdotool x11-utils python3-gi gir1.2-atspi-2.0 at-spi2-core`; X11, not Wayland | The same |
| The OnePlus or another Android phone | Hestia's app 1.4 or newer. Install it over the old one from the Devices page, open it, tap **Let Hestia use this phone** and switch Hestia on in the list. If it is grey: the app's settings, the three dots, **Allow restricted settings** | Any app: open, tap, hold, type, scroll, back, home. "Listening" must be on in the app, and the phone unlocked |
| iPad, iPhone | Not possible: Apple lets no app use the screen of another | She answers there and sends things there |
| Bravia TV | Not possible this way | She shows things on it and controls it (Part 4) |

On every device a notice shows while she works. Stop her there with Esc twice or the mouse, on the phone by tapping the bar, and from anywhere with "hands off". On the phone she keeps out of apps for money and passwords, of the settings and of the Play Store, whatever she is asked; that is fixed in the app.
