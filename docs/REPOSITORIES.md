# The 96 repositories, one by one

A list of 96 GitHub projects was compared with what Hestia is. Her own list warns against installing all of them, and that is right: many do the same job twice, and 16 GB of memory have to hold the language model as well.

- **uses it** (27): the project runs inside her or she talks to it
- **does it herself** (28): she has an ability for that job
- **new now** (10): added for this, in the module where it belongs
- **separate program** (9): a program of its own that you can run beside her; nothing was connected
- **left out** (22): not worth its weight here

"Uses it" and "does it herself" come from reading her code; they don't say that her way is as good as a large project made for only that job.

| Module | Project | | Note |
|---|---|---|---|
| Hestia | Ollama | uses it |  |
| Hestia | Faster Whisper | uses it |  |
| Hestia | OpenWakeWord | does it herself | a wake word model trained for "Hestia" |
| Hestia | Wyoming | does it herself | phones and speakers connect over the web page and Alexa; worth a look if you build ESP32 microphones |
| Hecate | LangGraph | uses it | inside Pluto; a second conductor beside Hecate would only be in the way |
| Hecate | Pydantic AI | left out | the same |
| Hecate | MCP Python SDK | does it herself | Hestia is an MCP server and client, see MCP.md |
| Hecate | Langfuse | left out | a server with databases; her own logs answer the same questions |
| Mnemosyne | Graphiti | left out | needs a graph database and a large model for every note; her knowledge graph already keeps what changed |
| Mnemosyne | NetworkX | does it herself | the map of what you know |
| Mnemosyne | Chroma | uses it |  |
| Mnemosyne | Py-FSRS | **new now** | the same formulas, compared with the library on 300 random histories; the package itself isn't needed |
| Athena | Docling | left out | several GB of models for what PyMuPDF and the text recognition do here; the first to try if tables in your papers come out wrong |
| Athena | GROBID | left out | a Java server; references are already read and checked |
| Athena | Pyzotero | **new now** | through Zotero's own door on this computer, without the package |
| Athena | PyMuPDF | uses it |  |
| Iris | PaddleOCR | left out | a second text recognition with its own framework |
| Iris | OpenCV | uses it |  |
| Iris | SAM 2 | left out | needs the graphics memory that your language model uses |
| Iris | Immich | separate program |  |
| Hermes | Google API Python Client | uses it |  |
| Hermes | Google Auth | uses it |  |
| Hermes | CalDAV | does it herself | calendars by their private link, without an account |
| Hermes | Mail Parser | does it herself |  |
| Chronos | OR-Tools | does it herself | "plan my week: GATE 20 hours, thesis 8 hours, gym 4 times" already places the hours |
| Chronos | APScheduler | does it herself |  |
| Chronos | Dateutil | uses it |  |
| Chronos | Holidays | uses it |  |
| Hephaestus | CadQuery | uses it | where it is installed |
| Hephaestus | PyVista | uses it | where it is installed |
| Hephaestus | FEniCSx | left out | no Windows version; beams and parts are covered, and it runs in WSL if you need your own equations |
| Hephaestus | OpenFOAM | uses it | your own installation |
| Hephaestus | CoolProp | uses it |  |
| Hephaestus | TESPy | **new now** | ORC, sCO2 and combined cycles of her own on CoolProp |
| Hephaestus | Python Control | **new now** | root locus and Nyquist, beside the step response and Bode plot that were there |
| Hephaestus | PVLib | **new now** |  |
| Prometheus | Obscura | uses it | optional |
| Prometheus | Lightpanda | left out | does what Obscura does, without a Windows version |
| Prometheus | Playwright | uses it |  |
| Prometheus | Crawl4AI | does it herself | her page reader |
| Prometheus | Changedetection.io | does it herself | "watch this page" |
| Prometheus | SearXNG | uses it | if you run one |
| Prometheus | Browser Use | does it herself | her browser agent |
| Prometheus | Trafilatura | does it herself | her page reader |
| Pluto | Beancount | left out | another bookkeeping beside hers; two of them never agree |
| Pluto | CASParser | **new now** |  |
| Pluto | PyPortfolioOpt | uses it |  |
| Pluto | QuantStats | does it herself | her risk figures |
| Apollo | Garmin FIT SDK | **new now** |  |
| Apollo | Wger | uses it | its exercises |
| Apollo | GPXPy | **new now** | read directly, without the package |
| Apollo | WristPy | left out | for raw sensor data of research watches |
| Artemis | ActivityWatch | does it herself | "track my app time" in Tethys |
| Artemis | Loop Habit Tracker | does it herself |  |
| Artemis | Taskwarrior | does it herself |  |
| Artemis | Kanboard | separate program |  |
| Dionysus | Jellyfin | separate program |  |
| Dionysus | Navidrome | separate program |  |
| Dionysus | Music Assistant | separate program | needs Home Assistant |
| Dionysus | Socket.IO | left out | a building block, not an ability |
| Ares | PyDecision | **new now** | real numbers with units, TOPSIS beside the weighted sum, and how firm the winner is; her decision matrix took marks only |
| Ares | PyMC | left out | heavy; "update my belief" covers the everyday case |
| Ares | Nashpy | does it herself | "game theory" |
| Ares | Transitions | left out | a building block |
| Metis | LanguageTool | left out | its public service would get your texts; the local one is a Java server |
| Metis | LibreTranslate | does it herself | translation by the local model |
| Metis | Pandoc | does it herself | her converter |
| Metis | CSL Styles | left out | thousands of journal styles; IEEE, APA and the usual ones are there |
| Orpheus | MoviePy | does it herself | on FFmpeg |
| Orpheus | FFmpeg | uses it |  |
| Orpheus | Manim | left out | needs LaTeX and Cairo; "make an animation of ..." draws in the browser instead |
| Orpheus | Piper | uses it |  |
| Oracle | Sktime | left out | your own records are too few for a large toolbox to beat the simple forecasts |
| Oracle | StatsForecast | left out | the same |
| Oracle | River | left out | the same |
| Oracle | Darts | left out | the same, and heavy |
| Tethys | Pywinauto | uses it |  |
| Tethys | PowerToys | separate program | install it if you like it; nothing to connect |
| Tethys | WinGet | uses it |  |
| Tethys | Scrcpy | **new now** |  |
| Charon | OSMnx | left out | street networks for research |
| Charon | OSRM | uses it |  |
| Charon | Geopy | does it herself |  |
| Charon | IHateMoney | does it herself | trip expenses |
| Aeolus | Home Assistant | uses it | if you run it |
| Aeolus | ESPHome | separate program | its sensors reach her through Home Assistant |
| Aeolus | Zigbee2MQTT | uses it | if you run it |
| Aeolus | Mosquitto | separate program |  |
| Soteria | Restic | does it herself | encrypted backup, opened again to check it |
| Soteria | KeePassXC | separate program | your passwords are better there than with any assistant |
| Soteria | AdGuard Home | does it herself | her filter; take AdGuard for the whole house on a computer that is always on |
| Soteria | OSQuery | does it herself | her security check |
| Demeter | Mealie | does it herself | recipes and meal plan |
| Demeter | Grocy | does it herself | pantry and what expires |
| Demeter | Recipe Scrapers | does it herself |  |
| Demeter | Open Food Facts | uses it |  |
