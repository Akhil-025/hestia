# Services on the internet and their keys

Hestia knows 158 services: 33 she had before and 125 new ones. 90 of them work right away. The others need a key, which is a kind of password a service gives you so that it can count your requests. All of them can be used for nothing; none of them wants a card or a subscription. (Zerodha is for you only if you have an account there anyway.)

This file is written by `python scripts/api_keys.py guide` from `core/api_catalogue.py`; change it there.

## In ten minutes

1. Open a terminal in Hestia's folder with its environment active, and run `pip install -r requirements.txt` once.
2. Run `python scripts/api_keys.py setup`. It goes through the 14 most useful services: it shows the steps, opens the page if you like, takes the key and tries it. Enter skips one.
3. Restart Hestia.
4. Say "test my api keys". She tells you which ones work.

You don't need them all. For most evenings these are enough: Groq, Google Gemini, OpenRouter, TinyFish, TMDB, OMDb, CricketData.

## Everyday commands

| Command | What it does |
|---|---|
| `python scripts/api_keys.py` | Shows what is connected and what waits for a key |
| `python scripts/api_keys.py set TMDB_API_KEY` | Takes a key without showing it, saves it in `.env` and tries it |
| `python scripts/api_keys.py test` | Asks every service one small thing; `test tmdb` only that one |
| `python scripts/api_keys.py remove TMDB_API_KEY` | Takes a key out again |

In the chat: "show my api keys", "how do I get a key for TMDB", "test my api keys".

## Rules worth knowing

- **Never type a key into the chat.** It would stay in the history. The script above is the place for it.
- Keys are kept in the file `.env` on your laptop. Don't send that file to anybody and don't put it on GitHub. `python scripts/vault.py put TMDB_API_KEY` keeps a key encrypted instead; Hestia looks in both places.
- A key goes only to the service it belongs to, and never into a log or an answer.
- If a key leaks, make a new one on the page of the service and delete the old one there.
- Hestia counts her requests and stops at the free limit, so nothing can cost money by accident. What is used up comes back the next day.
- To switch a service off, name it in `config/laptop_config.yaml`:

```yaml
apis:
  off: [mymemory, zenodo]
```

- Limits and pages change. If a step doesn't fit any more, the service's own page is right.

"Checked: answered" means its real answer was read on that day. "Checked: terms" means its free offer was looked up then. Without a remark, the entry follows the service's published documentation and hasn't been tried.

## The free language models

Hestia thinks on your laptop. With a free key you can also ask a much larger model on the internet:

- "ask the cloud why bearings fail" asks the first one that answers, in this order: Groq, Google Gemini, OpenRouter, Mistral, NVIDIA, Cloudflare Workers AI, SambaNova, Cohere, Hugging Face. When one has reached its limit, the next one is asked.
- "ask gemini ..." or "ask groq ..." asks only that one.

Only the words after "ask the cloud" are sent: no notes, no files, nothing from the conversation. If you also want her to use them by herself for hard questions that hold nothing about you, add this to the config:

```yaml
models:
  free:
    enabled: true
```

## Which module uses what

| Module | Services (* needs a key) |
|---|---|
| **Aeolus** | Open-Meteo, Home Assistant |
| **Apollo** | Open-Meteo, Europe PMC, Open Food Facts, USDA FoodData Central, MedlinePlus, openFDA, wger |
| **Ares** | SEC EDGAR |
| **Artemis** | holidays, Bored API |
| **Athena** | arXiv, Crossref, OpenAlex, Semantic Scholar, IEEE Xplore*, Europe PMC, Unpaywall*, CORE*, Zenodo, Wikipedia |
| **Charon** | Open-Meteo, Frankfurter, OpenStreetMap, India Post PIN codes, Countries, adsb.lol and adsbdb, Aviationstack*, TomTom*, OpenRouteService*, Open Charge Map*, Wikivoyage |
| **Chronos** | Spaceflight News, Open-Meteo, MET Norway, WeatherAPI*, OpenWeather*, Visual Crossing*, Tomorrow.io*, World Air Quality Index*, USGS Earthquakes, GDACS, Launch Library, Where the ISS is at, N2YO*, NASA, NOAA Space Weather, holidays, Nager.Date, Wikipedia |
| **Demeter** | Open Food Facts, TheMealDB and TheCocktailDB |
| **Dionysus** | TMDB*, OMDb*, TVmaze, Deezer, Audius, Last.fm*, TheAudioDB, Radio Browser, Apple Podcasts, Open Library, Google Books, Jikan, RAWG*, CheapShark, GamerPower, Open Trivia, Jokes, facts, advice and quotes, CricketData*, football-data.org*, Jolpica F1, TheMealDB and TheCocktailDB |
| **Hephaestus** | Hacker News, PVGIS, PubChem, Materials Project*, Wolfram Alpha*, Mouser*, GitHub, Stack Overflow, PyPI, npm, endoflife.date, OSV |
| **Hermes** | Google*, Todoist* |
| **Hestia** | Ollama, Groq*, Google Gemini*, OpenRouter*, Mistral*, NVIDIA*, Cloudflare Workers AI*, SambaNova*, Cohere*, Hugging Face*, Telegram*, Notion*, ntfy*, Discord*, Slack* |
| **Iris** | OpenStreetMap |
| **Metis** | Free Dictionary, Datamuse, MyMemory, Openverse, Pexels*, Pixabay*, Unsplash* |
| **Mnemosyne** | OpenStreetMap |
| **Orpheus** | Groq*, Google Gemini*, Cloudflare Workers AI*, OpenStreetMap, Hugging Face Spaces*, Pollinations, AI Horde, Microsoft Edge voices |
| **Pluto** | Yahoo Finance, MFapi.in, Gold-API, Frankfurter, CoinGecko, Coinpaprika, Razorpay IFSC, World Bank, data.gov.in*, FRED*, Finnhub*, Alpha Vantage*, Twelve Data*, Financial Modeling Prep*, SEC EDGAR, Zerodha Kite Connect* |
| **Prometheus** | DuckDuckGo, SearXNG, Tavily*, Exa*, TinyFish*, Jina Reader*, Wayback Machine, Terms of Service; Didn't Read, Status pages, IODA, Tranco, Mozilla Observatory, Wiby, Lemmy, Google Trends, Bluesky, Mastodon, Return YouTube Dislike, SponsorBlock, Google News, NewsData.io*, GNews*, The Guardian*, Currents*, Hacker News, arXiv, Semantic Scholar, Wikipedia, RDAP and DNS |
| **Soteria** | Have I Been Pwned, XposedOrNot, Pwned Passwords, CVE and EPSS, CISA exploited holes, Shodan InternetDB, RDAP and DNS, MAC Vendors, VirusTotal*, Google Safe Browsing*, URLhaus*, urlscan.io*, AbuseIPDB*, AlienVault OTX* |

The other modules (Oracle, Tethys, Hecate) work on your laptop and need no service.

## Works without a key

| Service | For | Try |
|---|---|---|
| **Web search** | | |
| [DuckDuckGo](https://duckduckgo.com) | Web search without a key; it refuses programs now and then | "search the web for hydrogen storage tanks" |
| [Wayback Machine](https://archive.org/help/wayback_api.php) | The web as it was, from the Internet Archive | "what did example.com look like in 2010" |
| [Terms of Service; Didn't Read](https://tosdr.org) | What volunteers found in the terms of a service | "what's in the terms of Spotify" |
| [Status pages](https://www.githubstatus.com/api) | Whether GitHub, Cloudflare, Discord and others are having trouble | "is github down" |
| [IODA](https://ioda.live) | Internet outages by country, from Georgia Tech | "is the internet down in India" |
| [Tranco](https://tranco-list.eu) | How much visited a site is | "is flipkart.com a real shop" |
| [Mozilla Observatory](https://developer.mozilla.org/en-US/observatory) | A second opinion on the safety of a site you audit | "audit example.com" |
| [Wiby](https://wiby.me/about/) | Small hand-made sites | "surprise me with a website" |
| [Lemmy](https://join-lemmy.org) | What people write in open forums | "what do people think about framework laptops" |
| [Google Trends](https://trends.google.com/trending?geo=IN) | What India searches for today | "what's trending on the internet" |
| [Bluesky](https://docs.bsky.app) | What is talked about there | "what is the internet talking about" |
| [Mastodon](https://docs.joinmastodon.org/methods/trends/) | Links that are passed around there | "what is the internet talking about" |
| [Return YouTube Dislike](https://returnyoutubedislike.com) | Likes and estimated dislikes of a video | "is https://youtu.be/dQw4w9WgXcQ worth watching" |
| [SponsorBlock](https://sponsor.ajay.app) | Which parts of a video are advertising | "is https://youtu.be/dQw4w9WgXcQ worth watching" |
| **News** | | |
| [Google News](https://news.google.com) | Headlines, without a key | "news about ISRO" |
| [Hacker News](https://hn.algolia.com/api) | What programmers and engineers talk about | "what's on hacker news" |
| [Spaceflight News](https://api.spaceflightnewsapi.net/v4/docs/) | News about space | "space news" |
| **Weather, sky and earth** | | |
| [Open-Meteo](https://open-meteo.com) | Weather, air quality and where towns are | "will it rain tomorrow" |
| [PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en) | A typical year of sunshine anywhere, from the European Commission | "solar panel output in Pune 5 kW tilt 20" |
| [MET Norway](https://api.met.no) | A second opinion on the weather | "do the forecasts agree for Pune tomorrow" |
| [USGS Earthquakes](https://earthquake.usgs.gov/fdsnws/event/1/) | Earthquakes of the last days | "any earthquakes near Delhi" |
| [GDACS](https://www.gdacs.org) | Cyclones, floods, earthquakes and volcanoes with a warning colour | "any disaster alerts" |
| [Launch Library](https://thespacedevs.com/llapi) | Rocket launches | "when is the next rocket launch" |
| [Where the ISS is at](https://wheretheiss.at/w/developer) | Where the space station is | "where is the ISS" |
| [NASA](https://api.nasa.gov) | Picture of the day, and asteroids that pass by (more with a key) | "show me NASA's picture of the day" |
| [NOAA Space Weather](https://www.swpc.noaa.gov) | Solar storms | "is there a solar storm" |
| [Nager.Date](https://date.nager.at) | Public holidays abroad, if the package is missing | "holidays in France this year" |
| **Money** | | |
| [Yahoo Finance](https://finance.yahoo.com) | Share prices in India and abroad | "price of TCS" |
| [MFapi.in](https://www.mfapi.in) | Value and past returns of every Indian mutual fund | "nav of parag parikh flexi cap" |
| [Gold-API](https://gold-api.com) | World price of gold and silver | "gold price today" |
| [Frankfurter](https://frankfurter.dev) | Exchange rates of the European Central Bank | "convert 100 dollars to rupees" |
| [CoinGecko](https://www.coingecko.com/en/api) | Crypto prices in rupees | "price of bitcoin" |
| [Coinpaprika](https://api.coinpaprika.com) | Crypto prices when CoinGecko is busy |  |
| [Razorpay IFSC](https://ifsc.razorpay.com) | The bank branch behind an IFSC code | "which branch is SBIN0000300" |
| [World Bank](https://datahelpdesk.worldbank.org/knowledgebase/topics/125589) | Inflation, growth and other figures of every country | "inflation in India" |
| [SEC EDGAR](https://www.sec.gov/edgar) | Reports of American companies | "why did my Apple shares move" |
| **Research** | | |
| [arXiv](https://info.arxiv.org/help/api) | Preprints | "search arxiv for fuel cell degradation" |
| [Crossref](https://www.crossref.org) | Checks that references are real | "check the references in my report" |
| [OpenAlex](https://openalex.org/settings/api) | 250 million papers and who cites them (more with a key) | "find scientific papers on membrane humidity" |
| [Semantic Scholar](https://www.semanticscholar.org/product/api#api-key-form) | Papers with short summaries (more with a key) | "search semantic scholar for bipolar plates" |
| [Europe PMC](https://europepmc.org/RestfulWebService) | Free full texts in the life sciences and materials | "find a free copy of 10.3390/membranes16110382" |
| [Zenodo](https://developers.zenodo.org) | Measured data and code that go with papers | "find datasets about PEM fuel cells" |
| [Wikipedia](https://www.mediawiki.org/wiki/Wikimedia_REST_API) | The first lines of an article, and what happened on a day | "wikipedia Stirling engine" |
| **Engineering and code** | | |
| [PubChem](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest) | Formula, molar mass, boiling point and hazards of a substance | "properties of methanol" |
| [GitHub](https://github.com/settings/personal-access-tokens/new) | Your notifications and issues, and facts about a project (more with a key) | "my github notifications" |
| [Stack Overflow](https://api.stackexchange.com) | Answers to programming questions | "stack overflow merge two dataframes" |
| [PyPI](https://pypi.org) | The newest version of a Python package | "latest version of numpy" |
| [npm](https://www.npmjs.com) | The newest version of a JavaScript package | "latest version of react on npm" |
| [endoflife.date](https://endoflife.date) | How long a program is still kept safe | "is python 3.10 still supported" |
| [OSV](https://osv.dev) | Known holes in your project's packages | "check the dependencies of my project" |
| **Films, music, books and games** | | |
| [TVmaze](https://www.tvmaze.com/api) | When the next episode comes | "when is the next episode of Severance" |
| [Deezer](https://developers.deezer.com/api) | Finds songs, charts, an artist's best songs and similar artists; plays 30 seconds of each | "top songs of Arijit Singh" |
| [Audius](https://docs.audius.org) | Whole tracks, free to hear, mostly from independent artists | "find some free lofi music" |
| [TheAudioDB](https://www.theaudiodb.com) | About an artist, when Deezer has nothing |  |
| [Radio Browser](https://www.radio-browser.info) | 40,000 radio stations | "find the radio station mirchi" |
| [Apple Podcasts](https://performance-partners.apple.com/search-api) | Podcasts | "find a podcast about engineering" |
| [Open Library](https://openlibrary.org/developers/api) | Author, year, length and rating of a book | "look up the book Project Hail Mary" |
| [Google Books](https://developers.google.com/books) | What a book is about |  |
| [Jikan](https://jikan.moe) | Anime, from MyAnimeList | "look up the anime Frieren" |
| [CheapShark](https://apidocs.cheapshark.com) | The cheapest shop for a game | "cheapest price for the game Hades" |
| [GamerPower](https://www.gamerpower.com/api-read) | Games that are free to keep right now | "free games this week" |
| [Open Trivia](https://opentdb.com) | Quiz questions, in the chat and in the party room | "play trivia about science" |
| [Jokes, facts, advice and quotes](https://icanhazdadjoke.com/api) | icanhazdadjoke, Useless Facts, Advice Slip and ZenQuotes | "tell me a fun fact" |
| [Bored API](https://bored-api.appbrewery.com) | Ideas for something to do | "I'm bored" |
| **Sport** | | |
| [Jolpica F1](https://github.com/jolpica/jolpica-f1) | Formula 1: next race, last result and points | "f1 standings" |
| **Travel and places** | | |
| [OpenStreetMap](https://nominatim.org) | Addresses, places near you and routes | "chemists near me" |
| [India Post PIN codes](http://www.postalpincode.in/Api-Details) | The area behind a PIN code, and the other way round | "which area is 411058" |
| [adsb.lol and adsbdb](https://api.adsb.lol/docs) | Where an aircraft is right now | "where is flight AI101" |
| [Wikivoyage](https://en.wikivoyage.org) | What to see somewhere | "things to do in Hampi" |
| **Food and health** | | |
| [Open Food Facts](https://world.openfoodfacts.org) | Packaged food by name or barcode | "what is in barcode 8901058851298" |
| [USDA FoodData Central](https://fdc.nal.usda.gov/api-key-signup) | Measured nutrients of plain food (more with a key) | "look up paneer in the food database" |
| [MedlinePlus](https://medlineplus.gov/about/developers/webservices/) | What an illness is, in plain words, from the US National Library of Medicine | "what are the symptoms of dengue" |
| [openFDA](https://open.fda.gov/apis/) | What the American label of a medicine says | "what does the label of ibuprofen say" |
| [wger](https://wger.de/en/software/api) | Exercises for a muscle | "suggest an exercise for legs" |
| [TheMealDB and TheCocktailDB](https://www.themealdb.com/api.php) | Recipes and drinks | "suggest something to cook" |
| **Words and pictures** | | |
| [Free Dictionary](https://dictionaryapi.dev) | What a word means and how it is said | "define torque" |
| [Datamuse](https://www.datamuse.com/api/) | Other words for a word | "synonyms for robust" |
| [MyMemory](https://mymemory.translated.net/doc/spec.php) | Translations of short sentences | "quick translation of good morning into Hindi" |
| [Openverse](https://api.openverse.org) | Pictures you may use, with who made them | "find a free photo of a wind turbine" |
| **Security** | | |
| [Have I Been Pwned](https://haveibeenpwned.com/API/v3) | Which companies lost their customers' data | "was Adobe breached" |
| [XposedOrNot](https://xposedornot.com/api_doc) | Whether your e-mail address stands in a leak | "watch me@example.com for leaks" |
| [Pwned Passwords](https://haveibeenpwned.com/Passwords) | Whether a password stands in leaked lists | "check the passwords in passwords.csv" |
| [CVE and EPSS](https://www.cve.org) | What a security hole is and how likely it is to be used | "what is CVE-2024-3094" |
| [CISA exploited holes](https://www.cisa.gov/known-exploited-vulnerabilities-catalog) | Holes that criminals use right now | "which security holes are being exploited" |
| [Shodan InternetDB](https://internetdb.shodan.io) | What the internet can see at an address | "check the address 1.1.1.1" |
| [RDAP and DNS](https://about.rdap.org) | How old a website's name is, and where it leads | "how old is the domain example.com" |
| [MAC Vendors](https://macvendors.com/api) | Who made a device in your network | "who makes 44:38:39:ff:ef:57" |
| **Songs, voices, pictures and films** | | |
| [Pollinations](https://github.com/pollinations/pollinations) | Pictures and short texts without a key | "paint a picture of a lighthouse in a storm" |
| [AI Horde](https://aihorde.net/register) | Pictures from volunteers' graphics cards, without a key (more with a key) |  |
| [Microsoft Edge voices](https://github.com/rany2/edge-tts) | Hundreds of voices in more than 70 languages, among them Hindi, Marathi, Tamil, Telugu and Bengali | "say good morning in an old man's voice" |

What each of them gets to see, and remarks:

- **DuckDuckGo** (Prometheus): what you ask about. Limit: no fixed limit.
- **Wayback Machine** (Prometheus): the address you ask about. Keeping a page there is public, so I ask first.
- **Terms of Service; Didn't Read** (Prometheus): the name of the service. Checked: answered 27 Dec 2026.
- **Status pages** (Prometheus): nothing about you. Checked: answered 27 Dec 2026.
- **IODA** (Prometheus): the country. Checked: answered 27 Dec 2026.
- **Tranco** (Prometheus): the name of the site. Limit: one request a second. Checked: answered 27 Dec 2026.
- **Mozilla Observatory** (Prometheus): the name of the site.
- **Wiby** (Prometheus): what you ask about. Checked: answered 27 Dec 2026.
- **Lemmy** (Prometheus): what you ask about. Checked: answered 27 Dec 2026.
- **Google Trends** (Prometheus): nothing about you. Checked: answered 27 Dec 2026.
- **Bluesky** (Prometheus): nothing about you. Checked: answered 27 Dec 2026.
- **Mastodon** (Prometheus): nothing about you. Checked: answered 27 Dec 2026.
- **Return YouTube Dislike** (Prometheus): the video. Limit: 100 a minute, 10,000 a day. Checked: answered 27 Dec 2026.
- **SponsorBlock** (Prometheus): the video.
- **Google News** (Prometheus): what you ask about.
- **Hacker News** (Hephaestus, Prometheus): nothing about you. Checked: answered 27 Dec 2026.
- **Spaceflight News** (Chronos): nothing about you. Checked: answered 27 Dec 2026.
- **Open-Meteo** (Chronos, Charon, Aeolus, Apollo): the coordinates of the place. Limit: 10,000 requests a day.
- **PVGIS** (Hephaestus): the coordinates of the place, to about 1 km. Limit: 30 requests a second.
- **MET Norway** (Chronos): the coordinates of the place, to about 1 km.
- **USGS Earthquakes** (Chronos): the coordinates of the place. Checked: answered 27 Dec 2026.
- **GDACS** (Chronos): nothing about you.
- **Launch Library** (Chronos): nothing about you. Limit: 15 requests an hour. Checked: answered 27 Dec 2026.
- **Where the ISS is at** (Chronos): nothing about you. Checked: answered 27 Dec 2026.
- **NASA** (Chronos): nothing about you. Limit: 1,000 requests an hour with your own key. Didn't answer when it was tried on 27 December 2026.
- **NOAA Space Weather** (Chronos): nothing about you. Checked: answered 27 Dec 2026.
- **Nager.Date** (Chronos): the country and year. It has no data for India, so Indian holidays never worked with it. The package above replaces it.
- **Yahoo Finance** (Pluto): what you ask about. Not an official service; it refuses at times.
- **MFapi.in** (Pluto): the name of the fund, never how much you have. Checked: answered 27 Dec 2026.
- **Gold-API** (Pluto): nothing about you. Checked: answered 27 Dec 2026.
- **Frankfurter** (Pluto, Charon): the two currencies. Checked: answered 27 Dec 2026.
- **CoinGecko** (Pluto): the name of the coin. Limit: a few requests a minute without a key. Checked: answered 27 Dec 2026.
- **Coinpaprika** (Pluto): the name of the coin. Checked: answered 27 Dec 2026.
- **Razorpay IFSC** (Pluto): the IFSC code, never an account number. Checked: answered 27 Dec 2026.
- **World Bank** (Pluto): the country. Checked: answered 27 Dec 2026.
- **SEC EDGAR** (Pluto, Ares): the company.
- **arXiv** (Athena, Prometheus): what you ask about.
- **Crossref** (Athena): what you ask about.
- **OpenAlex** (Athena): what you ask about. Limit: about 100 searches a day without a key, ten times as many with one. Checked: answered 27 Dec 2026.
- **Semantic Scholar** (Athena, Prometheus): what you ask about.
- **Europe PMC** (Athena, Apollo): what you ask about. Checked: answered 27 Dec 2026.
- **Zenodo** (Athena): what you ask about. Checked: answered 27 Dec 2026.
- **Wikipedia** (Athena, Chronos, Prometheus): what you ask about. Checked: answered 27 Dec 2026.
- **PubChem** (Hephaestus): what you ask about. Checked: answered 27 Dec 2026.
- **GitHub** (Hephaestus): what you ask about. Limit: 60 requests an hour without a token, 5,000 with one.
- **Stack Overflow** (Hephaestus): what you ask about. Limit: 300 requests a day.
- **PyPI** (Hephaestus): the name of the package. Checked: answered 27 Dec 2026.
- **npm** (Hephaestus): the name of the package. Checked: answered 27 Dec 2026.
- **endoflife.date** (Hephaestus): the name of the program. Checked: answered 27 Dec 2026.
- **OSV** (Hephaestus): package names and versions.
- **TVmaze** (Dionysus): what you ask about. Checked: answered 27 Dec 2026.
- **Deezer** (Dionysus): what you ask about. Limit: 50 requests in 5 seconds. Takes the place of Spotify. For the whole song Hestia adds a link to YouTube Music. Checked: answered 27 Dec 2026.
- **Audius** (Dionysus): what you ask about. Checked: answered 27 Dec 2026.
- **TheAudioDB** (Dionysus): what you ask about.
- **Radio Browser** (Dionysus): what you ask about. Checked: answered 27 Dec 2026.
- **Apple Podcasts** (Dionysus): what you ask about. Limit: about 20 requests a minute. Checked: answered 27 Dec 2026.
- **Open Library** (Dionysus): what you ask about. Checked: answered 27 Dec 2026.
- **Google Books** (Dionysus): what you ask about.
- **Jikan** (Dionysus): what you ask about. Didn't answer when it was tried on 27 December 2026; it does that now and then.
- **CheapShark** (Dionysus): what you ask about. Checked: answered 27 Dec 2026.
- **GamerPower** (Dionysus): nothing about you.
- **Open Trivia** (Dionysus): nothing about you. Limit: one request in 5 seconds. Checked: answered 27 Dec 2026.
- **Jokes, facts, advice and quotes** (Dionysus): nothing about you. Checked: answered 27 Dec 2026.
- **Bored API** (Artemis): nothing about you. Checked: answered 27 Dec 2026.
- **Jolpica F1** (Dionysus): nothing about you. Limit: 500 requests an hour. Checked: answered 27 Dec 2026.
- **OpenStreetMap** (Charon, Iris, Mnemosyne, Orpheus): the address or your coordinates.
- **India Post PIN codes** (Charon): the PIN code or place. Checked: answered 27 Dec 2026.
- **adsb.lol and adsbdb** (Charon): the flight number. Checked: answered 27 Dec 2026.
- **Wikivoyage** (Charon): the place.
- **Open Food Facts** (Apollo, Demeter): the product. Limit: 10 searches a minute. Checked: answered 27 Dec 2026.
- **USDA FoodData Central** (Apollo): the food, never your diary. Limit: 1,000 requests an hour with your own key.
- **MedlinePlus** (Apollo): the name of the illness. Checked: answered 27 Dec 2026.
- **openFDA** (Apollo): the name of the medicine. Limit: 1,000 requests a day.
- **wger** (Apollo): the muscle. Its old address is gone; Hestia now uses the new one. Checked: answered 27 Dec 2026.
- **TheMealDB and TheCocktailDB** (Dionysus, Demeter): the dish, the ingredient or the kind of cooking.
- **Free Dictionary** (Metis): the word. Checked: answered 27 Dec 2026.
- **Datamuse** (Metis): the word. Limit: 100,000 requests a day. Checked: answered 27 Dec 2026.
- **MyMemory** (Metis): the sentence, so nothing private. Limit: 5,000 characters a day. Checked: answered 27 Dec 2026.
- **Openverse** (Metis): what you ask about. Limit: 200 requests a day. Showed a security page instead of an answer when it was tried on 27 December 2026. If it does that to Hestia too, one of the three with a key is the way.
- **Have I Been Pwned** (Soteria): the name of the company, never your e-mail address. Looking up an e-mail address by program costs money, so Hestia doesn't. Do that by hand on the site. Checked: answered 27 Dec 2026.
- **XposedOrNot** (Soteria): the e-mail addresses that you want watched, after a yes. Limit: 1 request a second. Checked: answered 27 Dec 2026.
- **Pwned Passwords** (Soteria): five characters of a password's fingerprint, which thousands of others share; never the password. Checked: answered 27 Dec 2026.
- **CVE and EPSS** (Soteria): the number of the hole. Checked: answered 27 Dec 2026.
- **CISA exploited holes** (Soteria): nothing about you.
- **Shodan InternetDB** (Soteria): the address. Checked: answered 27 Dec 2026.
- **RDAP and DNS** (Soteria, Prometheus): the name of the site. Checked: answered 27 Dec 2026.
- **MAC Vendors** (Soteria): the first half of the device's address. Limit: 1,000 requests a day. Checked: answered 27 Dec 2026.
- **Pollinations** (Orpheus): what the picture should show, or the writing task. Limit: one picture in 45 seconds, 768 pixels wide, with their small mark. Checked: answered 27 Dec 2026.
- **AI Horde** (Orpheus): what the picture should show; a volunteer's computer sees it. Limit: slow when many are waiting. Checked: answered 27 Dec 2026.
- **Microsoft Edge voices** (Orpheus): the words that are spoken. The reading voice of the Edge browser, through the package edge-tts. It isn't an official service for programs, so it can stop; then the voice of your own computer takes over.

## In your own house

#### Ollama

Hestia's own language model, on your laptop. Say "why is the sky blue".

1. Open <https://ollama.com/download>.
2. Install Ollama.
3. Run `ollama pull mistral`.

Used by Hestia. It gets to see: nothing leaves the laptop.

#### SearXNG

Your own search engine at home, if you run one.

1. Open <https://docs.searxng.org/admin/installation-docker.html>.
2. Run it with Docker on your laptop or hub.
3. In its settings.yml, add json under search: formats.
4. Put its address into the config as prometheus.navigator.searxng_url.

Used by Prometheus. It gets to see: nothing goes to anybody under your name.

#### holidays (a package, not a service)

Public holidays in India and 200 other countries, without the internet. It comes with `pip install -r requirements.txt`. Say "is 26 January a holiday".

#### Countries (a file, not a service)

Capital, currency, languages and neighbours of a country, without the internet. Say "facts about Bhutan". Takes the place of REST Countries, which has switched off the address Hestia used.

#### Home Assistant

Lamps, plugs, TV and sensors at home. Say "turn off the bedroom light".

1. Open <https://www.home-assistant.io/installation/>.
2. In Home Assistant, press your name at the bottom left, then Security.
3. Under Long-lived access tokens, press Create token.
4. Put the token in .env and the address in the config as aeolus.homes. The full story is in docs/DEVICES.md.
5. Run `python scripts/api_keys.py set HOME_ASSISTANT_TOKEN` and paste it.

Used by Aeolus. It gets to see: nothing leaves your house.

## Services with a key, step by step

The first step is always the page to open; the last one saves the key.

### Language models

#### Groq

Very fast answers from a large open model. Say "ask the cloud why bearings fail".

1. Open <https://console.groq.com/keys>.
2. Sign in with Google, GitHub or e-mail.
3. Open API Keys, then Create API Key.
4. Copy the key at once; it is shown only one time.
5. Run `python scripts/api_keys.py set GROQ_API_KEY` and paste it.

Used by Hestia and Orpheus. Free: about 1,000 questions a day, no card. It gets to see: the question, with public facts that Hestia added with "ask the cloud". Checked: terms read Dec 2026.

#### Google Gemini

Google's model with a large memory. Say "ask gemini to explain entropy".

1. Open <https://aistudio.google.com/apikey>.
2. Sign in with a Google account.
3. Press Create API key and choose or make a project.
4. Copy the key. Don't switch on billing: without it you stay on the free tier.
5. Run `python scripts/api_keys.py set GEMINI_API_KEY` and paste it.

Used by Hestia and Orpheus. Free: a free daily amount that Google shows in AI Studio, no card. It gets to see: the question, with public facts that Hestia added; outside Europe Google may use free-tier questions to improve its products. Checked: terms read Dec 2026.

#### OpenRouter

Many free models behind one key. Say "ask the cloud to compare FEA solvers".

1. Open <https://openrouter.ai/settings/keys>.
2. Sign in.
3. Press Create Key, give it a name, leave the credit limit empty.
4. Copy the key.
5. Run `python scripts/api_keys.py set OPENROUTER_API_KEY` and paste it.

Used by Hestia. Free: 50 questions a day, 20 a minute, no card. It gets to see: the question, with public facts that Hestia added; the rules depend on who runs the model. Checked: terms read Dec 2026.

#### Mistral

The larger sisters of your local Mistral. Say "ask mistral to check this argument".

1. Open <https://console.mistral.ai/api-keys>.
2. Make an account; it asks for a phone number.
3. Choose the free plan.
4. Open API Keys, then Create new key.
5. In the privacy settings, switch off training on your data.
6. Run `python scripts/api_keys.py set MISTRAL_API_KEY` and paste it.

Used by Hestia. Free: a monthly free amount, no card. It gets to see: the question, with public facts that Hestia added; used for training unless you switch that off. Checked: terms read Dec 2026.

#### NVIDIA

Large open models on NVIDIA's servers. Say "ask the cloud about turbulence models".

1. Open <https://build.nvidia.com>.
2. Sign in and confirm your phone number.
3. Open any model and press Get API Key.
4. Copy the key; it starts with nvapi-.
5. Run `python scripts/api_keys.py set NVIDIA_API_KEY` and paste it.

Used by Hestia. Free: free within limits NVIDIA doesn't publish, no card. It gets to see: the question, with public facts that Hestia added. Checked: terms read Dec 2026.

#### Cloudflare Workers AI

Open models, not used for training. Say "ask the cloud to summarise Bernoulli".

1. Open <https://dash.cloudflare.com/profile/api-tokens>.
2. Make a free account.
3. Press Create Token and take the template Workers AI.
4. The account ID is on the Workers & Pages page, on the right.
5. Run `python scripts/api_keys.py set CLOUDFLARE_API_TOKEN CLOUDFLARE_ACCOUNT_ID` and paste them one after the other.

Used by Hestia and Orpheus. Free: 10,000 units a day, no card. It gets to see: the question, with public facts that Hestia added. Checked: terms read Dec 2026.

#### SambaNova

A spare for the others.

1. Open <https://cloud.sambanova.ai/apis>.
2. Sign in.
3. Press Create API Key.
4. Run `python scripts/api_keys.py set SAMBANOVA_API_KEY` and paste it.

Used by Hestia. Free: 20 questions a day, no card. It gets to see: the question, with public facts that Hestia added. Checked: terms read Dec 2026.

#### Cohere

Another spare.

1. Open <https://dashboard.cohere.com/api-keys>.
2. Sign in; a trial key is already there.
3. Copy it.
4. Run `python scripts/api_keys.py set COHERE_API_KEY` and paste it.

Used by Hestia. Free: 1,000 questions a month. It gets to see: the question, with public facts that Hestia added. Checked: terms read Dec 2026.

#### Hugging Face

Open models, and downloads that need an account.

1. Open <https://huggingface.co/settings/tokens>.
2. Sign in.
3. Press Create new token and choose Read.
4. Copy the token.
5. Run `python scripts/api_keys.py set HF_TOKEN` and paste it.

Used by Hestia. Free: its language models are no longer free since late 2026; the token is worth having for songs and films (Hugging Face Spaces). It gets to see: the question, with public facts that Hestia added. Checked: terms read Dec 2026.

### Web search

#### Tavily

Web search made for assistants; asked first. Say "search the web for PEM electrolyser prices".

1. Open <https://app.tavily.com/home>.
2. Sign in.
3. The key is on the first page; copy it. It starts with tvly-.
4. Run `python scripts/api_keys.py set TAVILY_API_KEY` and paste it.

Used by Prometheus. Free: 1,000 searches a month, no card. It gets to see: what you ask about. Checked: terms read Dec 2026.

#### Exa

Search by meaning; good for technical questions. Say "search the web for papers like this one".

1. Open <https://dashboard.exa.ai/api-keys>.
2. Sign in.
3. Press Create New Key and copy it.
4. Run `python scripts/api_keys.py set EXA_API_KEY` and paste it.

Used by Prometheus. Free: $10 of free use a month, about 2,500 plain searches, no card. It gets to see: what you ask about. Checked: terms read Dec 2026.

#### TinyFish

Web search with the largest free amount.

1. Open <https://agent.tinyfish.ai/api-keys>.
2. Sign up.
3. Create a key on that page and copy it.
4. Run `python scripts/api_keys.py set TINYFISH_API_KEY` and paste it.

Used by Prometheus. Free: 500 searches an hour, 30 a minute, no monthly end, no card. It gets to see: what you ask about. Checked: terms read Dec 2026.

#### Jina Reader

Reads web pages that only appear with JavaScript.

1. Open <https://jina.ai/reader>.
2. Open the page and press API; a key is shown at once.
3. Copy it. Hestia uses the reader only when this key is there, because it learns which pages you read.
4. Run `python scripts/api_keys.py set JINA_API_KEY` and paste it.

Used by Prometheus. Free: far above what you need. It gets to see: the address of the page.

### News

#### NewsData.io

News with Indian sources, 12 hours behind. Say "headlines from every source about batteries".

1. Open <https://newsdata.io/register>.
2. Register.
3. The key is on the dashboard.
4. Run `python scripts/api_keys.py set NEWSDATA_API_KEY` and paste it.

Used by Prometheus. Free: 200 requests a day, no card. It gets to see: what you ask about. Checked: terms read Dec 2026.

#### GNews

News search, 12 hours behind.

1. Open <https://gnews.io/register>.
2. Register and confirm your e-mail.
3. The key is on the dashboard.
4. Run `python scripts/api_keys.py set GNEWS_API_KEY` and paste it.

Used by Prometheus. Free: 100 requests a day, no card. It gets to see: what you ask about. Checked: terms read Dec 2026.

#### The Guardian

Everything the Guardian has written.

1. Open <https://open-platform.theguardian.com/access/>.
2. Choose Register for a developer key.
3. Fill in the form ("personal project"); the key comes by e-mail.
4. Run `python scripts/api_keys.py set GUARDIAN_API_KEY` and paste it.

Used by Prometheus. Free: 500 requests a day. It gets to see: what you ask about. Checked: terms read Dec 2026.

#### Currents

News without delay.

1. Open <https://currentsapi.services/en/register>.
2. Register.
3. Copy the key from your profile.
4. Run `python scripts/api_keys.py set CURRENTS_API_KEY` and paste it.

Used by Prometheus. Free: 250 requests a day, no card. It gets to see: what you ask about. Checked: terms read Dec 2026.

### Weather, sky and earth

#### WeatherAPI

A third opinion, with the chance of rain.

1. Open <https://www.weatherapi.com/signup.aspx>.
2. Sign up and confirm your e-mail.
3. The key is on the dashboard. New accounts start with a trial of the paid plan and fall back to the free one.
4. Run `python scripts/api_keys.py set WEATHERAPI_KEY` and paste it.

Used by Chronos. Free: a free monthly amount far above what you need, no card. It gets to see: the coordinates of the place.

#### OpenWeather

A fourth opinion.

1. Open <https://home.openweathermap.org/users/sign_up>.
2. Sign up and confirm your e-mail.
3. Open API keys and copy the default one.
4. Wait: a new key works after up to two hours.
5. Don't subscribe to One Call 3.0; that needs a card and Hestia doesn't use it.
6. Run `python scripts/api_keys.py set OPENWEATHER_API_KEY` and paste it.

Used by Chronos. Free: 1,000 requests a day. It gets to see: the coordinates of the place.

#### Visual Crossing

A fifth opinion.

1. Open <https://www.visualcrossing.com/sign-up>.
2. Sign up.
3. Open Account; the key is there.
4. Run `python scripts/api_keys.py set VISUALCROSSING_API_KEY` and paste it.

Used by Chronos. Free: 1,000 records a day. It gets to see: the coordinates of the place.

#### Tomorrow.io

A sixth opinion.

1. Open <https://app.tomorrow.io/signup>.
2. Sign up.
3. Open Development, then API Keys.
4. Run `python scripts/api_keys.py set TOMORROW_API_KEY` and paste it.

Used by Chronos. Free: 500 requests a day, 25 an hour. It gets to see: the coordinates of the place.

#### World Air Quality Index

What the nearest official air station measures. Say "what does the air station in Pune say".

1. Open <https://aqicn.org/data-platform/token/>.
2. Enter your name and e-mail.
3. Open the link in the e-mail; the token is on that page.
4. Run `python scripts/api_keys.py set WAQI_TOKEN` and paste it.

Used by Chronos. Free: far above what you need. It gets to see: the coordinates of the place.

#### N2YO

When you can see the space station from your roof. Say "when can I see the ISS".

1. Open <https://www.n2yo.com/login/register/>.
2. Register and confirm your e-mail.
3. Open your profile, scroll down and press Generate API key.
4. Run `python scripts/api_keys.py set N2YO_API_KEY` and paste it.

Used by Chronos. Free: 100 pass forecasts an hour. It gets to see: your coordinates, to about 1 km.

#### NASA

Picture of the day, and asteroids that pass by. Say "show me NASA's picture of the day".

1. Open <https://api.nasa.gov>.
2. Works with NASA's shared demonstration key, 50 requests a day.
3. For your own, fill in name and e-mail on the page; the key is shown at once.
4. Run `python scripts/api_keys.py set NASA_API_KEY` and paste it.

Used by Chronos. Free: 1,000 requests an hour with your own key. It gets to see: nothing about you. Didn't answer when it was tried on 27 December 2026.

### Money

#### data.gov.in

Daily vegetable and grain prices in Indian markets. Say "mandi price of tomato in Maharashtra".

1. Open <https://www.data.gov.in/user/register>.
2. Register with your e-mail or phone.
3. Sign in, open My Account; the key is there under API Key.
4. Run `python scripts/api_keys.py set DATA_GOV_IN_API_KEY` and paste it.

Used by Pluto. Free: far above what you need. It gets to see: the crop and state.

#### FRED

American interest rates and inflation for Pluto's outlook.

1. Open <https://fredaccount.stlouisfed.org/apikeys>.
2. Make an account.
3. Press Request API Key and write one sentence about what for.
4. Copy the key.
5. Run `python scripts/api_keys.py set FRED_API_KEY` and paste it.

Used by Pluto. Free: 120 requests a minute. It gets to see: nothing about you.

#### Finnhub

American companies: price, news, what analysts say. Say "tell me about the company Apple".

1. Open <https://finnhub.io/register>.
2. Register.
3. The key is on the dashboard.
4. Run `python scripts/api_keys.py set FINNHUB_API_KEY` and paste it.

Used by Pluto. Free: 60 requests a minute; Indian shares aren't in the free plan. It gets to see: the company, never what you own.

#### Alpha Vantage

Key figures of a company.

1. Open <https://www.alphavantage.co/support/#api-key>.
2. Fill in the short form.
3. The key is shown at once; write it down, it isn't sent by e-mail.
4. Run `python scripts/api_keys.py set ALPHAVANTAGE_API_KEY` and paste it.

Used by Pluto. Free: 25 requests a day. It gets to see: the company, never what you own. Checked: terms read Dec 2026.

#### Twelve Data

Prices when the others are used up.

1. Open <https://twelvedata.com/register>.
2. Register.
3. Open API Keys on the dashboard.
4. Run `python scripts/api_keys.py set TWELVEDATA_API_KEY` and paste it.

Used by Pluto. Free: 800 requests a day, 8 a minute. It gets to see: the company, never what you own. Checked: terms read Dec 2026.

#### Financial Modeling Prep

Company profiles.

1. Open <https://site.financialmodelingprep.com/register>.
2. Register.
3. The key is on the dashboard.
4. Run `python scripts/api_keys.py set FMP_API_KEY` and paste it.

Used by Pluto. Free: 250 requests a day. It gets to see: the company, never what you own. Checked: terms read Dec 2026.

#### Zerodha Kite Connect

Your holdings, straight from the broker. Say "sync my broker".

1. Open <https://developers.kite.trade>.
2. Sign in with your Zerodha account and make an app of the type Personal.
3. Copy the API key to .env.
4. The access token has to be made anew every morning; set it only for the day.
5. Run `python scripts/api_keys.py set KITE_API_KEY KITE_ACCESS_TOKEN` and paste them one after the other.

Used by Pluto. Free: the Personal type is free and has no live prices. It gets to see: your login; it is your broker.

### Research

#### OpenAlex

250 million papers and who cites them. Say "find scientific papers on membrane humidity".

1. Open <https://openalex.org/settings/api>.
2. Make an account; it takes half a minute.
3. Copy the key from that page.
4. Run `python scripts/api_keys.py set OPENALEX_API_KEY` and paste it.

Used by Athena. Free: about 100 searches a day without a key, ten times as many with one. It gets to see: what you ask about. Checked: answered 27 Dec 2026.

#### Semantic Scholar

Papers with short summaries. Say "search semantic scholar for bipolar plates".

1. Open <https://www.semanticscholar.org/product/api#api-key-form>.
2. Works without a key, but is often busy.
3. For your own, fill in the form; the answer can take days.
4. Run `python scripts/api_keys.py set SEMANTIC_SCHOLAR_API_KEY` and paste it.

Used by Athena and Prometheus. It gets to see: what you ask about.

#### IEEE Xplore

New IEEE papers on your subjects. Say "watch for new IEEE papers on UAV power".

1. Open <https://developer.ieee.org/member/register>.
2. Register.
3. Request a key for Metadata Search; somebody approves it on a working day.
4. Run `python scripts/api_keys.py set IEEE_API_KEY` and paste it.

Used by Athena. Free: 200 requests a day. It gets to see: what you ask about.

#### Unpaywall

A legal free copy of a paper. Say "find a free copy of 10.1016/j.jpowsour.2020.228869".

1. Open <https://unpaywall.org/products/api>.
2. No account. Your e-mail address is the key; put it in .env.
3. Run `python scripts/api_keys.py set UNPAYWALL_EMAIL` and paste it.

Used by Athena. Free: 100,000 requests a day. It gets to see: the DOI and your e-mail address.

#### CORE

300 million free papers.

1. Open <https://core.ac.uk/services/api#form>.
2. Fill in the form as a personal user; the key comes by e-mail.
3. Run `python scripts/api_keys.py set CORE_API_KEY` and paste it.

Used by Athena. Free: 1,000 requests a day. It gets to see: what you ask about.

### Engineering and code

#### Materials Project

Calculated density, stiffness and band gap of crystals. Say "materials project LiFePO4".

1. Open <https://next-gen.materialsproject.org/api>.
2. Sign in with Google, GitHub or ORCID.
3. The key is on the API page.
4. Run `python scripts/api_keys.py set MP_API_KEY` and paste it.

Used by Hephaestus. It gets to see: what you ask about.

#### Wolfram Alpha

Exact answers to calculations and facts. Say "ask wolfram the moment of inertia of a hollow sphere".

1. Open <https://developer.wolframalpha.com>.
2. Sign in with a Wolfram ID.
3. Press Get an App ID, choose LLM API.
4. Copy the App ID.
5. Run `python scripts/api_keys.py set WOLFRAM_APP_ID` and paste it.

Used by Hephaestus. Free: 2,000 questions a month. It gets to see: what you ask about.

#### Mouser

Electronic parts: price, stock and data sheet. Say "find the part STM32F103".

1. Open <https://www.mouser.com/api-search/>.
2. Make a My Mouser account.
3. Fill in the Search API form; the key comes by e-mail.
4. Run `python scripts/api_keys.py set MOUSER_API_KEY` and paste it.

Used by Hephaestus. Free: 1,000 requests a day. It gets to see: what you ask about.

#### GitHub

Your notifications and issues, and facts about a project. Say "my github notifications".

1. Open <https://github.com/settings/personal-access-tokens/new>.
2. Facts about public projects work without a token.
3. For your notifications: Settings, Developer settings, Personal access tokens, Tokens (classic), Generate new token.
4. Tick only notifications and, for private repositories, repo. Set an end date.
5. Run `python scripts/api_keys.py set GITHUB_TOKEN` and paste it.

Used by Hephaestus. Free: 60 requests an hour without a token, 5,000 with one. It gets to see: what you ask about.

### Films, music, books and games

#### TMDB

Where a film or series can be streamed in India, and what is popular. Say "where can I watch Interstellar".

1. Open <https://www.themoviedb.org/settings/api>.
2. Make an account and confirm your e-mail.
3. Open Settings, API, and press Create; choose Personal.
4. Fill in the form.
5. Copy the line called API Key, not the long Read Access Token.
6. Run `python scripts/api_keys.py set TMDB_API_KEY` and paste it.

Used by Dionysus. Free: about 40 requests a second. It gets to see: what you ask about. Streaming places come from JustWatch.

#### OMDb

Ratings, genre and director of a film. Say "recommend a movie for tonight".

1. Open <https://www.omdbapi.com/apikey.aspx>.
2. Choose FREE and enter your e-mail.
3. Open the link in the e-mail, or the key doesn't work.
4. Run `python scripts/api_keys.py set OMDB_API_KEY` and paste it.

Used by Dionysus. Free: 1,000 requests a day. It gets to see: what you ask about.

#### Last.fm

Artists that sound alike, from what people really play; without it Deezer answers. Say "artists like Prateek Kuhad".

1. Open <https://www.last.fm/api/account/create>.
2. Make an account.
3. Fill in the form; leave the callback address empty.
4. Copy the API key, not the shared secret.
5. Run `python scripts/api_keys.py set LASTFM_API_KEY` and paste it.

Used by Dionysus. It gets to see: what you ask about.

#### RAWG

Facts about a computer game. Say "tell me about the game Hades".

1. Open <https://rawg.io/apidocs>.
2. Press Get API key and sign up.
3. Fill in the form; for the address of your site, your GitHub page will do.
4. Run `python scripts/api_keys.py set RAWG_API_KEY` and paste it.

Used by Dionysus. Free: 20,000 requests a month. It gets to see: what you ask about.

### Sport

#### CricketData

Live cricket scores. Say "live cricket score".

1. Open <https://cricketdata.org/signup.aspx>.
2. Sign up.
3. The key is on the member page.
4. Run `python scripts/api_keys.py set CRICKETDATA_API_KEY` and paste it.

Used by Dionysus. Free: 100 requests a day. It gets to see: nothing about you.

#### football-data.org

Tables and results of the big football leagues. Say "premier league table".

1. Open <https://www.football-data.org/client/register>.
2. Register; the key comes by e-mail.
3. Run `python scripts/api_keys.py set FOOTBALL_DATA_API_KEY` and paste it.

Used by Dionysus. Free: 12 leagues, 10 requests a minute. It gets to see: nothing about you.

### Travel and places

#### Aviationstack

Delay, terminal and gate of a flight. Say "is flight 6E 2134 on time".

1. Open <https://aviationstack.com/signup/free>.
2. Choose the free plan.
3. The key is on the dashboard.
4. Run `python scripts/api_keys.py set AVIATIONSTACK_API_KEY` and paste it.

Used by Charon. Free: 100 requests a month, so Hestia asks at most 3 a day. It gets to see: the flight number.

#### TomTom

How long the drive takes with the traffic there is now. Say "how is the traffic from Pune to Mumbai".

1. Open <https://developer.tomtom.com/user/register>.
2. Register.
3. A key called My First API key is already there; copy it.
4. Run `python scripts/api_keys.py set TOMTOM_API_KEY` and paste it.

Used by Charon. Free: 2,500 requests a day, no card. It gets to see: the start and end of the drive.

#### OpenRouteService

The same without traffic.

1. Open <https://openrouteservice.org/dev/#/signup>.
2. Sign up and confirm your e-mail.
3. On the dashboard, copy the Basic Key.
4. Run `python scripts/api_keys.py set OPENROUTESERVICE_API_KEY` and paste it.

Used by Charon. Free: 2,000 routes a day. It gets to see: the start and end of the drive.

#### Open Charge Map

Charging points for electric cars. Say "ev chargers near Lonavala".

1. Open <https://openchargemap.org/site/profile/applications>.
2. Sign in.
3. Under My Apps, press Register an application.
4. Copy the API key.
5. Run `python scripts/api_keys.py set OPENCHARGEMAP_API_KEY` and paste it.

Used by Charon. It gets to see: the place.

### Food and health

#### USDA FoodData Central

Measured nutrients of plain food. Say "look up paneer in the food database".

1. Open <https://fdc.nal.usda.gov/api-key-signup>.
2. Works with a shared key, 30 requests an hour.
3. For your own, fill in name and e-mail; the key is shown at once.
4. Run `python scripts/api_keys.py set USDA_API_KEY` and paste it.

Used by Apollo. Free: 1,000 requests an hour with your own key. It gets to see: the food, never your diary.

### Words and pictures

#### Pexels

Better stock photos.

1. Open <https://www.pexels.com/api/new/>.
2. Make an account.
3. Fill in the short form; the key is shown at once.
4. Run `python scripts/api_keys.py set PEXELS_API_KEY` and paste it.

Used by Metis. Free: 200 requests an hour, 20,000 a month. It gets to see: what you ask about.

#### Pixabay

More photos and drawings.

1. Open <https://pixabay.com/api/docs/>.
2. Sign in.
3. The key is on that page, in the green box under Parameters.
4. Run `python scripts/api_keys.py set PIXABAY_API_KEY` and paste it.

Used by Metis. Free: 100 requests a minute. It gets to see: what you ask about.

#### Unsplash

The nicest photos.

1. Open <https://unsplash.com/oauth/applications>.
2. Sign in and press New Application; accept the rules.
3. Copy the Access Key, not the Secret key.
4. Run `python scripts/api_keys.py set UNSPLASH_ACCESS_KEY` and paste it.

Used by Metis. Free: 50 requests an hour. It gets to see: what you ask about.

### Security

#### VirusTotal

What 70 virus scanners say about a link. Say "is this link safe https://example.com".

1. Open <https://www.virustotal.com/gui/my-apikey>.
2. Join and confirm your e-mail.
3. Open your name at the top right, then API key.
4. Run `python scripts/api_keys.py set VIRUSTOTAL_API_KEY` and paste it.

Used by Soteria. Free: 500 requests a day, 4 a minute. It gets to see: the link; Hestia only looks up what others sent in and never uploads your files.

#### Google Safe Browsing

The list your browser uses against bad sites.

1. Open <https://console.cloud.google.com/apis/library/safebrowsing.googleapis.com>.
2. Choose a project, for example the one of your Gmail access, and press Enable.
3. Open Credentials, Create credentials, API key.
4. Press Edit and restrict it to the Safe Browsing API.
5. Run `python scripts/api_keys.py set GOOGLE_SAFE_BROWSING_KEY` and paste it.

Used by Soteria. Free: 10,000 requests a day. It gets to see: the link.

#### URLhaus

Addresses that spread malware.

1. Open <https://auth.abuse.ch>.
2. Sign in with Google, GitHub or LinkedIn.
3. Under Optional, press Generate to get an Auth-Key.
4. Run `python scripts/api_keys.py set ABUSECH_AUTH_KEY` and paste it.

Used by Soteria. It gets to see: the link.

#### urlscan.io

What others found when they opened a site.

1. Open <https://urlscan.io/user/signup>.
2. Sign up.
3. Open Settings & API and make a key.
4. Run `python scripts/api_keys.py set URLSCAN_API_KEY` and paste it.

Used by Soteria. Free: 1,000 searches a day. It gets to see: the name of the site; Hestia never submits a link, because that would make it public.

#### AbuseIPDB

Whether an address was reported for attacks.

1. Open <https://www.abuseipdb.com/account/api>.
2. Register; choose the free Individual plan.
3. Press Create Key.
4. Run `python scripts/api_keys.py set ABUSEIPDB_API_KEY` and paste it.

Used by Soteria. Free: 1,000 requests a day. It gets to see: the address.

#### AlienVault OTX

Reports about bad sites and addresses.

1. Open <https://otx.alienvault.com/api>.
2. Sign up.
3. The key is under Settings, OTX Key.
4. Run `python scripts/api_keys.py set OTX_API_KEY` and paste it.

Used by Soteria. It gets to see: the name of the site.

### Messages, tasks and home

#### Google (Gmail and Calendar)

Your mail and calendar. Say "check my mail".

1. Open <https://console.cloud.google.com/apis/credentials>.
2. Make a project. Under APIs & Services, Library, enable the Gmail API and the Google Calendar API.
3. Under OAuth consent screen, choose External and add your own address as a test user.
4. Under Credentials, Create credentials, OAuth client ID, choose Desktop app.
5. Download the JSON and save it as config/google_credentials.json.
6. Start Hestia and say "check my mail"; the browser opens once for your consent.

Used by Hermes. It gets to see: it is your own account. While the app is in testing, Google asks for your consent again every 7 days. "Publish app" on the consent screen ends that.

#### Telegram

Talk to Hestia from anywhere.

1. Open <https://t.me/BotFather>.
2. Write /newbot to @BotFather and choose a name.
3. Copy the token.
4. Write to @userinfobot to learn your own number, and put it in telegram.allowed_user_ids in the config, so nobody else can use the bot.
5. Run `python scripts/api_keys.py set TELEGRAM_BOT_TOKEN` and paste it.

Used by Hestia. It gets to see: what you write to the bot.

#### Todoist

Your tasks. Say "add buy milk to my todoist".

1. Open <https://app.todoist.com/app/settings/integrations/developer>.
2. Open Settings, Integrations, Developer.
3. Copy the API token.
4. Run `python scripts/api_keys.py set TODOIST_API_TOKEN` and paste it.

Used by Hermes. It gets to see: the tasks you add.

#### Notion

Finds your pages and adds to one. Say "search notion for thesis".

1. Open <https://www.notion.so/profile/integrations>.
2. Press New integration, type Internal, and choose your workspace.
3. Copy the secret.
4. Open the page where Hestia's notes should go. In its menu (three dots), choose Connections and add your integration.
5. The page ID is the 32 characters at the end of the page's address.
6. Run `python scripts/api_keys.py set NOTION_TOKEN NOTION_PAGE_ID` and paste them one after the other.

Used by Hestia. It gets to see: what you tell it to save.

#### ntfy

Pushes a message to your phone without an account. Say "push to my phone: the print is done".

1. Open <https://ntfy.sh>.
2. Install the ntfy app.
3. Make up a topic nobody can guess, such as hestia-7f3k9q2m, and subscribe to it in the app.
4. Put the same topic in .env. Anybody who knows it can read along, so treat it like a password.
5. Run `python scripts/api_keys.py set NTFY_TOPIC` and paste it.

Used by Hestia. Free: 250 messages a day. It gets to see: the message.

#### Discord

Posts to a channel of your own. Say "post to discord: meeting moved to 5".

1. Open <https://support.discord.com/hc/en-us/articles/228383668>.
2. In your server, open the channel's settings, Integrations, Webhooks, New Webhook.
3. Press Copy Webhook URL and put the whole address in .env.
4. Run `python scripts/api_keys.py set DISCORD_WEBHOOK_URL` and paste it.

Used by Hestia. It gets to see: the message.

#### Slack

Posts to a channel of your team. Say "post to slack: build is green".

1. Open <https://api.slack.com/apps>.
2. Create New App, From scratch.
3. Open Incoming Webhooks, switch it on, Add New Webhook to Workspace, choose a channel.
4. Put the whole address in .env.
5. Run `python scripts/api_keys.py set SLACK_WEBHOOK_URL` and paste it.

Used by Hestia. It gets to see: the message.

### Songs, voices, pictures and films

#### Hugging Face Spaces

Makes songs with a singer (ACE-Step 1.5) and moving pictures (LTX-Video, Wan 2.2) on other people's graphics cards. Say "make a song about the monsoon".

1. Open <https://huggingface.co/settings/tokens>.
2. Make a free account; no card.
3. Press Create new token and choose Read.
4. Copy the token. The same HF_TOKEN serves the language models.
5. Run `python scripts/api_keys.py set HF_TOKEN` and paste it.

Used by Orpheus. Free: 5 minutes of computing a day with a free account: a few songs, or two or three clips. It gets to see: the words and the style of the song, or the picture and what should move in it. Spaces belong to volunteers and can change or sleep. Other ones can be named in the config under creative.spaces. Checked: answered 27 Dec 2026.

#### AI Horde

Pictures from volunteers' graphics cards, without a key.

1. Open <https://aihorde.net/register>.
2. Works without a key.
3. With a free one you wait less: register, and copy the key.
4. Run `python scripts/api_keys.py set AIHORDE_API_KEY` and paste it.

Used by Orpheus. Free: slow when many are waiting. It gets to see: what the picture should show; a volunteer's computer sees it. Checked: answered 27 Dec 2026.

## Other names in .env that aren't services

| Name | What it is |
|---|---|
| `HESTIA_WEB_PASSWORD`, `HESTIA_WEB_SECRET`, `HESTIA_WEB_API_KEY` | Your own login for the web page, what signs its cookie, and a key for your own scripts |
| `HESTIA_SYNC_API_KEY` | Shared secret between your own devices |
| `HESTIA_DATA_KEY` | Opens the encrypted fields in the databases. Keep a copy outside the laptop |
| `ANTHROPIC_API_KEY` | Only if you pay for Anthropic's models |

## Often called free, but not used

- **Spotify**: its interface needs Spotify Premium since 2026. Deezer, Audius and YouTube Music took its place. "Open Spotify" still opens the app, which has a free account.
- **Brave Search**: wants a card and charges it beyond a small credit. TinyFish, Tavily and Exa took its place.
- **Serper**: free only once, for 2,500 searches. TinyFish took its place.
- **OpenAI and Anthropic**: no free use; both want prepaid credit. You can still set one up under `models.cloud` in the config.
- **GitHub Models**: closed on 30 July 2026.
- **Cerebras**: wants a card, and the free credit ends after 30 days.
- **Amadeus flight search**: closed to private people on 17 July 2026.
- **Google Programmable Search**: closed to new customers.
- **Have I Been Pwned by e-mail address**: costs money for programs; free by hand on the site.

## When something doesn't work

| What you see | What to do |
|---|---|
| "didn't accept the key" | Copy it again without a space at the end. Some keys need a confirmed e-mail address; OpenWeather's work only after up to two hours. |
| "free limit is reached" | Wait until tomorrow, or connect a second service of the same group. |
| "can't reach" | Look whether the internet works, then whether the service is down. For most things Hestia asks the next service by herself. |
| "needs a free key" although you set one | Restart Hestia; `.env` is read at the start. |
| "answered in a form I don't know" | The service has changed. Tell me which one, or switch it off. |
