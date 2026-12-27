"""The free services on the internet: the shared client, the catalogue, and every ability that uses one.

The answers in ``ANSWERS`` marked "real" were read from the services on 27 December 2026 and shortened; the others follow their
published documentation.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import api_hub as hub
from core.api_catalogue import BY_ID, GROUPS, SERVICES

ROOT = Path(__file__).resolve().parent.parent
TODAY = date.today()
SOON = datetime.now(timezone.utc) + timedelta(days=3)
_DAYS = [(TODAY - timedelta(days=n)).strftime("%d-%m-%Y") for n in (0, 366, 1096, 1827)]

#: Part of the address -> the answer.
ANSWERS: dict = {
    # real
    "earthquake.usgs.gov/fdsnws": {"features": [{"properties": {"mag": 5.4, "place": "124 km WNW of Ambon, Indonesia", "time": 1798344188377, "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us7000u8rs"}, "geometry": {"coordinates": [127.2231, -3.1129, 10]}}]},
    "api.wheretheiss.at": {"latitude": 25.76, "longitude": -101.07, "altitude": 421.0, "velocity": 27577.4, "visibility": "eclipsed"},
    "noaa-scales.json": {"0": {"R": {"Scale": "0"}, "S": {"Scale": "0"}, "G": {"Scale": "0"}}, "1": {"R": {"Scale": None}, "S": {"Scale": None}, "G": {"Scale": "0"}}, "2": {"G": {"Scale": "2"}}, "3": {"G": {"Scale": "0"}}},
    "launches/upcoming": {"count": 1, "results": [{"name": "Long March 4B | Yaogan 56-04 to 09", "status": {"id": 1, "name": "Go for Launch"}, "net": SOON.strftime("%Y-%m-%dT%H:%M:%SZ"), "net_precision": {"abbrev": "MIN"}}]},
    "api.dictionaryapi.dev": [{"word": "torque", "phonetics": [{"text": "/tɔːk/"}], "meanings": [{"partOfSpeech": "noun", "definitions": [{"definition": "A rotational or twisting effect of a force."}]}, {"partOfSpeech": "verb", "definitions": [{"definition": "To twist or turn something."}]}]}],
    "api.datamuse.com": [{"word": "accented", "score": 51426}, {"word": "beardown", "score": 51426}],
    "api.mymemory.translated.net": {"responseData": {"translatedText": "शुभ प्रभात", "match": 1}, "quotaFinished": False, "responseStatus": 200},
    "openlibrary.org": {"docs": [{"author_name": ["Andy Weir"], "first_publish_year": 2021, "number_of_pages_median": 496, "title": "Project Hail Mary", "ratings_average": 4.546729, "key": "/works/OL1W"}]},
    "api.tvmaze.com": {"name": "Severance", "status": "Running", "webChannel": {"name": "Apple TV"}, "ended": None},
    "api.radio-browser.info": [{"name": "clubmirchi", "url_resolved": "https://mirchiplaylive.akamaized.net/x.m3u8", "country": "India", "language": "hindi"}],
    "cheapshark.com/api/1.0/deals": [{"title": "Hades", "storeID": "1", "salePrice": "6.24", "normalPrice": "24.99", "savings": "75.03", "steamRatingPercent": "98", "steamRatingCount": "144054"}],
    "cheapshark.com/api/1.0/stores": [{"storeID": "1", "storeName": "Steam"}],
    "f1/current/races.json": {"MRData": {"RaceTable": {"Races": []}}},
    "f1/current/last/results": {"MRData": {"RaceTable": {"Races": [{"raceName": "Abu Dhabi Grand Prix", "date": "2026-12-06", "Results": [{"position": "1", "Driver": {"givenName": "Max", "familyName": "Verstappen"}, "Constructor": {"name": "Red Bull"}}]}]}}},
    "f1/current/driverstandings": {"MRData": {"StandingsTable": {"StandingsLists": [{"season": "2026", "round": "23", "DriverStandings": [{"position": "1", "points": "400", "Driver": {"givenName": "Max", "familyName": "Verstappen"}}]}]}}},
    f"f1/{TODAY.year + 1}/races.json": {"MRData": {"RaceTable": {"Races": []}}},
    "endoflife.date/api/python.json": [{"cycle": "3.14", "eol": "2030-10-31", "latest": "3.14.2"}, {"cycle": "3.10", "eol": "2026-10-01", "latest": "3.10.22"}],
    "internetdb.shodan.io": {"hostnames": ["one.one.one.one"], "ip": "1.1.1.1", "ports": [53, 80, 443], "vulns": []},
    "wikipedia.org/api/rest_v1/page/summary": {"type": "standard", "title": "Stirling engine", "extract": "A Stirling engine is a heat engine.", "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Stirling_engine"}}},
    "hn.algolia.com": {"hits": [{"title": "Tell HN: Everyone is building something", "objectID": "51061881", "points": 1546, "num_comments": 1092}]},
    "registry.npmjs.org": {"next": "19.3.0-canary", "latest": "19.3.1"},
    "dns.google/resolve": {"Status": 0, "Answer": [{"name": "example.com.", "type": 1, "data": "104.20.23.154"}]},
    "api.macvendors.com": "Cumulus Networks, inc",
    "haveibeenpwned.com/api/v3/breaches": [{"Name": "Adobe", "Title": "Adobe", "Domain": "adobe.com", "BreachDate": "2013-10-04", "AddedDate": "2013-12-04T00:00:00Z", "PwnCount": 152445165, "DataClasses": ["Email addresses", "Passwords"]}],
    "pug/compound/name/methanol": {"PropertyTable": {"Properties": [{"CID": 887, "MolecularFormula": "CH4O", "MolecularWeight": "32.042", "IUPACName": "methanol"}]}},
    "europepmc/webservices": {"resultList": {"result": [{"title": "Electrochemical Properties of Fibers.", "pmcid": "PMC13805946", "isOpenAccess": "Y"}]}},
    "api.adsbdb.com": {"response": {"flightroute": {"airline": {"name": "Air India"}, "origin": {"iata_code": "DEL", "municipality": "New Delhi", "latitude": 28.5665, "longitude": 77.1031}, "destination": {"iata_code": "FCO", "municipality": "Rome", "latitude": 41.80453, "longitude": 12.252}}}},
    "api.adsb.lol": {"ac": [{"hex": "801612", "flight": "AIC101 ", "alt_baro": 38000, "gs": 461.3, "lat": 44.746104, "lon": 14.974767}]},
    "api.adviceslip.com": {"slip": {"id": 97, "advice": "Wash it."}},
    "uselessfacts.jsph.pl": {"text": "The cruise liner moves only six inches for each gallon."},
    "zenquotes.io": [{"q": "Life may be full of pain.", "a": "Arnold Schwarzenegger"}],
    "api.first.org": {"data": [{"cve": "CVE-2024-3094", "epss": "0.909000000"}]},
    "rdap.org/domain": {"events": [{"eventAction": "registration", "eventDate": "1995-08-14T04:00:00Z"}, {"eventAction": "expiration", "eventDate": "2027-08-13T04:00:00Z"}], "entities": [{"roles": ["registrar"], "vcardArray": ["vcard", [["version", {}, "text", "4.0"], ["fn", {}, "text", "IANA"]]]}]},
    "zenodo.org/api/records": {"hits": {"hits": [{"doi_url": "https://doi.org/10.5281/zenodo.24859981", "metadata": {"title": "Supplementary Code and Data for PEMFC", "publication_date": "2026-12-05", "creators": [{"name": "Rawa, Muhyaddin"}], "license": {"id": "cc-by-4.0"}}, "links": {"self_html": "https://zenodo.org/records/24859981"}, "files": [{"key": "PEMFC_Final.zip", "size": 59748293}]}]}},
    "cveawg.mitre.org": {"containers": {"cna": {"title": "Xz: malicious code in distributed source", "metrics": [{"other": {}}, {"cvssV3_1": {"baseScore": 10, "baseSeverity": "CRITICAL"}}], "descriptions": [{"lang": "en", "value": "Malicious code was discovered in xz."}], "affected": [{"packageName": "xz"}]}}},
    "api.mfapi.in/mf/search": [{"schemeCode": 153965, "schemeName": "Parag Parikh Flexi Cap Fund - Regular Plan - Monthly IDCW Payout"}, {"schemeCode": 143269, "schemeName": "Parag Parikh Liquid Fund - Direct Plan - Growth"}, {"schemeCode": 122640, "schemeName": "Parag Parikh Flexi Cap Fund - Regular Plan - Growth"}, {"schemeCode": 122639, "schemeName": "Parag Parikh Flexi Cap Fund - Direct Plan - Growth"}],
    "ifsc.razorpay.com/SBIN0000300": {"BRANCH": "MUMBAI MAIN", "STATE": "MAHARASHTRA", "CITY": "GREATER BOMBAY", "UPI": True, "NEFT": True, "RTGS": True, "IMPS": True, "MICR": "400002010", "BANK": "State Bank of India", "IFSC": "SBIN0000300"},
    "api.postalpincode.in": [{"Status": "Success", "PostOffice": [{"Name": "Warje", "District": "Pune", "State": "Maharashtra", "Pincode": "411058"}]}],
    "api.deezer.com/search": {"data": [{"id": 5, "title": 'Kesariya (From "Brahmastra")', "link": "https://www.deezer.com/track/5", "rank": 312816, "preview": "https://p.example/5.mp3", "artist": {"id": 290619, "name": "Pritam"}, "album": {"title": "Kesariya"}}]},
    "api.deezer.com/search/artist": {"data": [{"id": 3830821, "name": "Arijit Singh"}, {"id": 7, "name": "Prateek Kuhad"}]}, "api.deezer.com/track/5": {"id": 5, "contributors": [{"name": "Pritam"}, {"name": "Arijit Singh"}]},
    "api.deezer.com/artist/3830821/top": {"data": [{"id": 5, "title": "Kesariya", "link": "https://www.deezer.com/track/5", "rank": 312816, "artist": {"name": "Pritam"}}]}, "api.deezer.com/artist/7/related": {"data": [{"id": 8, "name": "The Local Train"}]},
    "api.deezer.com/chart/0/tracks": {"data": [{"id": 9, "title": "Christmas Time Is Here", "link": "https://www.deezer.com/track/9", "rank": 710767, "artist": {"name": "Vince Guaraldi Trio"}}]},
    "api.audius.co/v1/tracks": {"data": [{"title": "kirbytape mix vol. 13", "duration": 1690, "permalink": "/omgkirbyDAO/kirbytape", "is_streamable": True, "is_stream_gated": False, "user": {"name": "omgkirby"}}]},
    # from the documentation
    "api.search.tinyfish.ai": {"results": [{"title": "Tanks", "url": "https://example.com/t", "snippet": "700 bar"}]}, "api.exa.ai/search": {"results": []},
    "gdacs.org": {"features": [{"geometry": {"coordinates": [86.0, 20.0]}, "properties": {"eventtype": "TC", "name": "Tropical Cyclone TEST-26", "alertlevel": "Orange", "country": "India", "todate": "2026-12-28T00:00:00"}}]},
    "feed/onthisday": {"selected": [{"year": 1950, "text": "India becomes a republic."}, {"year": 1788, "text": "The First Fleet arrives."}]},
    "satellite/visualpasses": {"passes": [{"startUTC": SOON.timestamp(), "duration": 360, "maxEl": 62, "startAzCompass": "NW", "endAzCompass": "SE"}]},
    "planetary/apod": {"title": "A Nebula", "date": "2026-12-27", "explanation": "One. Two. Three.", "url": "https://apod.nasa.gov/x.jpg"},
    "neo/rest/v1/feed": {"near_earth_objects": {"2026-12-27": [{"name": "(2026 AB)", "estimated_diameter": {"meters": {"estimated_diameter_max": 40.2}}, "close_approach_data": [{"miss_distance": {"lunar": "4.5"}, "close_approach_date": "2026-12-27"}]}]}},
    "spaceflightnewsapi": {"results": [{"title": "Launch", "url": "https://example.com/a", "news_site": "SpaceNews"}]},
    "geocoding-api.open-meteo.com": {"results": [{"name": "Pune", "country": "India", "latitude": 18.52, "longitude": 73.86}]},
    "api.open-meteo.com": {"daily": {"temperature_2m_max": [30], "temperature_2m_min": [15], "precipitation_sum": [0], "precipitation_probability_max": [5]}},
    "api.met.no": {"properties": {"timeseries": [{"time": (datetime.now(timezone.utc) + timedelta(hours=h)).strftime("%Y-%m-%dT%H:00:00Z"), "data": {"instant": {"details": {"air_temperature": 20 + h % 10}}, "next_1_hours": {"details": {"precipitation_amount": 0.2}}}} for h in range(72)]}},
    "api.waqi.info": {"status": "ok", "data": {"aqi": 162, "city": {"name": "Shivajinagar, Pune", "geo": [18.53, 73.85]}, "dominentpol": "pm25", "time": {"s": "2026-12-27 11:00:00"}}},
    "api.mfapi.in/mf/122639": {"data": [{"date": d, "nav": v} for d, v in zip(_DAYS, ("100.0", "80.0", "60.0", "40.0"))]},
    "api.gold-api.com": {"price": 4000.0},
    "api.coingecko.com": {"bitcoin": {"inr": 8000000, "inr_24h_change": 1.5}},
    "finnhub.io/api/v1/search": {"result": [{"symbol": "AAPL"}]}, "finnhub.io/api/v1/stock/profile2": {"name": "Apple Inc", "finnhubIndustry": "Technology", "marketCapitalization": 3000000, "currency": "USD"}, "finnhub.io/api/v1/quote": {"c": 344.63, "dp": -0.5},
    "finnhub.io/api/v1/company-news": [{"headline": "Apple does a thing", "url": "https://example.com/n"}], "finnhub.io/api/v1/stock/recommendation": [{"strongBuy": 10, "buy": 20, "hold": 5, "sell": 1, "strongSell": 0}],
    "api.worldbank.org": [{"page": 1}, [{"date": "2025", "value": 4.1, "country": {"value": "India"}}, {"date": "2024", "value": 4.95, "country": {"value": "India"}}]],
    "api.data.gov.in": {"records": [{"market": "Pune", "state": "Maharashtra", "modal_price": "2400", "arrival_date": "27/12/2026"}, {"market": "Nashik", "state": "Maharashtra", "modal_price": "1800", "arrival_date": "27/12/2026"}]},
    "wikipedia.org/w/api.php": {"query": {"search": [{"title": "Stirling engine"}, {"title": "Stirling cycle"}]}},
    "pug_view/data/compound": {"Record": {"Section": [{"TOCHeading": "Experimental Properties", "Section": [{"TOCHeading": "Boiling Point", "Information": [{"Value": {"StringWithMarkup": [{"String": "148.3 °F at 760 mmHg"}]}}, {"Value": {"StringWithMarkup": [{"String": "64.7 °C"}]}}]}]}, {"TOCHeading": "GHS Classification", "Information": [{"Value": {"StringWithMarkup": [{"String": "H225 (99.9%): Highly Flammable liquid and vapor [Danger Flammable liquids]"}]}}]}]}},
    "api.materialsproject.org": {"data": [{"material_id": "mp-19017", "formula_pretty": "LiFePO4", "density": 3.5, "band_gap": 3.6, "energy_above_hull": 0.0, "symmetry": {"symbol": "Pnma"}, "bulk_modulus": {"vrh": 95}, "shear_modulus": {"vrh": 50}, "is_stable": True}]},
    "wolframalpha.com": "Result: 2/5 M R^2", "api.mouser.com": {"Errors": [], "SearchResults": {"Parts": [{"ManufacturerPartNumber": "STM32F103C8T6", "Manufacturer": "ST", "Description": "ARM MCU", "Availability": "900 In Stock", "PriceBreaks": [{"Price": "$5.00"}], "DataSheetUrl": "https://example.com/d.pdf"}]}},
    "pypi.org/pypi/numpy": {"info": {"name": "numpy", "version": "2.4.0", "summary": "Arrays", "requires_python": ">=3.11"}, "urls": [{"upload_time": "2026-12-20T10:00:00"}]},
    "api.github.com/notifications": [{"repository": {"full_name": "a/b"}, "subject": {"title": "Fix"}, "reason": "review_requested"}], "api.github.com/issues": [],
    "api.stackexchange.com/2.3/search": {"items": [{"title": "Merge &amp; join", "link": "https://stackoverflow.com/q/1", "score": 10, "accepted_answer_id": 5}]}, "api.stackexchange.com/2.3/answers": {"items": [{"body": "<p>x</p><pre class='lang'><code>df.merge(b)</code></pre>"}]},
    "newsdata.io": {"results": [{"title": "Batteries", "link": "https://example.com/1", "pubDate": "2026-12-27 01:00", "source_name": "Hindu"}]}, "content.guardianapis.com": {"response": {"results": [{"webTitle": "Cells", "webUrl": "https://example.com/2", "webPublicationDate": "2026-12-27T01:00:00Z"}]}},
    "api.currentsapi.services": {"news": []}, "gnews.io": {"articles": [{"title": "Batteries", "url": "https://example.com/3", "publishedAt": "2026-12-27", "source": {"name": "X"}}]},
    "api.aviationstack.com": {"data": [{"flight_date": "2026-12-27", "flight_status": "active", "departure": {"airport": "Delhi", "scheduled": "2026-12-27T13:00:00", "delay": 20, "terminal": "3"}, "arrival": {"airport": "Rome", "scheduled": "2026-12-27T18:00:00"}}]},
    "api.tomtom.com/routing": {"routes": [{"summary": {"lengthInMeters": 150000, "travelTimeInSeconds": 10800, "trafficDelayInSeconds": 900, "historicTrafficTravelTimeInSeconds": 9600}}]},
    "api.openchargemap.io": [{"AddressInfo": {"Title": "Tata Power", "AddressLine1": "Main Rd", "Distance": 1.23}, "Connections": [{"PowerKW": 30}]}],
    "themoviedb.org/3/search": {"results": [{"media_type": "movie", "id": 157336, "title": "Interstellar", "release_date": "2014-11-05", "popularity": 90}]}, "watch/providers": {"results": {"IN": {"flatrate": [{"provider_name": "Netflix"}], "rent": [{"provider_name": "Apple TV"}]}}}, "themoviedb.org/3/trending": {"results": [{"media_type": "tv", "name": "X", "first_air_date": "2026-01-01", "vote_average": 8.123}]},
    "itunes.apple.com": {"results": [{"collectionName": "Omega Tau", "artistName": "Markus", "releaseDate": "2026-12-01T00:00:00Z", "collectionViewUrl": "https://podcasts.apple.com/x?uo=4"}]}, "googleapis.com/books": {"items": [{"volumeInfo": {"title": "Project Hail Mary", "description": "A lone astronaut. Must save Earth. And more."}}]},
    "api.jikan.moe": {"data": [{"title": "Sousou no Frieren", "title_english": "Frieren", "year": 2023, "episodes": 28, "score": 9.3, "genres": [{"name": "Adventure"}], "synopsis": "An elf.", "url": "https://myanimelist.net/anime/1"}]},
    "api.rawg.io": {"results": [{"name": "Hades", "released": "2020-09-17", "metacritic": 93, "rating": 4.4, "playtime": 20, "genres": [{"name": "Action"}], "platforms": [{"platform": {"name": "PC"}}]}]}, "gamerpower.com": [{"title": "Cool Game (Steam) Giveaway", "worth": "$10", "end_date": "2026-12-31 23:59", "platforms": "PC, Steam", "open_giveaway_url": "https://www.gamerpower.com/open/x", "status": "Active"}],
    "ws.audioscrobbler.com": {"similarartists": {"artist": [{"name": "Anuv Jain"}, {"name": "Osho Jain"}]}}, "api.cricapi.com": {"status": "success", "data": [{"name": "India vs Australia, 4th Test", "status": "Day 2", "teams": ["India", "Australia"], "matchStarted": True, "score": [{"r": 250, "w": 4, "o": 70, "inning": "India Inning 1"}]}]},
    "icanhazdadjoke.com": {"joke": "I only know 25 letters. I don't know y."}, "football-data.org": {"standings": [{"table": [{"position": 1, "team": {"shortName": "Arsenal"}, "points": 40, "playedGames": 18, "goalDifference": 20}]}]},
    "api.nal.usda.gov": {"foods": [{"description": "Cheese, paneer", "foodNutrients": [{"nutrientName": "Energy", "value": 321, "unitName": "KCAL"}, {"nutrientName": "Protein", "value": 21.4, "unitName": "G"}]}]},
    "openfoodfacts.org/api/v2": {"product": {"product_name": "Cookies", "brands": "Parle", "nutriments": {"energy-kcal_100g": 480}, "allergens_tags": ["en:gluten"], "traces_tags": ["en:peanuts"], "nutriscore_grade": "e"}},
    "api.fda.gov": {"results": [{"openfda": {"substance_name": ["IBUPROFEN"]}, "indications_and_usage": ["temporarily relieves minor aches"], "warnings": ["Stomach bleeding warning"]}]},
    "api.openverse.org": {"results": [{"title": "Turbine", "creator": "Ann", "foreign_landing_url": "https://flickr.com/1", "license": "by", "license_version": "2.0"}]}, "api.pexels.com": {"photos": [{"alt": "Wind", "photographer": "Bo", "url": "https://www.pexels.com/1"}]}, "pixabay.com": {"hits": []}, "api.unsplash.com": {"results": []},
    "safebrowsing.googleapis.com": {}, "virustotal.com/api/v3/urls": {"data": {"attributes": {"last_analysis_stats": {"malicious": 0, "suspicious": 0, "harmless": 70}}}}, "urlhaus-api.abuse.ch": {"query_status": "no_results"}, "urlscan.io": {"results": []}, "otx.alienvault.com": {"pulse_info": {"count": 0}},
    "api.abuseipdb.com": {"data": {"totalReports": 0, "abuseConfidenceScore": 0, "isp": "Cloudflare", "countryCode": "AU"}},
    "known_exploited": {"vulnerabilities": [{"vendorProject": "Microsoft", "product": "Windows", "vulnerabilityName": "Kernel hole", "cveID": "CVE-2026-1", "dateAdded": TODAY.isoformat()}]},
    "ntfy.sh": {"id": "1"}, "discord.com": "", "api.notion.com/v1/search": {"results": [{"properties": {"Name": {"type": "title", "title": [{"plain_text": "Thesis plan"}]}}, "url": "https://notion.so/x", "last_edited_time": "2026-12-01T00:00:00Z"}]}, "api.notion.com/v1/blocks": {"object": "list"},
    "chat/completions": {"choices": [{"message": {"content": "<think>hm</think>Because of fatigue."}}]},
    "api.frankfurter.dev": {"rates": {"INR": 90.0}},
}

#: What is asked, and words the answer must hold.
ASKED = [
    ("chronos", "any earthquakes in the world", ["5.4", "Ambon", "10 km deep"]), ("chronos", "any earthquakes near Pune", ["within 500 km of Pune", "km from there"]), ("chronos", "any disaster alerts", ["Orange", "TEST-26"]),
    ("chronos", "what happened on 26 january", ["1788", "1950"]), ("chronos", "when is the next rocket launch", ["Yaogan"]), ("chronos", "where is the ISS", ["25.8° north, 101.1° west", "27,577 km/h", "shadow"]),
    ("chronos", "when can I see the ISS", ["62° high", "6 minutes"]), ("chronos", "is there a solar storm", ["quiet", "level 2"]), ("chronos", "show me NASA's picture of the day", ["A Nebula", "One. Two."]), ("chronos", "any asteroids near earth", ["2026 AB", "4.5 times"]),
    ("chronos", "space news", ["SpaceNews"]), ("chronos", "do the forecasts agree for Pune tomorrow", ["Open-Meteo", "MET Norway", "of"]), ("chronos", "what does the air station in Pune say", ["162", "unhealthy", "PM2.5"]),
    ("pluto", "nav of parag parikh flexi cap", ["Direct Plan - Growth", "₹100.00", "+25.0% in a year"]), ("pluto", "gold price today", ["₹1,15,743", "22 carat"]), ("pluto", "silver rate today", ["a kilogram"]), ("pluto", "price of bitcoin", ["₹80,00,000", "+1.5%"]),
    ("pluto", "tell me about the company Apple", ["Apple Inc (AAPL)", "3,000 billion", "30 say buy"]), ("pluto", "which branch is SBIN0000300", ["State Bank of India", "Mumbai Main", "UPI, NEFT, RTGS and IMPS"]), ("pluto", "inflation in India", ["4.1% in 2025", "5.0% in 2024"]), ("pluto", "mandi price of tomato in Maharashtra", ["₹24.00 a kilogram", "₹18.00 in Nashik"]),
    ("athena", "find a free copy of 10.3390/membranes16110382", ["PMC13805946"]), ("athena", "find datasets about PEM fuel cells", ["59.7 MB zip", "cc-by-4.0"]), ("athena", "wikipedia Stirling engine", ["heat engine", "Stirling cycle"]),
    ("hephaestus", "properties of the compound methanol", ["CH4O", "32.042 g/mol", "64.7 °C", "H225"]), ("hephaestus", "materials project LiFePO4", ["mp-19017", "3.50 g/cm³", "E about 128 GPa"]), ("hephaestus", "ask wolfram the moment of inertia of a sphere", ["2/5"]), ("hephaestus", "find the part STM32F103", ["900 In Stock"]),
    ("hephaestus", "latest version of numpy", ["2.4.0", "2026-12-20"]), ("hephaestus", "latest version of react on npm", ["19.3.1"]), ("hephaestus", "is python 3.10 still supported", ["No.", "2026-10-01", "3.14"]), ("hephaestus", "is python 3.14 still supported", ["Yes.", "2030-10-31"]), ("hephaestus", "my github notifications", ["1 unread", "a/b: Fix"]),
    ("hephaestus", "stack overflow merge two dataframes", ["df.merge(b)", "Merge & join"]), ("hephaestus", "what's on hacker news", ["1546 points", "id=51061881"]), ("prometheus", "headlines from every source about batteries", ["NewsData.io", "The Guardian"]),
    ("charon", "which area is 411058", ["Warje", "Pune district"]), ("charon", "where is flight AI101", ["New Delhi to Rome", "11.6 km up", "from Rome"]), ("charon", "is flight AI101 on time", ["20 minutes late", "terminal 3"]), ("charon", "how is the traffic from Pune to Mumbai", ["150 km", "3 h 0 min", "15 minutes", "usually it takes 2 h 40 min"]),
    ("charon", "ev chargers near Lonavala", ["Tata Power", "30 kW"]), ("charon", "facts about Bhutan", ["Thimphu", "China and India"]), ("charon", "what is the capital of Peru", ["Lima"]), ("charon", "what currency do they use in Vietnam", ["VND"]),
    ("dionysus", "where can I watch Interstellar", ["Netflix", "rent on Apple TV"]), ("dionysus", "is Interstellar on hotstar", ["No", "Netflix"]), ("dionysus", "what's trending this week", ["8.1 of 10"]), ("dionysus", "when is the next episode of Severance", ["No date is known", "Apple TV"]), ("dionysus", "find a podcast about engineering", ["Omega Tau"]),
    ("dionysus", "find the radio station mirchi", ["clubmirchi"]), ("dionysus", "look up the book Project Hail Mary", ["Andy Weir", "496 pages", "lone astronaut"]), ("dionysus", "look up the anime Frieren", ["28 episodes", "9.3"]), ("dionysus", "tell me about the game Hades", ["93 of 100", "$6.24 (₹562)", "Steam"]), ("dionysus", "free games this week", ["Cool Game, normally $10"]),
    ("dionysus", "artists like Prateek Kuhad", ["Anuv Jain"]), ("dionysus", "who sings Kesariya", ["Pritam and Arijit Singh", "30 seconds"]), ("dionysus", "top songs of Arijit Singh", ["Most played of Arijit Singh", "Kesariya"]), ("dionysus", "what songs are popular right now", ["Vince Guaraldi"]), ("dionysus", "find some free lofi music", ["28 min", "https://audius.co/omgkirbyDAO/kirbytape"]), ("dionysus", "live cricket score", ["India 250/4 (70)", "Day 2"]), ("dionysus", "f1 standings", ["Max Verstappen, 400"]), ("dionysus", "when is the next grand prix", ["isn't there yet", "Red Bull"]), ("dionysus", "premier league table", ["Arsenal, 40 points"]), ("dionysus", "tell me a joke", ["25 letters"]), ("dionysus", "tell me a fun fact", ["haven't checked"]), ("dionysus", "inspire me", ["Schwarzenegger"]),
    ("apollo", "look up paneer in the food database", ["321 kcal", "protein 21.4 g"]), ("apollo", "what is in barcode 8901058851298", ["Cookies by Parle", "traces of peanuts"]), ("apollo", "what does the label of ibuprofen say", ["Stomach bleeding"]),
    ("metis", "define torque", ["/tɔːk/", "(verb) To twist"]), ("metis", "synonyms for robust", ["accented"]), ("metis", "quick translation of good morning into Hindi", ["शुभ प्रभात"]), ("metis", "find a free photo of a wind turbine", ["Turbine by Ann (CC BY 2.0)", "Pexels"]),
    ("soteria", "is this link safe https://example.com", ["No warning from", "since 1995-08-14"]), ("soteria", "is this link safe http://sbi-login.xyz/verify", ["Careful", "only looks like sbi", "isn't encrypted"]), ("soteria", "check the address 1.1.1.1", ["one.one.one.one", "53, 80, 443", "Nobody reported"]), ("soteria", "check the address 192.168.1.5", ["inside a home"]),
    ("soteria", "how old is the domain example.com", ["1995-08-14", "IANA", "104.20.23.154"]), ("soteria", "was Adobe breached", ["152,445,165", "change that password"]), ("soteria", "was Nobodycorp breached", ["No known leak"]), ("soteria", "what is CVE-2024-3094", ["Critical, 10 of 10", "91% likely"]), ("soteria", "which security holes are being exploited", ["CVE-2026-1"]),
    ("soteria", "who makes 44:38:39:ff:ef:57", ["Cumulus"]), ("soteria", "who makes 46:38:39:ff:ef:57", ["made up by the device"]), ("hestia", "push to my phone: the print is done", ["Pushed"]), ("hestia", "search notion for thesis", ["Thesis plan"]),
    ("hestia", "ask the cloud why bearings fail", ["Because of fatigue.", "Groq", "Only your question"]),
]


class _Reply:
    """A reply of a service."""

    def __init__(self, body, code=200):
        """Keep it.

        Args:
            body: What it says; text or JSON.
            code: The status. Defaults to 200.
        """
        self.status_code, self._body = code, body
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.content = self.text.encode()

    def json(self):
        """The answer as data.

        Returns:
            The data.

        Raises:
            ValueError: When it is text.
        """
        if isinstance(self._body, str):
            raise ValueError("text")
        return self._body


@pytest.fixture
def net(monkeypatch, tmp_path):
    """A stand-in for the internet, with a key for every service.

    Args:
        monkeypatch: Pytest's helper.
        tmp_path: An empty folder.

    Returns:
        The list of requests: method, address, query values, headers and body.
    """
    sent = []

    def send(method, url, params=None, headers=None, json=None, data=None, **how):
        """Answer from the table; the longest part of an address that fits wins.

        Args:
            method: GET or POST.
            url: The address.
            params: Query values.
            headers: Headers.
            json: The body.
            data: A form.
            **how: The rest.

        Returns:
            The reply.
        """
        sent.append((method, url, dict(params or {}), dict(headers or {}), json if json is not None else data, how))
        fits = [k for k in ANSWERS if k in url]
        return _Reply(ANSWERS[max(fits, key=len)]) if fits else _Reply({}, 404)
    monkeypatch.setattr(hub, "sender", send)
    hub.configure({}, None, str(tmp_path / "usage.json"))
    hub._cache.clear()
    hub._minute.clear()
    for s in SERVICES:
        for e in s.env:
            monkeypatch.setenv(e, "SECRET-" + e.replace("_", "-").lower())
    monkeypatch.setenv("NTFY_TOPIC", "hestia-7f3k9q2m")
    monkeypatch.setenv("NOTION_PAGE_ID", "a" * 32)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://discord.com/api/webhooks/1/secret")
    monkeypatch.setattr("core.free_apis.requests.get", lambda url, **k: SimpleNamespace(raise_for_status=lambda: None, json=lambda: next(v for p, v in ANSWERS.items() if p in url)))
    monkeypatch.setattr("core.browser_agent.news_results", lambda *a, **k: [])
    yield sent
    hub.configure({}, None, "data/apis/usage.json")
    hub._cache.clear()
    hub._minute.clear()


def _engine(module):
    """Just enough of a module for its abilities.

    Args:
        module: Its name.

    Returns:
        The stand-in.
    """
    from zoneinfo import ZoneInfo
    return SimpleNamespace(_tz=ZoneInfo("Asia/Kolkata"), _place_for=lambda e: ("Pune", 18.52, 73.86), home_city="Pune", config={}, queries=None)


def _ask(module, text, **more):
    """Ask a module as Hestia does.

    Args:
        module: Its folder.
        text: The request.
        **more: More entities.

    Returns:
        The response.
    """
    from core.skills import classify, load
    intent = classify(text)
    assert intent and load(module).find(intent), f"{text!r} goes to {intent}"
    return load(module).handle(_engine(module), intent, {"raw_query": text, **more})


@pytest.mark.parametrize("module,text,words", ASKED, ids=[a[1] for a in ASKED])
def test_every_ability_answers(net, module, text, words):
    """The request reaches its ability, and the answer holds what the service said.

    Args:
        net: The stand-in internet.
        module: The module.
        text: The request.
        words: Parts of the answer.
    """
    out = _ask(module, text)
    assert out["data"]["status"] == "ok", out["response"]
    for w in words:
        assert w in out["response"], out["response"]
    assert "SECRET" not in json.dumps(out, default=str)
    assert not re.search(r"\bNone\b|\{\}|\[\]", out["response"]), out["response"]


def test_a_key_only_goes_to_its_own_service(net):
    """No request carries another service's key, and every host belongs to the service.

    Args:
        net: The stand-in internet.
    """
    for module, text, _ in ASKED:
        _ask(module, text)
    owner = {("SECRET-" + e.replace("_", "-").lower()): s for s in SERVICES for e in s.env}
    seen = set()
    for _, url, params, headers, body, how in net:
        for value in re.findall(r"SECRET-[a-z0-9-]+", json.dumps([url, params, headers, body])):
            assert hub.allowed(owner[value], url), (url, value)
            assert how["allow_redirects"] is False
            seen.add(value)
    assert len(seen) > 25


def test_faults_are_sentences_without_the_key(net, monkeypatch, caplog):
    """Refusals, limits and dead lines become words; the key is in none of them.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
        caplog: The log.
    """
    import requests
    caplog.set_level("DEBUG")
    for code, word in ((401, "didn't accept the key"), (429, "free limit"), (503, "has a problem"), (302, "moved"), (402, "paid plan")):
        monkeypatch.setattr(hub, "sender", lambda *a, code=code, **k: _Reply("no", code))
        with pytest.raises(ValueError, match=word):
            hub.get("tmdb", "https://api.themoviedb.org/3/configuration", ttl=0)

    def dead(method, url, params=None, **k):
        """A line that breaks, with the key in the error as requests does it.

        Args:
            method: GET.
            url: The address.
            params: Query values.
            **k: The rest.

        Raises:
            ConnectionError: Always.
        """
        raise requests.ConnectionError(f"{url}?api_key={params['api_key']}")
    monkeypatch.setattr(hub, "sender", dead)
    with pytest.raises(ValueError, match="can't reach TMDB") as got:
        hub.get("tmdb", "https://api.themoviedb.org/3/configuration", ttl=0)
    assert "SECRET" not in repr(got.value.__cause__) and "SECRET" not in caplog.text


def test_missing_key_says_what_to_do(net, monkeypatch):
    """Without a key an ability names the service and how to get one.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    monkeypatch.delenv("TMDB_API_KEY")
    out = _ask("dionysus", "where can I watch Interstellar")
    assert out["data"]["status"] == "cannot" and "how do I get a key for TMDB" in out["response"] and not net
    help_ = _ask("hestia", "how do I get a key for the movie database")["response"]
    assert "themoviedb.org" in help_ and "scripts/api_keys.py set TMDB_API_KEY" in help_
    monkeypatch.setenv("TMDB_API_KEY", "your_key_here")
    assert not hub.ready("tmdb")


def test_the_free_amount_is_kept(net, monkeypatch, tmp_path):
    """The daily limit holds over a restart; an answer from memory doesn't count; another host is refused.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
        tmp_path: An empty folder.
    """
    url = "https://api.aviationstack.com/v1/flights"
    hub.get("aviationstack", url, {"flight_iata": "AI1"})
    hub.get("aviationstack", url, {"flight_iata": "AI1"})
    assert hub.used("aviationstack") == 1
    hub.configure({}, None, str(tmp_path / "usage.json"))
    for n in (2, 3):
        hub.get("aviationstack", url, {"flight_iata": f"AI{n}"})
    with pytest.raises(ValueError, match="3 free requests"):
        hub.get("aviationstack", url, {"flight_iata": "AI4"})
    with pytest.raises(ValueError, match="isn't an address"):
        hub.get("tmdb", "https://evil.example/3")
    with pytest.raises(ValueError, match="isn't an address"):
        hub.get("tmdb", "http://api.themoviedb.org/3")
    hub.configure({"off": ["mfapi"]}, None, str(tmp_path / "usage.json"))
    assert not hub.ready("mfapi")


def test_posting_to_others_asks_first(net):
    """Discord and Notion wait for a yes, and nobody is woken by @everyone.

    Args:
        net: The stand-in internet.
    """
    from core.skills import load
    out = _ask("hestia", "post to discord: @everyone the meeting moved to 5")
    assert out["needs_confirmation"] and not net
    done = load("hestia").handle(None, out["confirm_intent"], {**out["confirm_entities"], "raw_query": "yes"})
    assert "Posted" in done["response"] and net[0][4]["allowed_mentions"] == {"parse": []}
    assert _ask("hestia", "save to notion: buy epoxy")["needs_confirmation"]


def test_a_dangerous_link_is_named(net, monkeypatch):
    """One warning is enough for a clear no.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    monkeypatch.setitem(ANSWERS, "safebrowsing.googleapis.com", {"matches": [{"threatType": "SOCIAL_ENGINEERING"}]})
    assert _ask("soteria", "is this link safe https://bad.example.com/x")["response"].startswith("Don't open it. Google lists it as phishing")


def test_test_and_status(net, monkeypatch):
    """The test names what fails; the status holds no key.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    for s in SERVICES:
        for e in s.env:
            if e not in ("TMDB_API_KEY", "WAQI_TOKEN"):
                monkeypatch.delenv(e, raising=False)
    monkeypatch.setitem(ANSWERS, "api.waqi.info/feed/pune", {"status": "error", "data": "Invalid key"})
    monkeypatch.setitem(ANSWERS, "themoviedb.org/3/configuration", {"images": {}})
    out = _ask("hestia", "test my api keys")
    assert out["data"]["working"] == ["TMDB"] and "waqi" in out["data"]["failing"]
    text = _ask("hestia", "show my api keys")["response"]
    assert "TMDB" in text and "wait for a free key" in text and "SECRET" not in text


def test_free_models_fall_back(net, monkeypatch):
    """When the first model is used up, the next one answers; a named one is asked alone.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    from core import free_models
    real = hub.sender
    monkeypatch.setattr(hub, "sender", lambda m, url, **k: _Reply("busy", 429) if "groq" in url else real(m, url, **k))
    out, who = free_models.ask("why?")
    assert out == "Because of fatigue." and who.startswith("Google Gemini")
    with pytest.raises(ValueError, match="Groq"):
        free_models.ask("why?", only="groq")


def test_hard_private_questions_stay_here(net):
    """The free models get a hard question only when you allow it and nothing in it is about you.

    Args:
        net: The stand-in internet.
    """
    from core.model_router import ModelRouter
    local = lambda *a, **k: "local"                               # noqa: E731
    on = ModelRouter({"free": {"enabled": True}}, {}, local=local)
    off = ModelRouter({}, {}, local=local)
    assert on.ask("Explain step by step why steel fails", private=False) == "Because of fatigue."
    assert on.ask("Explain step by step why steel fails") == "local"
    assert on.ask("Explain why my salary is low", private=False) == "local"
    assert off.ask("Explain step by step why steel fails", private=False) == "local"


def test_old_services_at_their_new_address(monkeypatch):
    """Countries and Indian holidays need no internet; exercises come from the new address.

    Args:
        monkeypatch: Pytest's helper.
    """
    from core import free_apis
    monkeypatch.setattr(free_apis, "_get", lambda *a, **k: pytest.fail("asked the internet"))
    assert free_apis.country_info("the UK")["capital"] == "London" and free_apis.find_country("Atlantis") is None
    pytest.importorskip("holidays")
    assert "Republic Day" in free_apis.is_public_holiday(f"{TODAY.year}-01-26", "IN")
    seen = {}
    monkeypatch.setattr(free_apis, "_get", lambda url, params=None, **k: seen.update(url=url) or {"results": [{"category": {"name": "Legs"}, "muscles": [{"name_en": "Quads"}], "translations": [{"language": 12, "name": "Accroupi"}, {"language": 2, "name": "Squats"}]}]})
    assert free_apis.exercise_lookup("squat")[0]["name"] == "Squats" and "exerciseinfo" in seen["url"]


def test_the_catalogue_is_complete():
    """Every service has what the guide needs, every key is in .env.example, and every new service is really used."""
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    code = "\n".join(p.read_text(encoding="utf-8") for d in ("core", "modules") for p in (ROOT / d).rglob("*.py") if p.name not in ("api_catalogue.py",))
    assert len(BY_ID) == len(SERVICES)
    for s in SERVICES:
        assert s.group in GROUPS and s.site.startswith("http") and s.does and s.gets, s.id
        assert s.auth in ("none", "optional", "key", "login", "local"), s.id
        for e in s.env:
            assert re.search(rf"^{e}=", example, re.M), e
        if s.auth in ("key", "login"):
            assert s.env or s.id == "google"
            assert s.steps, s.id
        if s.probe:
            assert hub.allowed(s, s.probe[0]), s.id
        if s.new and s.hosts:
            assert f'"{s.id}"' in code, f"{s.id} is in the catalogue but nothing uses it"
        if s.say:
            assert len(s.say) < 90


def test_the_guide_is_up_to_date():
    """docs/API_KEYS.md is what the catalogue gives."""
    from scripts.api_keys import GUIDE, render
    assert GUIDE.read_text(encoding="utf-8") == render(), "run python scripts/api_keys.py guide"


def test_a_key_is_saved_without_being_shown(tmp_path, monkeypatch, capsys):
    """The script keeps the rest of .env, replaces a line and prints no key.

    Args:
        tmp_path: An empty folder.
        monkeypatch: Pytest's helper.
        capsys: What is printed.
    """
    from scripts import api_keys
    env = tmp_path / ".env"
    env.write_bytes(b"# mine\r\nTMDB_API_KEY=old\r\nOTHER=1\r\n")
    monkeypatch.setattr(api_keys, "ENV", env)
    api_keys.save("TMDB_API_KEY", "0123456789abcdef")
    api_keys.save("GROQ_API_KEY", "gsk_x")
    assert env.read_bytes() == b"# mine\r\nTMDB_API_KEY=0123456789abcdef\r\nOTHER=1\r\nGROQ_API_KEY=gsk_x\r\n"
    assert "0123456789abcdef" not in capsys.readouterr().out
    with pytest.raises(ValueError):
        api_keys.save("TMDB_API_KEY", "a\nEVIL=1")


def test_the_page_shows_services_without_keys(net, monkeypatch):
    """The command centre gets every service and its state, and can test one; no key leaves.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    from flask import Flask
    from core.command import register
    app = Flask(__name__)
    ui = SimpleNamespace(app=app, devices=None)
    register(ui)
    client = app.test_client()
    raw = client.get("/api/services").get_data(as_text=True)
    assert "TMDB" in raw and "SECRET-" not in raw
    monkeypatch.setitem(ANSWERS, "themoviedb.org/3/configuration", {"images": {}})
    assert client.post("/api/services/test", json={"id": "tmdb"}).get_json() == {"ok": True, "why": "works"}
    assert client.post("/api/services/test", json={"id": "nope"}).status_code == 404


def test_free_services_in_place_of_paid_ones(net, monkeypatch):
    """Search goes to TinyFish, similar artists work without a key, and nothing asks Spotify, Brave or Serper any more.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    from modules.prometheus.nav.search import Searcher
    assert Searcher._hub("hydrogen tanks", 3)[0].url == "https://example.com/t"
    monkeypatch.delenv("LASTFM_API_KEY")
    assert "The Local Train" in _ask("dionysus", "artists like Prateek Kuhad")["response"]
    for s in SERVICES:
        assert not re.search(r"needs? a card|wants a card|Premium", s.limit), s.id
    code = "\n".join(p.read_text(encoding="utf-8") for d in ("core", "modules", "scripts") for p in (ROOT / d).rglob("*.py"))
    assert not re.search(r"api\.spotify\.com|api\.search\.brave\.com|google\.serper\.dev", code)


def test_every_service_belongs_to_its_module(net):
    """A new service is really asked from the folder of the module it is filed under, or from the shared core for Hestia herself.

    Args:
        net: The stand-in internet.
    """
    from core.api_catalogue import owners
    for s in SERVICES:
        if s.new and s.hosts:
            for o in owners(s):
                folders = [ROOT / "modules" / o] + ([ROOT / "core"] if o == "hestia" else [])
                code = "\n".join(p.read_text(encoding="utf-8") for f in folders for p in f.rglob("*.py") if p.name != "api_catalogue.py")
                assert f'"{s.id}"' in code or any(h.strip(".") in code for h in s.hosts), (s.id, o)
    out = _ask("hestia", "which services does Pluto use")["response"]
    assert "MFapi.in" in out and "TMDB" not in out
    assert "needs no service" in _ask("hestia", "what apis does oracle use")["response"]
