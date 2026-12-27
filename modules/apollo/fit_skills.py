"""
modules/apollo/fit_skills.py

Strength and running in figures, whether to train outside and when, and what your body wins back after the last cigarette.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from typing import Any

from core import api_hub as hub
from core.skills import Skills, listed, plural
from modules.apollo import body
from modules.apollo.care_skills import file_

logger = logging.getLogger(__name__)
SKILLS = Skills("apollo")
_LIFTS = {"bench press": r"bench(?:[ -]?press(?:ed)?)?", "squat": r"(?:back |front )?squat(?:s|ted)?", "deadlift": r"dead ?lift(?:s|ed)?", "overhead press": r"(?:overhead|shoulder|military)[ -]press(?:ed)?|\bohp\b", "row": r"(?:barbell |dumbbell |cable |bent[- ]over )?row(?:s|ed)?", "pull-up": r"(?:weighted )?(?:pull|chin)[- ]?ups?", "lat pulldown": r"(?:lat )?pull ?downs?", "biceps curl": r"(?:bicep|biceps|barbell|dumbbell|hammer)? ?curl(?:s|ed)?",
          "leg press": r"leg[- ]press(?:ed)?", "hip thrust": r"hip ?thrusts?", "lunge": r"lunges?", "dip": r"dips?", "romanian deadlift": r"(?:romanian deadlift|rdl)s?", "incline press": r"incline(?: bench| dumbbell)?[ -]?press(?:ed)?", "triceps extension": r"triceps? (?:extension|pushdown)s?", "calf raise": r"calf raises?"}
_L = "|".join(sorted(_LIFTS.values(), key=len, reverse=True))


def one_rep(kg: float, reps: int) -> float:
    """The weight you could lift once (mean of Epley and Brzycki).

    Args:
        kg (float): The weight.
        reps (int): How often.

    Returns:
        float: kg; beyond 12 repetitions it is a guess.
    """
    reps = min(reps, 20)
    return kg if reps <= 1 else (kg * (1 + reps / 30) + kg * 36 / (37 - reps)) / 2


def _lift(words: str) -> str:
    """The lift some words name.

    Args:
        words (str): Such as "bench pressed".

    Returns:
        str: Its name, or "".
    """
    return next((k for k in ("romanian deadlift", *_LIFTS) if re.fullmatch(_LIFTS[k], words.strip(), re.I)), "")


@SKILLS.add("apollo_strength_log", rf"(?:log |i (?:did |just did )?|did )?(?P<l>{_L})(?: of| at|:| with)? (?P<kg>\d+(?:\.\d+)?) ?(?P<u>kg|kilos?|lbs?|pounds?)(?:,)? ?(?:for |x )?(?:(?P<s>\d+) ?(?:x|sets? (?:of|x)|\*) ?)?(?P<r>\d+)(?: ?(?:reps?|times|repetitions))?", rf"(?:log |i (?:did |just did )?|did )?(?P<s2>\d+) ?(?:x|sets? (?:of|x)) ?(?P<r2>\d+)(?: reps?(?: of)?)? (?P<l2>{_L}) (?:at|with|of) (?P<kg2>\d+(?:\.\d+)?) ?(?P<u2>kg|kilos?|lbs?|pounds?)")
def strength_log(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep a lift with weight, sets and repetitions; it names records and what to load next time.

    Say, for example: "bench press 60 kg 3x8".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``l`` the lift, ``kg``, ``s`` sets, ``r`` repetitions.

    Returns:
        tuple[str, dict]: What was kept.

    Raises:
        ValueError: When the figures can't be right.
    """
    g = lambda k: m.get(k) or m.get(k + "2")                      # noqa: E731
    lift, kg, sets, reps = _lift(g("l") or ""), float(g("kg") or 0), int(g("s") or 1), int(g("r") or 0)
    if (g("u") or "").lower().startswith(("lb", "pound")):
        kg = round(kg * 0.4536, 1)
    if not lift or not 1 <= kg <= 600 or not 1 <= reps <= 100 or not 1 <= sets <= 20:
        raise ValueError("Say it like \"bench press 60 kg 3x8\"")
    f = file_()
    old = f.all("lift", lift)
    best = max((one_rep(r["kg"], r["reps"]) for r in old), default=0.0)
    now = one_rep(kg, reps)
    f.add("lift", lift, kg=kg, sets=sets, reps=reps, day=date.today().isoformat())
    out = f"{lift.capitalize()}: {kg:g} kg, {sets} x {reps}. That equals about {now:.0f} kg once."
    if old and now > best * 1.005:
        out += f" Your best so far (before: {best:.0f} kg)!"
    step = 5 if lift in ("squat", "deadlift", "leg press", "hip thrust") else 2.5
    out += f" Next time: {kg + step:g} kg for {sets} x {max(3, reps - 3)}." if reps >= 10 else f" Next time try {sets} x {reps + 1} with the same weight."
    return out + " Stop a repetition or two before you fail, and never through pain.", {"lift": lift, "once": round(now, 1), "record": bool(old and now > best * 1.005)}


@SKILLS.add("apollo_strength_progress", rf"(?:show|how(?:'s| is))(?: me)? my (?:(?P<l>{_L})|strength|lifts?|lifting)(?: (?:progress|history|going|doing|developing|records?))?", rf"what(?:'s| is) my (?P<l2>{_L})? ?(?:max|1 ?rm|one rep max|pr|record|personal best)")
def strength_progress(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """How your lifts grow, with records, and against your body weight.

    Say, for example: "show my strength progress".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``l`` one lift. Optional.

    Returns:
        tuple[str, dict]: The course.

    Raises:
        ValueError: When none is kept.
    """
    want = _lift(m.get("l") or m.get("l2") or "")
    rows = file_().all("lift", want or None)
    if not rows:
        raise ValueError(f"No {want or 'lift'} is noted yet. Say \"{want or 'bench press'} 60 kg 3x8\"")
    from modules.apollo.vital_skills import weight_of
    own, out, data = weight_of(ap), [], {}
    for lift in dict.fromkeys(r["name"] for r in rows):
        mine = [r for r in rows if r["name"] == lift]
        once = [(r["day"], one_rep(r["kg"], r["reps"]), r) for r in mine]
        top = max(once, key=lambda x: x[1])
        data[lift] = round(top[1], 1)
        line = f"- {lift.capitalize()}: best {top[1]:.0f} kg once (from {top[2]['kg']:g} kg x {top[2]['reps']} on {top[0]})" + (f", {top[1] / own:.2f} times your weight" if own else "")
        first = once[0]
        days = (date.fromisoformat(once[-1][0]) - date.fromisoformat(first[0])).days
        if days >= 14:
            line += f"; {'up' if once[-1][1] >= first[1] else 'down'} {abs(once[-1][1] / first[1] - 1):.0%} in {plural(round(days / 7), 'week')}"
        recent = [x[1] for x in once if x[0] >= (date.today() - timedelta(days=28)).isoformat()]
        if len(recent) >= 5 and max(recent[-3:]) < max(recent[:-3]) * 1.005:
            line += ". It has stood still for a while: sleep and protein first, then a lighter week, then other repetitions"
        out.append(line)
    return "\n".join(out), {"lifts": data}


_KM = {"5k": 5.0, "10k": 10.0, "half marathon": 21.0975, "half": 21.0975, "marathon": 42.195, "mile": 1.609}
_DIST = r"(?:\d+(?:\.\d+)?) ?(?:km|k|kilomet(?:re|er)s?|miles?|m)\b|half marathon|marathon|a mile"
_CLOCK = r"(?:\d{1,2}:)?\d{1,2}:\d{2}|\d+(?:\.\d+)? ?(?:minutes?|mins?|hours?)"


def _km(t: str) -> float:
    """A distance.

    Args:
        t (str): Such as "10k" or "half marathon".

    Returns:
        float: Kilometres.
    """
    t = t.lower().strip()
    if t in _KM:
        return _KM[t]
    n = float(re.sub(r"[^\d.]", "", t) or 1)
    return n * 1.609 if "mile" in t else n / 1000 if re.search(r"\dm$|\d m$", t) else n


def _secs(t: str) -> float:
    """A time.

    Args:
        t (str): "25:00", "1:45:30" or "25 minutes".

    Returns:
        float: Seconds.
    """
    if ":" in t:
        x = 0
        for p in t.split(":"):
            x = x * 60 + int(p)
        return float(x)
    return float(re.sub(r"[^\d.]", "", t)) * (3600 if "hour" in t else 60)


def clock(s: float) -> str:
    """Seconds as a runner writes them.

    Args:
        s (float): The time.

    Returns:
        str: "25:00" or "1:45:30".
    """
    s = round(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


@SKILLS.add("apollo_race_time", rf"(?:if )?i (?:can )?(?:ran|run|did|finished) (?:a )?(?P<d>{_DIST}) in (?P<t>{_CLOCK})[,.;]? (?:how fast|what|which|predict|can i|estimate).*?(?P<g>{_DIST})?.*", rf"predict my (?P<g2>{_DIST})(?: time)? (?:from|with) (?:a )?(?P<d2>{_DIST}) in (?P<t2>{_CLOCK})", rf"(?:what are|calculate) my (?:running|training) paces (?:from|for|with) (?:a )?(?P<d3>{_DIST}) in (?P<t3>{_CLOCK})")
def race_time(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a race over one distance says about others (Riegel), and the paces to train at.

    Say, for example: "predict my 10k from 5 km in 25:00".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``d`` and ``t`` what you ran, ``g`` the distance you want.

    Returns:
        tuple[str, dict]: Times and paces.

    Raises:
        ValueError: When no one runs that fast, or that slowly.
    """
    d, t = _km(m.get("d") or m.get("d2") or m["d3"]), _secs(m.get("t") or m.get("t2") or m["t3"])
    pace = t / d
    if not 0.4 <= d <= 100 or not 140 <= pace <= 1200:
        raise ValueError("That can't be right. Say, for example, \"predict my 10k from 5 km in 25:00\"")
    rest = re.findall(_DIST, text, re.I)
    goal = [_km(m.get("g") or m.get("g2") or "")] if m.get("g") or m.get("g2") else [_km(rest[-1])] if len(rest) > 1 else [5, 10, 21.0975, 42.195]
    names = {5: "5 km", 10: "10 km", 21.0975: "half marathon", 42.195: "marathon"}
    got = {names.get(g, f"{g:g} km"): t * (g / d) ** 1.06 for g in goal if abs(g - d) > 0.01}
    out = [f"{d:g} km in {clock(t)} is {clock(pace)} a km. The same shape gives: " + "; ".join(f"{k} in {clock(v)} ({clock(v / g)} a km)" for (k, v), g in zip(got.items(), [g for g in goal if abs(g - d) > 0.01])) + ". That holds only when you have trained for the longer distance."]
    ten = t * (10 / d) ** 1.06 / 10
    out.append(f"Training paces a km: easy {clock(ten * 1.2)} to {clock(ten * 1.33)}, steady {clock(ten * 1.05)} to {clock(ten * 1.1)}, short intervals {clock(ten * 0.92)} to {clock(ten * 0.95)}. Four of five runs easy.")
    return "\n".join(out), {"pace": round(pace), "times": {k: round(v) for k, v in got.items()}}


def _hour(h: dict) -> tuple[float, list[str]]:
    """How good an hour is for sport outside.

    Args:
        h (dict): ``feels``, ``pm25``, ``uv``, ``rain`` (%), ``wind`` (km/h).

    Returns:
        tuple[float, list[str]]: 0 to 10, and what speaks against it.
    """
    s, why = 10.0, []
    feels, pm, uv, rain, wind = h["feels"], h["pm25"], h["uv"], h["rain"], h["wind"]
    for bad, cost, say in ((feels is not None and feels >= 41, 7, f"it feels like {feels:.0f} °C, dangerous" if feels is not None else ""), (feels is not None and 32 <= feels < 41, 3, f"it feels like {feels:.0f} °C" if feels is not None else ""), (feels is not None and feels <= 0, 3, f"it feels like {feels:.0f} °C" if feels is not None else ""),
                           (pm is not None and pm > 90, 7, f"fine dust of {pm:.0f} µg/m³, too much for sport" if pm is not None else ""), (pm is not None and 60 < pm <= 90, 4, f"fine dust of {pm:.0f} µg/m³" if pm is not None else ""), (pm is not None and 30 < pm <= 60, 1.5, f"fine dust of {pm:.0f} µg/m³" if pm is not None else ""), (uv is not None and uv >= 8, 2, f"UV {uv:.0f}, very strong sun" if uv is not None else ""), (uv is not None and 6 <= uv < 8, 1, f"UV {uv:.0f}" if uv is not None else ""),
                           (rain is not None and rain >= 60, 2, f"{rain:.0f}% chance of rain" if rain is not None else ""), (wind is not None and wind >= 40, 2, f"wind of {wind:.0f} km/h" if wind is not None else "")):
        if bad:
            s -= cost
            why.append(say)
    return max(0.0, s), why


@SKILLS.add("apollo_outside", r"(?:is it|would it be) (?:good|safe|ok(?:ay)?|a good idea|healthy|too hot|too polluted) (?:to|for) (?:run|walk|exercise|cycle|train|jog|running|walking|cycling|jogging|exercising|work ?out)(?:ing)?(?: outside| outdoors)?(?: (?:now|today|tomorrow))?(?: in (?P<p>(?!the |a |this |my )[A-Za-z .]+?))?(?: (?:now|today|tomorrow))?", r"(?:when|what time) (?:is (?:the )?best(?: time)? to|should i) (?:run|walk|exercise|cycle|train|jog|go (?:running|walking|cycling|jogging|for a (?:run|walk|ride)))(?: outside| outdoors)?(?: (?:today|tomorrow))?(?: in (?P<p2>(?!the |a |this |my )[A-Za-z .]+?))?(?: (?:today|tomorrow))?")
def outside(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """The best hours for sport outside: heat, fine dust, sun, rain and wind hour by hour, and what your health adds.

    Say, for example: "when is the best time to run in Pune".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``p`` the place. Optional.

    Returns:
        tuple[str, dict]: The hours.

    Raises:
        ValueError: When the place isn't known or the forecast is missing.
    """
    place = (m.get("p") or m.get("p2") or "").strip()
    if place:
        name, lat, lon = hub.locate(place)
    else:
        spot = ap.queries.ask("mnemosyne", "device_location", {}, default=None)
        if isinstance(spot, dict) and spot.get("lat") is not None:
            name, lat, lon = str(ap.queries.ask("mnemosyne", "location_label", {}, default="") or "where you are"), float(spot["lat"]), float(spot["lon"])
        else:
            raise ValueError("I don't know where you are. Say, for example, \"when is the best time to run in Pune\"")
    w = hub.get("openmeteo", "https://api.open-meteo.com/v1/forecast", {"latitude": round(lat, 2), "longitude": round(lon, 2), "hourly": "apparent_temperature,uv_index,precipitation_probability,wind_speed_10m", "forecast_days": 2, "timezone": "auto"}, ttl=1800) or {}
    try:
        air = hub.get("openmeteo", "https://air-quality-api.open-meteo.com/v1/air-quality", {"latitude": round(lat, 2), "longitude": round(lon, 2), "hourly": "pm2_5", "forecast_days": 2, "timezone": "auto"}, ttl=1800) or {}
    except ValueError:
        logger.info("No air quality for the hours outside.", exc_info=True)
        air = {}
    h, a = w.get("hourly") or {}, dict(zip((air.get("hourly") or {}).get("time") or [], (air.get("hourly") or {}).get("pm2_5") or []))
    now = datetime.now()
    day = now.date() + timedelta(days="tomorrow" in text.lower())
    rows = []
    for i, t in enumerate(h.get("time") or []):
        at = datetime.fromisoformat(t)
        if at.date() != day or not 5 <= at.hour <= 21 or at < now - timedelta(hours=1):
            continue
        rows.append((at, *_hour({"feels": h["apparent_temperature"][i], "uv": h["uv_index"][i], "rain": h["precipitation_probability"][i], "wind": h["wind_speed_10m"][i], "pm25": a.get(t)})))
    if not rows:
        raise ValueError("There is no forecast left for today. Ask for tomorrow")
    top = max(r[1] for r in rows)
    good = [r for r in rows if r[1] >= max(6.0, top - 1)]
    out = []
    if rows[0][0].date() == now.date():
        out.append(f"Now in {name}: " + ("fine" if rows[0][1] >= 7 else "possible, but go easy" if rows[0][1] >= 4 else "better not") + (f" ({', '.join(rows[0][2])})" if rows[0][2] else "") + ".")
    if good:
        runs: list[list[datetime]] = []
        for r in good:
            if runs and r[0] - runs[-1][-1] == timedelta(hours=1):
                runs[-1].append(r[0])
            else:
                runs.append([r[0]])
        out.append(f"Best {'tomorrow' if day != now.date() else 'today'}: " + listed([f"{x[0]:%H:%M} to {(x[-1] + timedelta(hours=1)):%H:%M}" for x in runs[:3]]) + ".")
    else:
        worst = max(rows, key=lambda r: r[1])
        out.append(f"No hour is good. The least bad is {worst[0]:%H:%M} ({', '.join(worst[2])}). Train inside: \"give me a 30 minute home workout\".")
    if not a:
        out.append("I have no figures for the air.")
    ill = " ".join(r["name"] for r in file_().all("record") if r.get("sort") in ("condition", "diagnosis"))
    if re.search(r"asthma|copd|heart|lung|pregnan", ill, re.I):
        out.append(f"With {next(x for x in re.findall(r'asthma|copd|heart|lung|pregnan', ill, re.I)).lower()} in your medical file take stricter limits: inside from 60 µg/m³ of fine dust, your reliever with you, and slower in heat." if not re.search("pregnan", ill, re.I) else "In pregnancy avoid heat above 32 °C and bad air, and drink more.")
    return " ".join(out), {"best": [r[0].isoformat() for r in good], "place": name}


#: hours after the last cigarette | what happens (CDC, NHS)
_AFTER = ((0.33, "pulse and blood pressure begin to fall"), (12, "the carbon monoxide in your blood is back to normal"), (24, "the risk of a heart attack begins to fall"), (48, "smell and taste come back"), (72, "breathing gets easier, and the worst craving is behind you"), (24 * 14, "blood flows better; walking and stairs get easier"), (24 * 90, "the lungs work noticeably better, less coughing"), (24 * 365, "the extra risk for the heart has halved"), (24 * 365 * 5, "the risk of a stroke is much lower"), (24 * 365 * 10, "the risk of dying from lung cancer has halved"), (24 * 365 * 15, "the risk for the heart is that of someone who never smoked"))


@SKILLS.add("apollo_quit_smoking", r"i (?:quit|stopped|gave up) (?:smoking|cigarettes|tobacco|gutkha|vaping)(?: (?P<d>.+?))?(?:,? (?:i )?(?:smoked |used )?(?P<n>\d+) (?:cigarettes )?(?:a|per) day)?(?:,? (?:at |for )?(?:₹|rs\.? ?)(?P<c>\d+(?:\.\d+)?) (?:a|per) (?:cigarette|piece))?", r"(?:how (?:long|many days) (?:have i been|am i) (?:smoke[- ]free|without (?:smoking|cigarettes))|how is my (?P<s>quitting|smoke[- ]free time)(?: going)?)", r"i (?P<x>smoked (?:again|a cigarette|one)|relapsed)(?: today)?", r"(?:help me|how do i|i want to) (?P<h>(?:quit|stop) (?:smoking|tobacco|gutkha|vaping))", r"i(?:'m| am) craving (?P<k>a cigarette|a smoke|nicotine|tobacco)")
def quit_smoking(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Days without tobacco, what the body has won back, money saved, and help with a craving.

    Say, for example: "I quit smoking today".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``d`` since when, ``n`` how many a day, ``c`` the price of one; ``x`` after a cigarette; ``h`` or ``k`` for help.

    Returns:
        tuple[str, dict]: The state.

    Raises:
        ValueError: When no day is noted.
    """
    f = file_()
    if m.get("k"):
        return "A craving peaks and passes within 3 to 5 minutes. Now: drink a glass of water, walk around the block or up the stairs, breathe out long ten times, keep your hands busy. Delay it, don't argue with it. National quitline, free: 1800 11 2356.", {}
    if m.get("h"):
        return ("What works best is nicotine replacement (patch plus gum or lozenge) or tablets from a doctor, together with someone who coaches you; that more than doubles your chances. Choose a day within two weeks, tell people, throw everything away, and plan what you do instead after meals and with tea.\n"
                "National tobacco quitline of India, free: 1800 11 2356. Or give a missed call to 011 22901701 (mCessation). Then tell me \"I quit smoking today, 10 a day, ₹18 per cigarette\"."), {}
    s = f.one("quit", "tobacco")
    if m.get("x"):
        if s:
            f.change(s["id"], since=datetime.now().isoformat(timespec="minutes"), slips=int(s.get("slips") or 0) + 1)
        return "One cigarette isn't a failure; most people need several tries, and each one teaches you a trigger. What was it this time? The clock starts again now.", {}
    if not m.get("s") and re.match(r"\s*(?:hey hestia,? )?i (?:quit|stopped|gave)", text, re.I):
        from core.dates import resolve_day
        said = re.sub(r"^(?:on|since) ", "", (m.get("d") or "today").strip(" ,"))
        d = resolve_day(said, date.today()) or date.today()
        d = d.replace(year=d.year - 1) if d > date.today() else d
        at = datetime.now() if d == date.today() else datetime.combine(d, datetime.min.time())
        f.put("quit", "tobacco", since=at.isoformat(timespec="minutes"), n=int(m["n"]) if m.get("n") else None, cost=float(m["c"]) if m.get("c") else None)
        s = f.one("quit", "tobacco")
        f.put("profile", body.ME, smokes=False)
    if not s:
        raise ValueError("Tell me when you stopped: \"I quit smoking on 1 December, 10 a day, ₹18 per cigarette\"")
    hours = (datetime.now() - datetime.fromisoformat(s["since"])).total_seconds() / 3600
    done, to = [w for h, w in _AFTER if hours >= h], next(((h, w) for h, w in _AFTER if hours < h), None)
    out = f"{plural(int(hours // 24), 'day')} without tobacco." if hours >= 24 else f"{plural(int(hours), 'hour')} without tobacco."
    out += f" Already: {done[-1]}." if done else ""
    if to:
        left = to[0] - hours
        out += f" Next, in {plural(round(left / 24), 'day') if left >= 24 else plural(max(1, round(left)), 'hour')}: {to[1]}."
    n = int(hours / 24 * (s.get("n") or 0))
    if n:
        out += f" That is about {n:,} not smoked" + (f" and ₹{n * s['cost']:,.0f} saved" if s.get("cost") else "") + "."
    return out, {"hours": round(hours, 1), "not_smoked": n}

