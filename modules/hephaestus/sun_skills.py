"""
modules/hephaestus/sun_skills.py

What a photovoltaic system gives in a year at some place, also with panels that take light on both sides. The weather is a typical year
from PVGIS, made from twenty years of satellite pictures; without the internet a cloudless year stands in as an upper limit.
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

from core import api_hub as hub
from core.skills import Skills
from modules.hephaestus.dynamics_skills import _NUM, named
from modules.hephaestus.power_skills import efficiency
from modules.hephaestus.science_skills import _plt, _save

SKILLS = Skills("hephaestus")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_GROUND = {"grass": 0.2, "soil": 0.17, "sand": 0.35, "concrete": 0.3, "white roof": 0.65, "white paint": 0.7, "snow": 0.75, "water": 0.08, "asphalt": 0.12}
_SIDES = {"north-east": 45, "south-east": 135, "south-west": 225, "north-west": 315, "north": 0, "east": 90, "south": 180, "west": 270}


def _pvlib() -> Any:
    """The library for photovoltaics.

    Returns:
        Any: ``pvlib``.

    Raises:
        ValueError: When it is missing.
    """
    try:
        import pvlib
        import pvlib.bifacial.infinite_sheds  # noqa: F401
    except ImportError:
        raise ValueError("This needs one more package: pip install pvlib") from None
    return pvlib


def typical_year(lat: float, lon: float) -> Any:
    """A typical year of sun and temperature from PVGIS.

    Args:
        lat (float): Latitude.
        lon (float): Longitude.

    Returns:
        Any: A table by the hour (UTC, 1990 as its year) with ``ghi``, ``dni``, ``dhi``, ``temp_air`` and ``wind_speed``.

    Raises:
        ValueError: When the service can't say.
    """
    import pandas as pd
    d = hub.get("pvgis", "https://re.jrc.ec.europa.eu/api/v5_3/tmy", {"lat": round(lat, 2), "lon": round(lon, 2), "outputformat": "json"}, ttl=86400 * 30, timeout=40)
    rows = ((d or {}).get("outputs") or {}).get("tmy_hourly") or []
    if len(rows) < 8700:
        raise ValueError("PVGIS has no typical year for that place")
    t = pd.DataFrame(rows)
    when = pd.to_datetime(t["time(UTC)"], format="%Y%m%d:%H%M", utc=True)
    t = t.rename(columns={"G(h)": "ghi", "Gb(n)": "dni", "Gd(h)": "dhi", "T2m": "temp_air", "WS10m": "wind_speed"})[["ghi", "dni", "dhi", "temp_air", "wind_speed"]].astype(float)
    t.index = pd.DatetimeIndex([w.replace(year=1990, minute=0) for w in when])
    return t.sort_index()


def clear_year(lat: float, lon: float) -> Any:
    """A year without one cloud, worked out here.

    Args:
        lat (float): Latitude.
        lon (float): Longitude.

    Returns:
        Any: As ``typical_year``, with 25 °C and a light wind all year.
    """
    import pandas as pd
    pv = _pvlib()
    at = pd.date_range("1990-01-01", "1990-12-31 23:00", freq="1h", tz="UTC")
    sky = pv.location.Location(lat, lon).get_clearsky(at + pd.Timedelta("30min"), model="simplified_solis", aod700=0.2, precipitable_water=2.5)
    return sky.set_axis(at)[["ghi", "dni", "dhi"]].assign(temp_air=25.0, wind_speed=2.0)


def yearly(t: Any, lat: float, lon: float, kwp: float, tilt: float, facing: float, *, bifacial: bool = False, albedo: float = 0.2, gcr: float = 0.4, height: float = 1.0, back: float = 0.75, losses: float = 0.14, loss_per_k: float = -0.0035) -> dict:
    """What a system gives, by the hour and the month.

    Args:
        t (Any): From ``typical_year`` or ``clear_year``.
        lat (float): Latitude.
        lon (float): Longitude.
        kwp (float): Size in kWp.
        tilt (float): Degrees from flat.
        facing (float): Degrees from north; 180 is south.
        bifacial (bool): Whether the back takes light as well. Defaults to ``False``.
        albedo (float): Share of light the ground gives back. Defaults to ``0.2``.
        gcr (float): Panel length over the distance between rows. Defaults to ``0.4``.
        height (float): Height of the middle of the panel over the ground, in panel lengths. Defaults to ``1.0``.
        back (float): How well the back works against the front. Defaults to ``0.75``.
        losses (float): Dirt, wiring, mismatch and the like. Defaults to ``0.14``.
        loss_per_k (float): Change of power for each kelvin above 25 °C. Defaults to ``-0.0035``.

    Returns:
        dict: ``months`` (kWh), ``year`` (kWh), ``front`` and ``rear`` (kWh/m²), ``gain`` (share that the back adds to the light) and ``share`` (of the hours at full power).
    """
    import pandas as pd
    pv = _pvlib()
    mid = t.index + pd.Timedelta("30min")                          # the sun of the middle of each hour
    sun = pv.solarposition.get_solarposition(mid, lat, lon).set_axis(t.index)
    extra = pd.Series(np.asarray(pv.irradiance.get_extra_radiation(mid)), index=t.index)
    if bifacial:
        r = pv.bifacial.infinite_sheds.get_irradiance(tilt, facing, sun["apparent_zenith"], sun["azimuth"], gcr, height, 1 / gcr, t["ghi"], t["dhi"], t["dni"], albedo, model="haydavies", dni_extra=extra, bifaciality=back)
        front, rear = (np.nan_to_num(np.asarray(r[k], float)).clip(0) for k in ("poa_front", "poa_back"))
    else:
        r = pv.irradiance.get_total_irradiance(tilt, facing, sun["apparent_zenith"], sun["azimuth"], t["dni"], t["ghi"], t["dhi"], dni_extra=extra, albedo=albedo, model="haydavies")
        front, rear = np.nan_to_num(np.asarray(r["poa_global"], float)).clip(0), np.zeros(len(t))
    light = front + back * rear * bifacial
    cell = pv.temperature.sapm_cell(light, t["temp_air"].to_numpy(), t["wind_speed"].to_numpy(), -3.47, -0.0594, 3)
    dc = light / 1000 * kwp * (1 + loss_per_k * (np.asarray(cell) - 25)) * (1 - losses)
    ac = np.minimum(dc * 0.96, kwp)
    out = pd.Series(ac, index=t.index)
    months = [float(v) for v in out.groupby(out.index.month).sum()]
    return {"months": months, "year": sum(months), "front": float(front.sum() / 1000), "rear": float(rear.sum() / 1000), "gain": float(back * rear.sum() / front.sum()) if bifacial else 0.0, "share": sum(months) / (kwp * 8760)}


def best_tilt(t: Any, lat: float, lon: float, **more: float) -> tuple[float, float]:
    """The fixed slope that gives the most in a year, facing the equator.

    Args:
        t (Any): A year of weather.
        lat (float): Latitude.
        lon (float): Longitude.
        **more (float): As for ``yearly``. Optional.

    Returns:
        tuple[float, float]: Degrees, and kWh for each kWp.
    """
    face = 180 if lat >= 0 else 0
    row = [(yearly(t, lat, lon, 1, a, face, **more)["year"], a) for a in range(0, 61, 5)]
    near = max(row)[1]
    v, a = max((yearly(t, lat, lon, 1, x, face, **more)["year"], x) for x in range(max(0, near - 4), near + 5))
    return float(a), v


@SKILLS.add("hephaestus_solar_year", r"(?:calculate |estimate |simulate |model |what(?:'s| is) )?(?:the )?(?:yearly |annual |bifacial )*(?:solar panels?|pv|photovoltaic|bifacial)(?: (?:pv|panels?|system|plant|array|power|energy))* (?:yield|output|production|generation|irradiance|irradiation)(?: (?:throughout|over|for|in|of) (?:the |a )?year)?\b(?P<w>.*)",
            r"(?:how much|what) (?:would|could|does|do) (?:a |an )?(?P<w2>\d+(?:\.\d+)? ?k ?wp?\b.*(?:solar|pv|panels?|bifacial).*)", r"(?:what(?:'s| is) the )?(?:best|optimal|optimum) (?:tilt|slope|angle)(?: angle)? (?:for|of) (?:solar )?(?:panels?|pv)(?: modules?)? (?P<w3>(?:in|at|for) .+)")
def solar_year(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A year of solar power at a place, month by month, for ordinary or two-sided panels, with the best slope.

    Say, for example: "solar panel output in Pune 5 kW tilt 20".

    Args:
        engine (Any): Hephaestus.
        text (str): "bifacial pv output in Jaisalmer 10 kW tilt 25 on sand".
        m (dict): Nothing more.

    Returns:
        tuple[str, dict]: The yield.

    Raises:
        ValueError: When the place is missing.
    """
    _pvlib()
    spot = re.search(rf"({_NUM})\s*°?\s*([NS])[, ]+({_NUM})\s*°?\s*([EW])\b", text)
    words = re.search(r"\b(?:in|at|near) (?P<p>(?!the\b|a\b|\d)[A-Za-z][\w.' -]*?)(?= (?:with|tilt|facing|on|for|throughout|over|at|using|\d)|,|\?|$)", text, re.I)
    if spot:
        name, lat, lon = f"{spot[1]}{spot[2]} {spot[3]}{spot[4]}", float(spot[1]) * (1 if spot[2] == "N" else -1), float(spot[3]) * (1 if spot[4] == "E" else -1)
    elif words:
        try:
            name, lat, lon = hub.locate(words["p"])
        except ValueError as exc:
            raise ValueError(f"{exc}. You can also give coordinates: \"solar panel output at 18.5 N 73.9 E 5 kW\"") from exc
    else:
        raise ValueError("Where? Say it like \"bifacial pv output in Pune 5 kW tilt 20\", or give coordinates such as 18.5 N 73.9 E")
    low = text.lower()
    kwp = named(text, "k ?wp?", default=1.0, unit=True) or 1.0
    ground = next((g for g in _GROUND if g in low), "")
    both = "bifacial" in low or "two-sided" in low
    more = {"bifacial": both, "albedo": named(text, "albedo", default=None) or _GROUND.get(ground, 0.2), "gcr": min(0.9, max(0.1, named(text, "gcr", "ground coverage(?: ratio)?", default=0.4) or 0.4)), "losses": 1 - efficiency(text, "system", 0.86)}
    note = ""
    try:
        t = typical_year(lat, lon)
    except ValueError as exc:
        t, note = clear_year(lat, lon), f"I couldn't get real weather ({exc}), so this is a year without a single cloud: an upper limit; real weather gives clearly less. "
    tilt0, top = best_tilt(t, lat, lon, **more)
    tilt = named(text, "tilt(?:ed)?(?: angle)?", "slope", default=None)
    tilt = tilt0 if tilt is None or not 0 <= tilt <= 90 else tilt
    side = next((s for s in _SIDES if re.search(rf"\bfacing {s.replace('-', '[- ]?')}\b|\b{s.replace('-', '[- ]?')}[- ]facing\b", low)), "")
    facing = named(text, "azimuth", default=None)
    facing = float(facing if facing is not None else _SIDES[side] if side else 180 if lat >= 0 else 0)
    r = yearly(t, lat, lon, kwp, tilt, facing, **more)
    hi, lo = int(np.argmax(r["months"])), int(np.argmin(r["months"]))
    lines = [f"{name}: {kwp:g} kWp of {'two-sided' if both else 'ordinary'} panels at {tilt:g}° give about {r['year']:,.0f} kWh a year, {r['year'] / kwp:,.0f} for each kWp ({r['share']:.1%} of full power all year). Most in {_MONTHS[hi]} ({r['months'][hi]:,.0f} kWh), least in {_MONTHS[lo]} ({r['months'][lo]:,.0f})."]
    data = {"place": name, "kwh": round(r["year"]), "per_kwp": round(r["year"] / kwp), "months": [round(x, 1) for x in r["months"]], "tilt": tilt, "best_tilt": tilt0, "clear_sky": bool(note)}
    if both:
        plain = yearly(t, lat, lon, kwp, tilt, facing, **{**more, "bifacial": False})
        lines.append(f"The front gets {r['front']:,.0f} kWh/m² and the back {r['rear']:,.0f}; over {ground or 'ground'} that gives back {more['albedo']:.0%} of the light, the back adds {r['gain']:.1%}. One-sided panels standing free would give {plain['year']:,.0f} kWh.")
        data |= {"front_kwh_m2": round(r["front"]), "rear_kwh_m2": round(r["rear"]), "rear_gain": round(r["gain"], 4)}
    lines.append(f"The best fixed slope is {tilt0:.0f}°" + (f" ({top * kwp:,.0f} kWh)." if abs(tilt - tilt0) > 0.5 or abs(facing - (180 if lat >= 0 else 0)) > 5 else "."))
    fig, ax = _plt().subplots(figsize=(6.6, 3.6))
    ax.bar(_MONTHS, r["months"], color="#2a78d6", width=0.7)
    ax.set_ylabel("kWh")
    data["file"] = _save(fig, "solar year")
    lines.append(f"{note or 'Weather: a typical year from PVGIS. '}Taken as {more['losses']:.0%} lost to dirt, wires and mismatch, and no shade. Picture: {data['file']}")
    return "\n".join(lines), data
