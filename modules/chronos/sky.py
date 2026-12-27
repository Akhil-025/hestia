"""Air quality, sunrise and sunset, daylight and UV, from Open-Meteo (free, no key).

Air: the current PM2.5 and PM10 are put on India's CPCB scale (Good ... Severe) as well as the US AQI. CPCB bands are
defined on 24-hour averages, so a reading from the last hour is labelled as an indication, not the official index.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# CPCB National AQI breakpoints (µg/m³, 24-hour): PM2.5 and PM10 upper bounds per category.
_CPCB = [("Good", 30, 50), ("Satisfactory", 60, 100), ("Moderate", 90, 250), ("Poor", 120, 350),
         ("Very Poor", 250, 430), ("Severe", float("inf"), float("inf"))]
_CPCB_ADVICE = {
    "Good": "fine for everyone",
    "Satisfactory": "fine, though very sensitive people may notice it",
    "Moderate": "people with asthma, heart or lung trouble should go easy outdoors",
    "Poor": "cut down long or hard exercise outside; a mask (N95) helps",
    "Very Poor": "avoid exercising outdoors; keep windows shut and wear an N95 outside",
    "Severe": "stay indoors if you can, run a purifier, and wear an N95 if you must go out",
}
_US = [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"), (200, "Unhealthy"),
       (300, "Very unhealthy"), (float("inf"), "Hazardous")]


def india_band(pm25: Optional[float], pm10: Optional[float]) -> Optional[str]:
    """The worse of the PM2.5 and PM10 CPCB categories.

    Args:
        pm25 (Optional[float]): Fine dust up to 2.5 micrometres, in micrograms per cubic metre.
        pm10 (Optional[float]): Fine dust up to 10 micrometres, in micrograms per cubic metre.

    Returns:
        Optional[str]: The worse of the PM2.5 and PM10 CPCB categories.
    """
    worst = -1
    for value, col in ((pm25, 1), (pm10, 2)):
        if value is None:
            continue
        for i, row in enumerate(_CPCB):
            if value <= row[col]:
                worst = max(worst, i)
                break
    return _CPCB[worst][0] if worst >= 0 else None


def us_band(aqi: Optional[float]) -> Optional[str]:
    """Name an air quality index on the American scale.

    Args:
        aqi (Optional[float]): The air quality index; None when it is unknown.

    Returns:
        Optional[str]: An air quality index on the American scale. None if ``aqi is None``.
    """
    if aqi is None:
        return None
    return next(label for top, label in _US if aqi <= top)


def fetch_air(lat: float, lon: float, tz: str, http: Callable = None) -> dict:
    """Fetch the air quality of a place.

    Args:
        lat (float): Latitude in degrees.
        lon (float): Longitude in degrees.
        tz (str): Time zone to use.
        http (Callable): Fetches an address; for tests. Optional.

    Returns:
        dict: The air quality of a place.
    """
    if http is None:
        import requests
        http = requests.get
    r = http(AIR_URL, params={"latitude": lat, "longitude": lon, "timezone": tz, "forecast_days": 2,
                              "current": "pm2_5,pm10,us_aqi,nitrogen_dioxide,ozone",
                              "hourly": "pm2_5,us_aqi"}, timeout=10)
    r.raise_for_status()
    return r.json()


def describe_air(data: dict, place: str, now: datetime, in_india: bool = True) -> tuple[str, dict]:
    """Say how the air is and whom it bothers.

    Args:
        data (dict): Input data.
        place (str): The name of the place.
        now (datetime): Current time (injectable for tests).
        in_india (bool): Whether to use the Indian scale for air quality. Defaults to ``True``.

    Returns:
        tuple[str, dict]: The text.
    """
    cur = data.get("current") or {}
    pm25, pm10, us = cur.get("pm2_5"), cur.get("pm10"), cur.get("us_aqi")
    if pm25 is None and us is None:
        return f"I couldn't get air quality for {place}.", {}
    band = india_band(pm25, pm10)
    usb = us_band(us)
    parts = [f"Air in {place} right now:"]
    if in_india and band:
        parts.append(f"{band} on India's scale (PM2.5 {pm25:.0f}, PM10 {pm10:.0f} µg/m³; from the last hour, so "
                     "an indication rather than the official 24-hour AQI)")
    else:
        parts.append(f"PM2.5 {pm25:.0f} µg/m³" + (f", PM10 {pm10:.0f}" if pm10 is not None else ""))
    if us is not None:
        parts.append(f"US AQI {us:.0f} ({usb})")
    text = parts[0] + " " + "; ".join(parts[1:]) + "."
    advice = _CPCB_ADVICE.get(band) if band else None
    if advice:
        text += f" That's {advice}."
    # when it's best today: the cleanest hour still ahead in the next 18 hours
    hourly = data.get("hourly") or {}
    times, vals = hourly.get("time") or [], hourly.get("pm2_5") or []
    upcoming = []
    for t, v in zip(times, vals):
        try:
            when = datetime.fromisoformat(t)
        except ValueError:
            continue
        naive_now = now.replace(tzinfo=None)
        if v is not None and naive_now <= when <= naive_now + timedelta(hours=18):
            upcoming.append((v, when))
    if upcoming and pm25 is not None:
        best = min(upcoming)
        worst = max(upcoming, key=lambda x: (x[0], -x[1].timestamp()))     # when it first gets that bad
        if best[0] < pm25 * 0.8:
            text += f" Cleanest in the next 18 hours: around {_h(best[1])} (PM2.5 about {best[0]:.0f})."
        if worst[0] > pm25 * 1.3:
            text += f" It gets worse around {_h(worst[1])} (PM2.5 about {worst[0]:.0f})."
    return text, {"pm2_5": pm25, "pm10": pm10, "us_aqi": us, "india_band": band, "us_band": usb}


def fetch_sun(lat: float, lon: float, tz: str, http: Callable = None) -> dict:
    """Fetch sunrise, sunset and UV of a place.

    Args:
        lat (float): Latitude in degrees.
        lon (float): Longitude in degrees.
        tz (str): Time zone to use.
        http (Callable): Fetches an address; for tests. Optional.

    Returns:
        dict: A dictionary with the details.
    """
    if http is None:
        import requests
        http = requests.get
    r = http(FORECAST_URL, params={"latitude": lat, "longitude": lon, "timezone": tz, "forecast_days": 2,
                                   "daily": "sunrise,sunset,daylight_duration,uv_index_max"}, timeout=10)
    r.raise_for_status()
    return r.json()


def _uv_word(uv: float) -> str:
    """Say what a UV index means for you.

    Args:
        uv (float): The UV index.

    Returns:
        str: The finished text.
    """
    if uv < 3:
        return "low"
    if uv < 6:
        return "moderate: sunscreen if you're out long"
    if uv < 8:
        return "high: sunscreen and shade around midday"
    if uv < 11:
        return "very high: avoid midday sun"
    return "extreme: stay out of the midday sun"


def describe_sun(data: dict, place: str, now: datetime) -> tuple[str, dict]:
    """Say when the sun rises and sets, and how strong it gets.

    Args:
        data (dict): Input data.
        place (str): The name of the place.
        now (datetime): Current time (injectable for tests).

    Returns:
        tuple[str, dict]: The text.
    """
    daily = data.get("daily") or {}
    days = daily.get("time") or []
    if not days:
        return f"I couldn't get sunrise and sunset for {place}.", {}
    today = now.date().isoformat()
    i = days.index(today) if today in days else 0
    rise = datetime.fromisoformat(daily["sunrise"][i])
    set_ = datetime.fromisoformat(daily["sunset"][i])
    light = (daily.get("daylight_duration") or [None] * len(days))[i]
    uv = (daily.get("uv_index_max") or [None] * len(days))[i]
    naive = now.replace(tzinfo=None)
    out = [f"In {place} today the sun rises at {_hm(rise)} and sets at {_hm(set_)}"]
    if light:
        h, m = divmod(int(light // 60), 60)
        out[0] += f" ({h} h {m} min of daylight)"
    out[0] += "."
    if naive < rise:
        out.append(f"Sunrise is in {_mins(rise - naive)}.")
    elif naive < set_:
        out.append(f"Sunset is in {_mins(set_ - naive)}; golden hour starts around {_hm((set_ - timedelta(hours=1)))}.")
    elif i + 1 < len(days):
        nxt = datetime.fromisoformat(daily["sunrise"][i + 1])
        out.append(f"Tomorrow's sunrise is at {_hm(nxt)}.")
    if uv is not None:
        out.append(f"Peak UV {uv:.0f}, {_uv_word(uv)}.")
    return " ".join(out), {"sunrise": rise.isoformat(), "sunset": set_.isoformat(), "uv_max": uv,
                           "daylight_s": light}


def _hm(dt: datetime) -> str:
    """'6:05 AM' on every platform (Windows strftime has no dash flag).

    Args:
        dt (datetime): The time.

    Returns:
        str: The text.
    """
    return dt.strftime("%I:%M %p").lstrip("0")


def _h(dt: datetime) -> str:
    """Write a full hour.

    Args:
        dt (datetime): The time.

    Returns:
        str: A full hour.
    """
    return dt.strftime("%I %p").lstrip("0")


def _mins(td: timedelta) -> str:
    """Write a length of time as hours and minutes.

    Args:
        td (timedelta): The length of time.

    Returns:
        str: A length of time as hours and minutes.
    """
    m = int(td.total_seconds() // 60)
    h, m = divmod(m, 60)
    return (f"{h} h {m} min" if h else f"{m} min")
