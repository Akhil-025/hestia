"""
modules/charon/links.py

Links that open a booking site with your journey already filled in. Charon never books or pays: you do that on the
site, then tell it what you booked.
"""
from __future__ import annotations

from urllib.parse import quote, urlencode

_CABIN = {"economy": "", "premium economy": " premium economy", "business": " business class", "first": " first class"}


def options(kind: str, origin: str = "", dest: str = "", start: str = "", end: str = "", people: int = 1, cabin: str = "", india: bool = True) -> list[tuple[str, str]]:
    """Where to look for something.

    Args:
        kind (str): A kind of booking.
        origin (str): From. Defaults to ``''``.
        dest (str): To, or where to stay. Defaults to ``''``.
        start (str): First ISO day. Defaults to ``''``.
        end (str): Last ISO day. Defaults to ``''``.
        people (int): Travellers. Defaults to ``1``.
        cabin (str): Preferred cabin. Defaults to ``''``.
        india (bool): Whether to add Indian sites. Defaults to ``True``.

    Returns:
        list[tuple[str, str]]: Site name and address.
    """
    a, b, n = start[:10], end[:10], max(people, 1)
    trip = f"{origin} to {dest}".strip()
    if kind == "flight":
        words = f"flights from {origin} to {dest}" + (f" on {a}" if a else "") + (f" through {b}" if b else " one way" if a else "") + (f" for {n} adults" if n > 1 else "") + _CABIN.get(cabin.lower(), "")
        out = [("Google Flights", "https://www.google.com/travel/flights?" + urlencode({"q": words})), ("Skyscanner", "https://www.skyscanner.co.in/" if india else "https://www.skyscanner.net/")]
        return out
    if kind == "train":
        return ([("IRCTC", "https://www.irctc.co.in/nget/train-search"), ("Running status and seats (NTES)", "https://enquiry.indianrail.gov.in/mntes/")] if india else []) + [
            ("Google Maps, trains", "https://www.google.com/maps/dir/?" + urlencode({"api": 1, "origin": origin, "destination": dest, "travelmode": "transit"}))] + ([] if india else [("Rome2Rio", f"https://www.rome2rio.com/map/{quote(origin)}/{quote(dest)}")])
    if kind == "bus":
        return ([("redBus", "https://www.redbus.in/")] if india else [("FlixBus", "https://global.flixbus.com/")]) + [("Rome2Rio", f"https://www.rome2rio.com/map/{quote(origin)}/{quote(dest)}")]
    if kind == "ferry":
        return [("Direct Ferries", "https://www.directferries.com/"), ("Rome2Rio", f"https://www.rome2rio.com/map/{quote(origin)}/{quote(dest)}")]
    if kind == "cruise":
        return [("Cruise search", "https://www.google.com/search?" + urlencode({"q": f"cruise {trip if origin else dest} {a}".strip()})), ("Cordelia Cruises", "https://www.cordeliacruises.com/")][: 2 if india else 1]
    if kind in ("cab", "transfer"):
        return [("Uber", "https://m.uber.com/ul/?" + urlencode({"action": "setPickup", "pickup[formatted_address]": origin, "dropoff[formatted_address]": dest} if origin else {"action": "setPickup", "pickup": "my_location", "dropoff[formatted_address]": dest})),
                ("Google Maps", "https://www.google.com/maps/dir/?" + urlencode({"api": 1, **({"origin": origin} if origin else {}), "destination": dest}))] + ([("Ola", "https://www.olacabs.com/")] if india else [])
    if kind == "car":
        return ([("Zoomcar", "https://www.zoomcar.com/")] if india else []) + [("Rentalcars.com", "https://www.rentalcars.com/"), ("Car hire search", "https://www.google.com/search?" + urlencode({"q": f"car rental {dest} {a} to {b}".strip()}))]
    stay = {"checkin": a, "checkout": b} if a and b else {}
    if kind == "hostel":
        return [("Hostelworld", "https://www.hostelworld.com/"), ("Booking.com, hostels", "https://www.booking.com/searchresults.html?" + urlencode({"ss": f"{dest} hostel", **stay, "group_adults": n}))]
    if kind == "rental":
        return [("Airbnb", f"https://www.airbnb.co.in/s/{quote(dest)}/homes?" + urlencode({**({"checkin": a, "checkout": b} if stay else {}), "adults": n})), ("Booking.com", "https://www.booking.com/searchresults.html?" + urlencode({"ss": f"{dest} apartment", **stay, "group_adults": n}))]
    if kind == "activity":
        return [("GetYourGuide", "https://www.getyourguide.com/s/?" + urlencode({"q": dest})), ("Tripadvisor", "https://www.tripadvisor.in/Search?" + urlencode({"q": f"{dest} things to do"}))]
    q = f"{dest} resort" if kind == "resort" else dest
    return [("Booking.com", "https://www.booking.com/searchresults.html?" + urlencode({"ss": q, **stay, "group_adults": n})),
            ("Google Hotels", "https://www.google.com/travel/search?" + urlencode({"q": f"{kind if kind == 'resort' else 'hotel'}s in {dest}"}))] + ([("MakeMyTrip", "https://www.makemytrip.com/hotels/")] if india else [])


def checkin(provider: str, number: str) -> str:
    """Where to check in for a flight.

    Args:
        provider (str): The airline's name.
        number (str): The flight number.

    Returns:
        str: The airline's page when known, else a search.
    """
    code = number.split()[0].upper() if number else ""
    known = {"6E": "https://www.goindigo.in/check-in.html", "AI": "https://www.airindia.com/in/en/manage/web-checkin.html", "IX": "https://www.airindiaexpress.com/checkin-home", "SG": "https://www.spicejet.com/#checkin",
             "QP": "https://www.akasaair.com/check-in", "EK": "https://www.emirates.com/in/english/manage-booking/online-check-in/", "QR": "https://www.qatarairways.com/en/services-seatmaps/online-check-in.html"}
    return known.get(code) or "https://www.google.com/search?" + urlencode({"q": f"{provider or code} web check in"})
