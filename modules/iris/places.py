"""
Place names for photos with GPS: "photos from Goa", "pictures in Munnar last year".

Offline first: the ``reverse_geocoder`` package (bundled GeoNames data, nothing leaves the computer) if installed.
Otherwise, only when ``iris.places.online`` is turned on, OpenStreetMap's Nominatim is asked (one request a second,
results cached by ~1 km cell, so each place is asked once). Off by default: photo locations are private.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class Places:
    """Finds the name of the place where a photo was taken."""
    def __init__(self, db=None, online: bool = False, http_get: Optional[Callable] = None,
                 user_agent: str = "Hestia-Iris/1.0 (personal photo library)"):
        """Initialise the ``Places``.

        Args:
            db: Database handle. Optional.
            online (bool): Whether the internet may be asked. Defaults to ``False``.
            http_get (Optional[Callable]): Fetches an address; for tests. Optional.
            user_agent (str): How Hestia introduces herself to the service.
        """
        self.db = db
        self.online = online
        self._http = http_get
        self.ua = user_agent
        self._last = 0.0
        self._rg = None
        self._rg_checked = False
        self._mem: dict = {}

    def _offline(self):
        """The list of places on this computer, if its package is installed.

        Returns:
            The list of places on this computer, if its package is installed.
        """
        if not self._rg_checked:
            self._rg_checked = True
            try:
                import reverse_geocoder as rg  # optional
                self._rg = rg
            except ImportError:
                self._rg = None
        return self._rg

    @property
    def available(self) -> bool:
        """Whether places can be named.

        Returns:
            bool: True if places can be named, otherwise False.
        """
        return self._offline() is not None or self.online

    @staticmethod
    def _cell(lat: float, lon: float) -> tuple:
        """Round coordinates to about a kilometre, so that neighbours share a name.

        Args:
            lat (float): Latitude in degrees.
            lon (float): Longitude in degrees.

        Returns:
            tuple: The values, in a fixed order.
        """
        return (round(lat, 2), round(lon, 2))

    def name(self, lat: float, lon: float) -> Optional[str]:
        """Name the place at a position, and remember it.

        Args:
            lat (float): Latitude in degrees.
            lon (float): Longitude in degrees.

        Returns:
            Optional[str]: The place at a position.
        """
        key = self._cell(lat, lon)
        if key in self._mem:
            return self._mem[key]
        cached = self.db.get_place_cache(*key) if self.db is not None and hasattr(self.db, "get_place_cache") else None
        if cached:
            self._mem[key] = cached
            return cached
        name = None
        rg = self._offline()
        if rg is not None:
            try:
                r = rg.search([(lat, lon)], mode=1, verbose=False)[0]
                parts = [r.get("name"), r.get("admin1"), r.get("cc")]
                name = ", ".join(p for p in parts if p)
            except Exception:
                logger.info("reverse_geocoder failed", exc_info=True)
        if name is None and self.online:
            name = self._nominatim(lat, lon)
        if name:
            self._mem[key] = name
            if self.db is not None and hasattr(self.db, "set_place_cache"):
                self.db.set_place_cache(*key, name)
        return name

    def _nominatim(self, lat: float, lon: float) -> Optional[str]:
        """Ask OpenStreetMap for the name of a place.

        Args:
            lat (float): Latitude in degrees.
            lon (float): Longitude in degrees.

        Returns:
            Optional[str]: The finished text. None if ``Exception`` is caught.
        """
        http = self._http
        if http is None:
            import requests
            http = requests.get
        wait = 1.05 - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        try:
            r = http("https://nominatim.openstreetmap.org/reverse", params={"lat": lat, "lon": lon, "format": "jsonv2",
                                                                         "zoom": 12, "accept-language": "en"},
                     headers={"User-Agent": self.ua}, timeout=10)
            a = r.json().get("address", {})
        except Exception:
            logger.info("Nominatim lookup failed", exc_info=True)
            return None
        town = a.get("city") or a.get("town") or a.get("village") or a.get("suburb") or a.get("county")
        parts = [town, a.get("state"), (a.get("country_code") or "").upper()]
        out = ", ".join(p for p in parts if p)
        return out or None
