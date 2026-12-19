"""
core/part_observation.py

The typed hand-off from Iris (what is in the photo) to Hephaestus (what it can
do). Iris fills it in from its identification; Hephaestus turns it into an
engineering spec. Iris never estimates strength or cost, and Hephaestus never
looks at pixels.

Dimensions are in millimetres. ``uncertainty_mm`` is the likely error of the
measured sizes (half a pixel at the photo's scale, or None when unscaled).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class PartObservation:
    """One part seen in one photo."""

    object: str = "part"
    part_type: str = "other"
    category: str = "other"
    material: str = "unknown"
    markings: str = ""
    text: str = ""
    teeth: Optional[int] = None
    holes: int = 0
    threaded: Optional[bool] = None
    photo: str = ""
    scale_from: Optional[str] = None
    mm_per_px: Optional[float] = None
    length_mm: Optional[float] = None
    width_mm: Optional[float] = None
    diameter_mm: Optional[float] = None
    hole_mm: list = field(default_factory=list)
    circularity: Optional[float] = None
    uncertainty_mm: Optional[float] = None
    confidence: float = 0.5

    @classmethod
    def from_identification(cls, ident: dict) -> "PartObservation":
        """Build an observation from Iris's identification dict.

        Args:
            ident (dict): ``Identification.to_dict()`` output.

        Returns:
            PartObservation: The observation.
        """
        m = ident.get("measurement") or {}
        scale = m.get("mm_per_px")
        return cls(
            object=ident.get("object") or "part", part_type=ident.get("part_type") or "other",
            category=ident.get("category") or "other", material=ident.get("material") or "unknown",
            markings=ident.get("markings") or "", text=ident.get("text") or "",
            teeth=ident.get("teeth"), holes=int(ident.get("holes") or 0), threaded=ident.get("threaded"),
            photo=ident.get("path") or "", scale_from=m.get("scale_from"), mm_per_px=scale,
            length_mm=m.get("length_mm"), width_mm=m.get("width_mm"), diameter_mm=m.get("diameter_mm"),
            hole_mm=list(m.get("hole_mm") or []), circularity=m.get("circularity"),
            uncertainty_mm=round(scale / 2, 3) if scale else None,
            confidence=float(ident.get("confidence") or (0.8 if ident.get("model_used") else 0.5)),
        )

    @classmethod
    def from_dict(cls, d: dict) -> "PartObservation":
        """Rebuild an observation from :meth:`to_dict` output, ignoring unknown keys.

        Args:
            d (dict): The dict.

        Returns:
            PartObservation: The observation.
        """
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in (d or {}).items() if k in known})

    def to_dict(self) -> dict:
        """Return the observation as plain data.

        Returns:
            dict: All fields.
        """
        return asdict(self)

    def to_identification(self) -> dict:
        """Return the identification-shaped dict Hephaestus's spec builder reads.

        Returns:
            dict: Keys as in Iris's ``Identification.to_dict()``.
        """
        return {
            "object": self.object, "part_type": self.part_type, "category": self.category,
            "material": self.material, "markings": self.markings, "text": self.text, "teeth": self.teeth,
            "holes": self.holes, "threaded": self.threaded, "path": self.photo,
            "measurement": {"mm_per_px": self.mm_per_px, "scale_from": self.scale_from,
                            "length_mm": self.length_mm, "width_mm": self.width_mm,
                            "diameter_mm": self.diameter_mm, "hole_mm": list(self.hole_mm),
                            "circularity": self.circularity},
        }

    def summary(self) -> dict[str, Any]:
        """Return the few fields an event payload carries.

        Returns:
            dict[str, Any]: ``object``, ``part_type``, ``photo`` and ``confidence``.
        """
        return {"object": self.object, "part_type": self.part_type, "photo": self.photo,
                "confidence": self.confidence}
