# modules/hephaestus/mech/units.py

[Source](../../../../../modules/hephaestus/mech/units.py) · [Index](../../../README.md)

Shared unit and quantity parsing now lives in ``core/units.py``, because several modules use it and modules may
not import each other. This name is kept so existing imports keep working; it is the same module object.
