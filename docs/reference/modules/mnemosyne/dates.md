# modules/mnemosyne/dates.py

[Source](../../../../modules/mnemosyne/dates.py) · [Index](../../README.md)

Shared date-range parsing now lives in ``core/dates.py``, because several modules use it and modules may
not import each other. This name is kept so existing imports keep working; it is the same module object.
