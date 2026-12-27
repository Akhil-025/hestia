# modules/chronos/timers.py

[Source](../../../../modules/chronos/timers.py) · [Index](../../README.md)

Timers, stopwatches and countdowns now live in ``core/timers.py``, because the kitchen (Demeter) has timers too and modules may
not import each other. This name is kept so existing imports keep working; it is the same module object.
