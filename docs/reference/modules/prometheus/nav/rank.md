# modules/prometheus/nav/rank.py

[Source](../../../../../modules/prometheus/nav/rank.py) · [Index](../../../README.md)

Shared text ranking (BM25, stemming, term extraction) now lives in ``core/text_rank.py``, because several modules use it and modules may
not import each other. This name is kept so existing imports keep working; it is the same module object.
