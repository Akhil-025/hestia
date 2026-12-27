# scripts/check_weather.py

[Source](../../../scripts/check_weather.py) · [Index](../README.md)

scripts/check_weather.py - one-time live check of the Open-Meteo calls behind
weather-triggered suggestions.

The build sandbox could not reach Open-Meteo, so the rain assessment has only
ever run against a hand-made forecast. This makes the two real requests Hestia
makes (current weather and the hourly forecast) and tells you:

  * whether each call worked,
  * which hourly fields came back (and whether the weather-code field is named
    ``weathercode`` or ``weather_code`` - Hestia reads either),
  * the peak rain chance it would report for today and tomorrow.

``--save-fixture PATH`` writes the raw hourly forecast so it can be dropped into
the tests exactly as Open-Meteo sent it.

    python scripts/check_weather.py
    python scripts/check_weather.py --lat 19.07 --lon 72.88 --tz Asia/Kolkata --save-fixture meteo.json

Exit code 0 only if both calls worked and the forecast covered today.

## main

```python
main(argv=None) -> int
```

Check once whether the weather services still work as expected.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: What was found.
