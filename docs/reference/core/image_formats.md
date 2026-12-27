# core/image_formats.py

[Source](../../../core/image_formats.py) · [Index](../README.md)

Lets Pillow open HEIC/HEIF photos (what iPhones save) when ``pillow-heif`` is
installed. Call ``enable_heic()`` before ``Image.open``; it is cheap to repeat.

## enable_heic

```python
enable_heic() -> bool
```

Register the HEIC reader with Pillow once.

**Returns**

- `bool`: Whether HEIC photos can be opened.
