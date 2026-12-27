# modules/iris/identify.py

[Source](../../../../modules/iris/identify.py) · [Index](../../README.md)

Iris: what is this, and how big is it?

identify(path) asks the local vision model for a structured description (what the object is, what kind of part,
material, countable features like gear teeth or holes, markings), reads any text on it (part numbers like 6204-2RS,
M8, SKF), and measures it from the photo with OpenCV: outline, bounding size, area, roundness, holes, and for a gear
the number of teeth from the ripple of its outline.

A photo has no scale of its own, so millimetres need one of:
* a size you give ("it's 40 mm across", "the long side is 120 mm"),
* something of known size beside it, which you name ("next to a credit card", "on A4 paper", "with a ₹10 coin"),
* otherwise sizes are reported in pixels and only the shape is used, and Hephaestus asks for one dimension.

Everything runs locally: the vision model through Ollama, measuring with OpenCV, reading text with Tesseract or the
vision model.

## Measurement

```python
class Measurement
```

Measurement record.

### Measurement.mm

```python
mm(px: float) -> Optional[float]
```

Convert pixels to millimetres; None without a scale.

**Arguments**

- `px` (`float`): The length in pixels.

**Returns**

- `Optional[float]`: The converted value.

### Measurement.length_mm

```python
length_mm()
```

The length in mm.

**Returns**

- The length in mm.

### Measurement.width_mm

```python
width_mm()
```

The width in mm.

**Returns**

- The width in mm.

### Measurement.diameter_mm

```python
diameter_mm()
```

The diameter in mm.

**Returns**

- The diameter in mm.

### Measurement.area_mm2

```python
area_mm2()
```

The area in mm².

**Returns**

- The area in mm².

### Measurement.to_dict

```python
to_dict() -> dict
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict`: The fields by name.

## Identification

```python
class Identification
```

Identification record.

### Identification.engineering

```python
engineering() -> bool
```

Worth handing to Hephaestus: a physical object made by someone, not a plant, pet, person, place or page.

**Returns**

- `bool`: True for yes, False for no.

### Identification.to_dict

```python
to_dict() -> dict
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict`: The fields by name.

## parse_vision

```python
parse_vision(raw: str) -> dict
```

Lenient JSON from a small vision model: code fences, trailing commas, single quotes, prose around it.

**Arguments**

- `raw` (`str`): What the language model wrote.

**Returns**

- `dict`: The parsed vision.

## _int

```python
_int(v) -> Optional[int]
```

Read a small number; None when it isn't one.

**Arguments**

- `v`: The value.

**Returns**

- `Optional[int]`: A small number.

## _norm_part

```python
_norm_part(v: str, obj: str) -> str
```

Name the kind of part in one of the known words.

**Arguments**

- `v` (`str`): The value.
- `obj` (`str`): The value to turn into something simple.

**Returns**

- `str`: The kind of part in one of the known words.

## _load_gray

```python
_load_gray(path: str, max_side: int=1600)
```

Load a photo in grey, made smaller when it is large.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `max_side` (`int`): Maximum side. Defaults to ``1600``.

**Returns**

- A photo in grey.

## _segment

```python
_segment(gray)
```

Binary mask of foreground objects: Otsu on a blurred image, foreground taken as whichever side the border
pixels are NOT, then closed so a shiny edge doesn't split the outline.

**Arguments**

- `gray`: The picture without colours.

**Returns**

- The mask: white where the object is.

## _count_teeth

```python
_count_teeth(contour) -> Optional[int]
```

Teeth = the dominant ripple frequency of the outline's radius around its centre (FFT).

**Arguments**

- `contour`: The outlines found in the picture.

**Returns**

- `Optional[int]`: The computed teeth.

## _ref_key

```python
_ref_key(text: str) -> Optional[str]
```

Find the coin, card or other thing of known size that is mentioned.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[str]`: The coin.

## _reference_scale

```python
_reference_scale(contours, main_idx: int, reference: str, areas) -> tuple[Optional[float], str, int]
```

(mm per px, label, contour index) of the named reference object, or (None, '', -1).

**Arguments**

- `contours`: The outlines found in the picture.
- `main_idx` (`int`): The number of the object to measure.
- `reference` (`str`): The thing of known size beside it.
- `areas`: The areas of the outlines, in pixels.

**Returns**

- `tuple[Optional[float], str, int]`: (mm per px, label, contour index) of the named reference
  object, or (None, '', -1).

## known_size

```python
known_size(note: str) -> Optional[tuple[str, float]]
```

('length'|'width'|'diameter'|'thickness', mm) from "it's 40 mm across", "the long side is 12 cm".

**Arguments**

- `note` (`str`): Note text.

**Returns**

- `Optional[tuple[str, float]]`: ('length'|'width'|'diameter'|'thickness', mm) from "it's 40 mm
  across", "the long side is 12 cm".

## measure

```python
measure(path: str, note: str='', reference: str='') -> Measurement
```

Outline measurements of the main object; millimetres when *note* or *reference* gives a scale.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `note` (`str`): A remark. Defaults to ``''``.
- `reference` (`str`): The thing of known size beside it. Defaults to ``''``.

**Returns**

- `Measurement`: The computed value.

## identify

```python
identify(path: str, vision: Optional[Callable[[str, str], str]]=None, note: str='', lang: str='eng') -> Identification
```

Say what an object is, and measure it when something of known size lies beside it.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `vision` (`Optional[Callable[[str, str], str]]`): Asks a model that can see. Optional.
- `note` (`str`): Note text. Defaults to ``''``.
- `lang` (`str`): Language code. Defaults to ``'eng'``.

**Returns**

- `Identification`: The ``Identification``.

## describe

```python
describe(ident: Identification) -> str
```

Say what was recognised and measured.

**Arguments**

- `ident` (`Identification`): What was recognised.

**Returns**

- `str`: The text.

## _a

```python
_a(noun: str) -> str
```

Put "a" or "an" before a noun.

**Arguments**

- `noun` (`str`): The word to put after it.

**Returns**

- `str`: The finished text.
