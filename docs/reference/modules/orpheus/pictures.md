# modules/orpheus/pictures.py

[Source](../../../../modules/orpheus/pictures.py) · [Index](../../README.md)

Pictures from words. Cloudflare's free amount comes first when you have a key, then Pollinations and the AI Horde, which need none.
When the internet is away a simple landscape is painted here, in the colours of the words, so that a film is never without pictures.

## look_of

```python
look_of(words: str, default: str='cinematic') -> str
```

The look that some words ask for.

**Arguments**

- `words` (`str`): The wish.
- `default` (`str`): When none is named. Defaults to ``'cinematic'``.

**Returns**

- `str`: The look that some words ask for.

## shape_of

```python
shape_of(words: str, default: str='wide') -> str
```

Wide, tall or square.

**Arguments**

- `words` (`str`): The wish.
- `default` (`str`): When nothing is said. Defaults to ``'wide'``.

**Returns**

- `str`: The text.

## _cloudflare

```python
_cloudflare(prompt: str, size: tuple[int, int], seed: int) -> bytes
```

FLUX at Cloudflare.

**Arguments**

- `prompt` (`str`): What to show.
- `size` (`tuple[int, int]`): Unused; it paints squares, which are cut to size.
- `seed` (`int`): Another number gives another picture.

**Returns**

- `bytes`: The picture.

## _pollinations

```python
_pollinations(prompt: str, size: tuple[int, int], seed: int) -> bytes
```

The free picture of Pollinations; one in 45 seconds.

**Arguments**

- `prompt` (`str`): What to show.
- `size` (`tuple[int, int]`): Width and height wanted.
- `seed` (`int`): Another number gives another picture.

**Returns**

- `bytes`: The picture.

## _horde

```python
_horde(prompt: str, size: tuple[int, int], seed: int) -> bytes
```

A picture from the AI Horde; waits for a volunteer.

**Arguments**

- `prompt` (`str`): What to show.
- `size` (`tuple[int, int]`): Width and height wanted.
- `seed` (`int`): Another number gives another picture.

**Returns**

- `bytes`: The picture.

**Raises**

- `ValueError`: When nobody took it in time.

## paint

```python
paint(prompt: str, size: tuple[int, int], seed: int=0) -> Any
```

A simple landscape in the colours of the words, painted here.

**Arguments**

- `prompt` (`str`): The words.
- `size` (`tuple[int, int]`): Width and height.
- `seed` (`int`): Another number gives another picture. Defaults to ``0``.

**Returns**

- `Any`: A Pillow picture.

## fit

```python
fit(data: bytes, size: tuple[int, int]) -> Any
```

Cut a picture to a size.

**Arguments**

- `data` (`bytes`): The picture.
- `size` (`tuple[int, int]`): Width and height.

**Returns**

- `Any`: A Pillow picture.

**Raises**

- `ValueError`: When it isn't a picture.

## picture

```python
picture(prompt: str, out: Path, *, look: str='cinematic', shape: str='wide', seed: Optional[int]=None, paint_too: bool=True) -> str
```

Make a picture.

**Arguments**

- `prompt` (`str`): What it shows.
- `out` (`Path`): The jpg or png to write.
- `look` (`str`): Of ``LOOKS``. Defaults to ``'cinematic'``.
- `shape` (`str`): Of ``SHAPES``. Defaults to ``'wide'``.
- `seed` (`Optional[int]`): Another number gives another picture; by chance when omitted. Optional.
- `paint_too` (`bool`): Whether a painted landscape will do when no service answers. Defaults to ``True``.

**Returns**

- `str`: Who made it.

**Raises**

- `ValueError`: When nobody could, and painting won't do.
