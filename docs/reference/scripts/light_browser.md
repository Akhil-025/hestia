# scripts/light_browser.py

[Source](../../../scripts/light_browser.py) · [Index](../README.md)

Installs the light browser (Obscura) that Hestia reads web pages with. Without it she uses Chromium for all of them, as before.

    python scripts/light_browser.py --install    download it (about 73 MB), check it and unpack it into data/light_browser
    python scripts/light_browser.py --test       read a page with it
    python scripts/light_browser.py --remove     delete it

## unpack

```python
unpack(archive: Path, to: Path) -> list[str]
```

Take the program out of its archive, and nothing else.

**Arguments**

- `archive` (`Path`): The download.
- `to` (`Path`): The folder.

**Returns**

- `list[str]`: What was unpacked.

## install

```python
install(get: Optional[Callable[[str, Path], object]]=None) -> int
```

Download, check and unpack it.

**Arguments**

- `get` (`Optional[Callable[[str, Path], object]]`): Saves an address into a file. Optional.

**Returns**

- `int`: 0 when it worked.

## test

```python
test() -> int
```

Read a page.

**Returns**

- `int`: 0 when it worked.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

The command line.

**Arguments**

- `argv` (`Optional[list[str]]`): The arguments. Optional.

**Returns**

- `int`: 0 when it worked.
