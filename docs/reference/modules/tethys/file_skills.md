# modules/tethys/file_skills.py

[Source](../../../../modules/tethys/file_skills.py) · [Index](../../README.md)

Looks after your files and desktop: tidies a folder and can put everything back, finds copies and near-copies, remembers what you had open for a piece of work, and presses named buttons in Windows programs.

## folder

```python
folder(text: str) -> Path
```

The folder a sentence means, if it may be changed.

**Arguments**

- `text` (`str`): The sentence.

**Returns**

- `Path`: The folder a sentence means, if it may be changed.

**Raises**

- `ValueError`: When none fits, or it belongs to the system or a program.

## here

```python
here(te: Any) -> None
```

Refuse a change that was asked for from another device, unless you allowed that.

**Arguments**

- `te` (`Any`): Tethys.

**Raises**

- `ValueError`: When it isn't allowed.

## usual

```python
usual(word: str) -> Path
```

Where Windows really keeps the desktop, the documents and so on; with OneDrive that is another folder than one would think.

**Arguments**

- `word` (`str`): Such as ``desktop``.

**Returns**

- `Path`: The folder.

## make_folder

```python
make_folder(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Make a folder on the desktop or in another of your usual places.

Say, for example: "create folder called Fluids on desktop".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, the name, and ``p``, the place; the desktop when you name none.

**Returns**

- `tuple[str, dict]`: Where it is.

**Raises**

- `ValueError`: When the name can't be used.

## plan

```python
plan(top: Path, how: str='kind') -> list[tuple[Path, Path]]
```

Where each loose file of a folder would go.

**Arguments**

- `top` (`Path`): The folder. Only files directly in it move; its folders stay as they are.
- `how` (`str`): ``kind`` or ``month``. Defaults to ``'kind'``.

**Returns**

- `list[tuple[Path, Path]]`: From and to, never onto an existing file.

## organise

```python
organise(te: Any, text: str, m: dict) -> Any
```

Sort the loose files of a folder into folders by kind or month. Shows the plan first; can be undone.

Say, for example: "sort my downloads by type".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` and ``how``.

**Returns**

- `Any`: The plan with a question, or what was moved.

## organise_undo

```python
organise_undo(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Move sorted files back to where they were.

Say, for example: "put the files back".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What came back.

**Raises**

- `ValueError`: When nothing was sorted.

## walk

```python
walk(top: Path, most: int=200000) -> Iterator[Path]
```

The files below a folder, without system and program folders.

**Arguments**

- `top` (`Path`): Where to start.
- `most` (`int`): The most files. Defaults to ``200000``.

**Yields**

- `Path`: Each file.

## same_files

```python
same_files(top: Path) -> list[list[Path]]
```

Groups of files with identical content.

**Arguments**

- `top` (`Path`): The folder.

**Returns**

- `list[list[Path]]`: Groups, the largest waste first; within a group the oldest first.

## words_in

```python
words_in(p: Path, most: int=200000) -> str
```

The text of a document.

**Arguments**

- `p` (`Path`): The file.
- `most` (`int`): The most characters. Defaults to ``200000``.

**Returns**

- `str`: Its text, or nothing when it can't be read.

## sketch

```python
sketch(text: str, n: int=64) -> tuple[int, ...]
```

A short fingerprint that is alike for alike texts (MinHash over runs of five words).

**Arguments**

- `text` (`str`): The text.
- `n` (`int`): Its length. Defaults to ``64``.

**Returns**

- `tuple[int, ...]`: The fingerprint; empty for a very short text.

## copies

```python
copies(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Files with the same content, or documents that are nearly the same.

Say, for example: "find duplicate files in my downloads".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``near`` and ``f``.

**Returns**

- `tuple[str, dict]`: The groups. Nothing is deleted.

**Raises**

- `ValueError`: Without a folder.

## copies_aside

```python
copies_aside(te: Any, text: str, m: dict) -> Any
```

Move all but the oldest of identical files into one folder, after a yes.

Say, for example: "move the extra copies in my downloads aside".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``f``.

**Returns**

- `Any`: A question, or what was moved.

## open_programs

```python
open_programs() -> list[dict]
```

Programs with a window.

**Returns**

- `list[dict]`: ``name``, ``path``, ``file`` (what it was opened with, if known) and ``title``.

**Raises**

- `ValueError`: Outside Windows.

## workspace_save

```python
workspace_save(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Remember the programs and files that are open.

Say, for example: "save this workspace as thesis".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``name``.

**Returns**

- `tuple[str, dict]`: What was kept.

## workspace_open

```python
workspace_open(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Open the programs and files of a workspace that aren't open yet.

Say, for example: "open my thesis workspace".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``name``.

**Returns**

- `tuple[str, dict]`: What was opened.

**Raises**

- `ValueError`: When there is none by that name.

## workspace_list

```python
workspace_list(te: Any, text: str, m: dict) -> tuple[str, dict]
```

The saved workspaces.

Say, for example: "list my workspaces".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Their names and size.

## window

```python
window(name: str) -> Any
```

A program's window, by its title.

**Arguments**

- `name` (`str`): Part of the title.

**Returns**

- `Any`: The window, from pywinauto.

**Raises**

- `ValueError`: When it can't be found, or it belongs to passwords or money.

## controls

```python
controls(te: Any, text: str, m: dict) -> tuple[str, dict]
```

The named buttons, menus and fields in a program's window.

Say, for example: "what buttons are in the calculator window".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``w``.

**Returns**

- `tuple[str, dict]`: Their names by kind.

## press

```python
press(te: Any, text: str, m: dict) -> Any
```

Press a named button or fill a named field in a program, after a yes.

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` (the control), ``w`` (the window) and ``t`` (text to type).

**Returns**

- `Any`: A question, or what happened.

**Raises**

- `ValueError`: When the control isn't there or there are several.
