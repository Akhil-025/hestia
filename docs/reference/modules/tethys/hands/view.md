# modules/tethys/hands/view.py

[Source](../../../../../modules/tethys/hands/view.py) · [Index](../../../README.md)

What a window looks like to Hestia, and how that travels from one device to another. Standard library only: this file also runs on your
other computers.

## Item

```python
class Item
```

Something in a window: a button, a field, a text.

## View

```python
class View
```

A window as Hestia sees it.

### View.focus

```python
focus() -> Optional[Item]
```

Where typing would go.

**Returns**

- `Optional[Item]`: The item with the keyboard, if it is known.

### View.words

```python
words() -> list[str]
```

The texts that aren't controls, such as the question of a dialog.

**Returns**

- `list[str]`: The texts.

## pack

```python
pack(view: View, most: int=260) -> dict
```

A window as plain data.

**Arguments**

- `view` (`View`): The window.
- `most` (`int`): How many things at most. Defaults to ``260``.

**Returns**

- `dict`: ``title``, ``app``, ``id`` and ``items``, each a list of its values. A password field never carries a value.

## unpack

```python
unpack(d: dict) -> View
```

The window that ``pack`` made, checked, because it comes from another device.

**Arguments**

- `d` (`dict`): The data.

**Returns**

- `View`: The window.
