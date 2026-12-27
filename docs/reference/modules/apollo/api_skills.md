# modules/apollo/api_skills.py

[Source](../../../../modules/apollo/api_skills.py) · [Index](../../README.md)

Food and medicine in public databases: measured nutrients, what is behind a barcode, and what the official label of a medicine says.
Only the food or the medicine is sent, never your diary.

## food_database

```python
food_database(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Measured nutrients of a plain food per 100 g.

Say, for example: "look up paneer in the food database".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` is the food.

**Returns**

- `tuple[str, dict]`: Its nutrients.

**Raises**

- `ValueError`: When it isn't there.

## barcode

```python
barcode(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

What is behind the barcode of packaged food, checked against your allergies.

Say, for example: "what is in barcode 8901058851298".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``b`` is the barcode.

**Returns**

- `tuple[str, dict]`: The product.

**Raises**

- `ValueError`: When it isn't known.

## medicine_label

```python
medicine_label(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

What the American label of a medicine says, in its own order. No doses and no advice.

Say, for example: "what does the label of ibuprofen say".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` is the medicine.

**Returns**

- `tuple[str, dict]`: The main parts of the label.

**Raises**

- `ValueError`: When there is no label.
