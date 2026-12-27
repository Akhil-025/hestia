# modules/athena/vision.py

[Source](../../../../modules/athena/vision.py) · [Index](../../README.md)

Describe pages without text by a model that can see.

## VisionModel

```python
class VisionModel
```

Vision model.

### VisionModel.__init__

```python
__init__(model='llava')
```

Initialise the ``VisionModel``.

**Arguments**

- `model` (`str`): Name of the model to use. Defaults to ``'llava'``.

### VisionModel._encode_image

```python
_encode_image(image)
```

Turn a picture into text that can be sent.

**Arguments**

- `image`: The image to work on.

**Returns**

- The value of ``base64.b64encode(buffer.getvalue()).decode()``.

### VisionModel.describe

```python
describe(image) -> str
```

Say what is in a picture; empty when that fails.

**Arguments**

- `image`: The image to work on.

**Returns**

- `str`: The text.
