# scripts/alexa_skill.py

[Source](../../../scripts/alexa_skill.py) · [Index](../README.md)

Write the file that describes Hestia's skill to Amazon.

    python scripts/alexa_skill.py

makes ``alexa_model.json``. In the Alexa developer console open *Interaction Model > JSON Editor*, drop the file there, save and build.
``docs/DEVICES.md``, Part 10, shows every step.

## main

```python
main(argv: Optional[Sequence[str]]=None) -> int
```

Write the model.

**Arguments**

- `argv` (`Optional[Sequence[str]]`): Command-line arguments; those of the program when left out.

**Returns**

- `int`: The exit code: 0 when all went well.
