"""Split the evaluation set into requests the examples already hold, new ones and controls."""
from pathlib import Path
import yaml

def rows(path):
    """Read a YAML file.

    Args:
        path (str): The file.

    Returns:
        Any: What it holds.
    """
    return yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))

def key(row):
    """A request in the form used to compare it.

    Args:
        row (dict): With ``utterance``.

    Returns:
        str: It in small letters.
    """
    return row["utterance"].strip().lower()

seen = {key(r) for r in rows("config/nlu_examples.yaml")["examples"]}
evaluation = rows("tests/golden/eval_set.yaml")
def bucket(row):
    """Which part of the evaluation a row belongs to.

    Args:
        row (dict): The row.

    Returns:
        str: ``controls``, ``known`` or ``novel``.
    """
    if not row.get("intent"):
        return "controls"
    return "known" if key(row) in seen else "novel"

for name in ("known", "novel", "controls"):
    subset = [r for r in evaluation if bucket(r) == name]
    print(name, len(subset))
    with Path(f"eval_{name}.yaml").open("x", encoding="utf-8") as out:
        yaml.safe_dump(subset, out, allow_unicode=True, sort_keys=False)
