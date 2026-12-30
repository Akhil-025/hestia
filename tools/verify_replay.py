"""Check that a run of check_million.py used the original requests, by their digests."""
from pathlib import Path
import json
expected = {
    "0": "2abc4e566bada56615c7a150ccfa7d3bec584215e89118acd7178bb37616be41",
    "1": "dced6502289f1fcf4f2ba27f72c01828b8cfc5bc282835776d3782851350c2cd",
    "2": "c3070339c2eb579d2d779bc84ceb0d4fd877a1e30d1cec56ca1507fbd0140736",
    "3": "ca868afb3aeabc071f378e00f0c30ad72a750bfa0dc41682eddfdd8b7f2e4317",
    "4": "03af152baa6dd4123045dcf2a7fc8a45dfe7ed80b0fdf3bb03ee3ac69202a0be",
    "5": "3d71d1f0b53646fbe7854195adea4858544677f815a2285e3459c2902f7643d7",
    "6": "38fb3ccf3f643b08ba673655a5e4708ea22bb68f8b0faaa7b42a70a3e7ade945",
    "7": "32465f689d1008005c36f6802362097d9b3ea49bb58e3787287081d59dccbed2",
    "8": "9433b9b5b845776bc1df17431546f32b77b2ca6584c2620f0e7f1f32aa753152",
    "9": "a1b015207cffa2990f6f19be95c69ec98c85d748dbd121c0009f3c857c104106"
}
rows = [json.loads(s) for s in Path("replay.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.startswith("[")]
assert len(rows) == 10 and {r[0] for r in rows} == set(range(10))
families = "note habit expense event event_on poem brainstorm proofread question note_this".split()
for batch, counts, examples, digest, elapsed in rows:
    assert expected[str(batch)] == digest
    assert counts == {family+" ok":10000 for family in families}, (batch,examples)
    assert not examples
print("All 1,000,000 direct checks passed")
