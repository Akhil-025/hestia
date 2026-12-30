# core/speaker_id.py

[Source](../../../core/speaker_id.py) · [Index](../README.md)

Speaker identification for the voice pipeline.

Purpose: let privacy-sensitive modules (Pluto, Mnemosyne, Apollo, Hermes, Iris,
Artemis) behave differently when someone other than you is talking to Hestia
in the room. It is a *convenience gate, not authentication*.

How it works
------------
* Each utterance is reduced to 256 numbers by a small neural network that ships with Hestia and runs on numpy
  (``core/voice_model.py``). Voices learned before that keep working with the older measure, the mean and standard
  deviation of MFCC features; learn them again with ``--enroll-voice`` for the better one.
* ``--enroll-voice NAME`` records a few utterances and stores their centroid
  and spread in ``data/voiceprints.json``. Only the numbers are stored, never
  audio, and ``--forget-voice NAME`` deletes them. A voiceprint is biometric
  data: the file is written owner-read-only where the OS allows and is under
  the git-ignored ``data/`` folder.
* A new utterance is accepted as that person when it is close enough to the
  centroid, judged by how much the enrolled utterances differ among themselves.

Honest limits
-------------
Measured on four voices of speech synthesisers in three levels of noise, not yet on a household: the network made no
mistake down to about 15 dB of noise and one in twenty below that; the older measure made one in ten and could not
judge most utterances in loud noise. A recording of you still passes. Because of that every
doubt resolves to the restrictive side: an utterance that is too short, too
quiet, unreadable or simply not recognised is a **guest**, and a guest gets the
``speaker_id.guest`` policy (by default only Dionysus, Metis and Orpheus; no
memory, no free chat, no "repeat that"). Recognition never *unlocks* anything
beyond what you would have by typing.

## _mel_filterbank

```python
_mel_filterbank(sr: int) -> np.ndarray
```

Build the filters that divide sound the way the ear does.

**Arguments**

- `sr` (`int`): Sample rate in Hz.

**Returns**

- `np.ndarray`: The filters that divide sound the way the ear does.

## _dct_matrix

```python
_dct_matrix() -> np.ndarray
```

Build the matrix that turns the ear's bands into a short description of a voice.

**Returns**

- `np.ndarray`: The matrix that turns the ear's bands into a short description of a voice.

## voiced_frame_count

```python
voiced_frame_count(audio: np.ndarray) -> int
```

Count the pieces of a recording in which somebody speaks.

**Arguments**

- `audio` (`np.ndarray`): Audio samples.

**Returns**

- `int`: How many pieces of a recording in which somebody speaks.

## _frames

```python
_frames(x: np.ndarray) -> np.ndarray
```

Cut a recording into short overlapping pieces.

**Arguments**

- `x` (`np.ndarray`): The sound samples.

**Returns**

- `np.ndarray`: The values, as an array.

## _voiced_mask

```python
_voiced_mask(frames: np.ndarray) -> np.ndarray
```

Mark the pieces that are clearly louder than the background.

**Arguments**

- `frames` (`np.ndarray`): The pieces of sound.

**Returns**

- `np.ndarray`: The values, as an array.

## voiceprint

```python
voiceprint(audio, sr: int=SAMPLE_RATE) -> Optional[np.ndarray]
```

Feature vector (mean and std of MFCCs 1..19 over voiced frames), or None
if there is too little speech to say anything.

**Arguments**

- `audio`: Audio samples.
- `sr` (`int`): Sample rate in Hz. Defaults to ``SAMPLE_RATE``.

**Returns**

- `Optional[np.ndarray]`: Feature vector (mean and std of MFCCs 1..19 over voiced frames), or
  None if there is too little speech to say anything.

## best_print

```python
best_print(audio, sr: int=SAMPLE_RATE) -> Optional[np.ndarray]
```

The voiceprint of the better method that works here: the network, or the older measure without its file.

**Arguments**

- `audio`: Audio samples.
- `sr` (`int`): Sample rate in Hz. Defaults to ``SAMPLE_RATE``.

**Returns**

- `Optional[np.ndarray]`: 256 or 38 numbers, or None with too little speech.

## Profile

```python
class Profile
```

Profile record.

### Profile.distance

```python
distance(vec: np.ndarray) -> float
```

How far a voice is from this profile; smaller is more alike.

**Arguments**

- `vec` (`np.ndarray`): Embedding vector.

**Returns**

- `float`: How far a voice is from this profile; smaller is more alike.

### Profile.neural

```python
neural() -> bool
```

Whether the network made it.

**Returns**

- `bool`: True for the 256 numbers of ``core/voice_model.py``.

### Profile.limit

```python
limit(margin: float, floor: float) -> float
```

How far a voice may be from this one to count as the same.

**Arguments**

- `margin` (`float`): How many times the spread, for the older measure.
- `floor` (`float`): Never less than this, for the older measure.

**Returns**

- `float`: The largest distance.

## build_profile

```python
build_profile(name: str, vectors: List[np.ndarray], role: str=OWNER) -> Profile
```

Make a voice profile from at least three recordings.

**Arguments**

- `name` (`str`): Name to use.
- `vectors` (`List[np.ndarray]`): Embedding vectors.
- `role` (`str`): What the person may do. Defaults to ``OWNER``.

**Returns**

- `Profile`: A voice profile from at least three recordings.

**Raises**

- `ValueError`: If ``len(vectors) < 3``.

## ProfileStore

```python
class ProfileStore
```

Voiceprint numbers on disk. Thread-safe; a damaged file reads as empty.

### ProfileStore.__init__

```python
__init__(path: str=DEFAULT_PATH)
```

Initialise the ``ProfileStore``.

**Arguments**

- `path` (`str`): Filesystem path to work on. Defaults to ``DEFAULT_PATH``.

### ProfileStore.load

```python
load() -> List[Profile]
```

Read the voices that Hestia knows.

**Returns**

- `List[Profile]`: What was read.

### ProfileStore.save

```python
save(profiles: Iterable[Profile]) -> None
```

Save the voices, readable only for you.

**Arguments**

- `profiles` (`Iterable[Profile]`): The voices that were learned.

### ProfileStore.add

```python
add(profile: Profile) -> None
```

Add a voice; one with the same name is replaced.

**Arguments**

- `profile` (`Profile`): The voice that was learned.

### ProfileStore.remove

```python
remove(name: str) -> bool
```

Forget a voice.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if that was done, otherwise False.

## Identity

```python
class Identity
```

Identity record.

### Identity.is_owner

```python
is_owner() -> bool
```

Whether owner.

**Returns**

- `bool`: True if owner, otherwise False.

## GuestPolicy

```python
class GuestPolicy
```

What an unrecognised speaker may ask for. Fails closed.

### GuestPolicy.from_config

```python
from_config(cfg: Optional[dict]) -> 'GuestPolicy'
```

Build an instance from config.

**Arguments**

- `cfg` (`Optional[dict]`): Configuration mapping.

**Returns**

- `'GuestPolicy'`: An instance from config.

### GuestPolicy.allows

```python
allows(intent: str, module: Optional[str]) -> bool
```

Whether a guest may ask for this.

**Arguments**

- `intent` (`str`): Intent name.
- `module` (`Optional[str]`): The module to work with.

**Returns**

- `bool`: True if a guest may ask for this, otherwise False.

## SpeakerID

```python
class SpeakerID
```

Speaker ID.

### SpeakerID.__init__

```python
__init__(store: ProfileStore, *, margin: float=2.5, min_floor: float=0.5, guest: Optional[GuestPolicy]=None, module_for_intent=None)
```

Initialise the ``SpeakerID``.

**Arguments**

- `store` (`ProfileStore`): Storage backend.
- `margin` (`float`): How far the best voice must lead the second. Defaults to ``2.5``.
- `min_floor` (`float`): Minimum floor. Defaults to ``0.5``.
- `guest` (`Optional[GuestPolicy]`): What people may do whom Hestia doesn't know. Optional.
- `module_for_intent`: Names the module of an intent. Optional.

### SpeakerID.from_config

```python
from_config(cfg: Optional[dict]) -> Optional['SpeakerID']
```

Build an instance from config.

**Arguments**

- `cfg` (`Optional[dict]`): Configuration mapping.

**Returns**

- `Optional['SpeakerID']`: An instance from config. None if ``not cfg.get('enabled',
  False)``.

### SpeakerID.enrolled

```python
enrolled() -> List[Profile]
```

The voices that are known.

**Returns**

- `List[Profile]`: The voices that are known.

### SpeakerID.identify

```python
identify(audio, sr: int=SAMPLE_RATE) -> Identity
```

Find out who speaks by comparing the voice with those that Hestia knows.

**Arguments**

- `audio`: Audio samples.
- `sr` (`int`): Sample rate in Hz. Defaults to ``SAMPLE_RATE``.

**Returns**

- `Identity`: The ``Identity``.

### SpeakerID.refusal_for

```python
refusal_for(identity: Identity, intent: str) -> Optional[str]
```

A sentence to say instead of acting, or None if this speaker may proceed.

**Arguments**

- `identity` (`Identity`): Who is speaking.
- `intent` (`str`): Intent name.

**Returns**

- `Optional[str]`: A sentence to say instead of acting, or None if this speaker may proceed.

### SpeakerID.may_repeat

```python
may_repeat(identity: Identity) -> bool
```

Whether this speaker may have the last answer repeated.

**Arguments**

- `identity` (`Identity`): Who is speaking.

**Returns**

- `bool`: True if this speaker may have the last answer repeated, otherwise False.

## _registry_module_for_intent

```python
_registry_module_for_intent(intent: str) -> Optional[str]
```

Find the module of an intent.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `Optional[str]`: The module of an intent.

## record_fixed

```python
record_fixed(seconds: float=4.0, sr: int=SAMPLE_RATE) -> np.ndarray
```

Record from the microphone for a fixed time.

**Arguments**

- `seconds` (`float`): Duration in seconds. Defaults to ``4.0``.
- `sr` (`int`): Sample rate in Hz. Defaults to ``SAMPLE_RATE``.

**Returns**

- `np.ndarray`: The values, as an array.

## enroll_interactive

```python
enroll_interactive(store: ProfileStore, name: str, role: str=OWNER, record=record_fixed, ask=input, say=print) -> Optional[Profile]
```

Record the prompts, keep the usable ones, save a profile. ``record``,
``ask`` and ``say`` are injectable so tests need no microphone.

**Arguments**

- `store` (`ProfileStore`): Storage backend.
- `name` (`str`): Name to use.
- `role` (`str`): What the person may do. Defaults to ``OWNER``.
- `record`: ``record``, ``ask`` and ``say`` are injectable so tests need no microphone. Defaults to
  ``record_fixed``.
- `ask`: ``record``, ``ask`` and ``say`` are injectable so tests need no microphone. Defaults to
  ``input``.
- `say`: ``record``, ``ask`` and ``say`` are injectable so tests need no microphone. Defaults to
  ``print``.

**Returns**

- `Optional[Profile]`: The ``Profile``. None if ``len(vectors) < 3``.
