# core/ollama_client.py

[Source](../../../core/ollama_client.py) · [Index](../README.md)

Talk to Ollama, the program that runs language models on this computer.

## room

```python
room(model, prompt, answer=900, most=None)
```

The context size for a call: the same for every call to a model as long as it is enough.

**Arguments**

- `model` (`str`): Name of the model to use.
- `prompt` (`str`): Prompt sent to the language model.
- `answer` (`int`): Tokens to leave for the reply. Defaults to ``900``.
- `most` (`int`): The largest size the caller wants. Optional.

**Returns**

- `int`: ``num_ctx``.

## with_room

```python
with_room(model, prompt, options)
```

The call's options with the context size filled in.

**Arguments**

- `model` (`str`): Name of the model to use.
- `prompt` (`str`): Prompt sent to the language model.
- `options` (`dict`): What the caller asked for. Optional.

**Returns**

- `dict`: The options to send.

## steady

```python
steady(body)
```

A request that keeps the model in memory and gets the answer without a hidden train of thought.

Newer small models think silently first unless they are told not to, which takes many seconds. Older ones ignore the word.

**Arguments**

- `body` (`dict`): What will be sent to Ollama.

**Returns**

- `dict`: The same, completed.

## why

```python
why(exc)
```

What Ollama said about a failed call. Its reason stands in the body, not in the status line.

**Arguments**

- `exc` (`Exception`): The failure.

**Returns**

- `str`: The error, with Ollama's own words when there are any.

## generate

```python
generate(prompt, model='mistral', host='127.0.0.1', port=11434, fmt=None, timeout=60, options=None, keep_alive=None)
```

Call Ollama's /api/generate and return the response text (or "" on
failure — see the note in modules/hestia/orchestrator.py and item #4
of the review for why that's a separate, not-yet-fixed problem).

Every call is timed and logged (model, elapsed ms, prompt/response
size) regardless of success or failure. This directly answers "worth
profiling real end-to-end latency" from the original review: instead
of guessing whether NLU classification, chat, RAG synthesis, or
Pluto's multi-step ReAct loop is the actual bottleneck, that's now a
log grep away. A single "what's my portfolio look like" query will
show up as several distinct log lines (NLU classification + however
many ReAct steps Pluto's agent takes), each with its own elapsed_ms —
which is the real data needed to decide whether splitting NLU onto a
smaller/faster model (see config/laptop_config.yaml's new `nlu.model`)
is worth it, or whether the bottleneck is actually somewhere else
entirely (e.g. a single slow ReAct step, not classification).

**Arguments**

- `prompt`: Prompt sent to the language model.
- `model` (`str`): Name of the model to use. Defaults to ``'mistral'``.
- `host` (`str`): Host name or address. Defaults to ``'127.0.0.1'``.
- `port` (`int`): TCP port. Defaults to ``11434``.
- `fmt`: The form of the answer, such as ``json``. Optional.
- `timeout` (`int`): Timeout in seconds. Defaults to ``60``.
- `options`: Settings. Optional.
- `keep_alive`: Whether to keep alive. Optional.

**Returns**

- The generated result.

## generate_stream

```python
generate_stream(prompt, model='mistral', host='127.0.0.1', port=11434, timeout=60, options=None)
```

Stream tokens from Ollama's /api/generate as they're produced, instead
of blocking until the whole response is ready like generate() does.

Ollama's streaming response is one JSON object per line, each shaped
like ``{"response": "<piece of text>", "done": bool, ...}``. This
yields just the "response" text pieces, in the order they arrive,
and stops once a line reports ``done: true``.

This is what makes streaming TTS possible: the caller (see
modules/hestia/core_module.py's stream_chat()) can start speaking the
first sentence while Ollama is still generating the rest, instead of
waiting for the full reply the way every other call site (chat, NLU,
RAG synthesis, Pluto's ReAct loop) still does via generate() above —
which is exactly right for those, since they need the complete text
before they can do anything with it (parse JSON, decide a next step,
etc). Streaming is only a win for the one case where the *first*
partial output is already useful on its own: speaking a reply aloud.

Same never-raise contract as generate(): any failure (connection
refused, timeout, malformed line, a dropped connection mid-stream)
logs a warning to the same "hestia.llm_latency" logger and simply
stops yielding — callers get whatever text arrived before the
failure (possibly nothing), never an exception.

**Arguments**

- `prompt`: Prompt sent to the language model.
- `model` (`str`): Name of the model to use. Defaults to ``'mistral'``.
- `host` (`str`): Host name or address. Defaults to ``'127.0.0.1'``.
- `port` (`int`): TCP port. Defaults to ``11434``.
- `timeout` (`int`): Timeout in seconds. Defaults to ``60``.
- `options`: Settings. Optional.

**Yields**

- Each item in turn.

## silent

```python
silent(host='127.0.0.1', port=11434, remember=10.0)
```

Whether Ollama doesn't answer at all.

**Arguments**

- `host`: The computer it runs on.
- `port`: Its port.
- `remember`: How many seconds an answer stays valid.

**Returns**

- `bool`: True when nothing answers there.
