# modules/pluto/advisor_agent.py

[Source](../../../../modules/pluto/advisor_agent.py) · [Index](../../README.md)

A genuinely multi-step financial-advisor agent built on langchain_core,
replacing the previously-unused `langchain` entry in requirements.txt.

Why a hand-rolled ReAct loop instead of langchain's `create_agent`:
`create_agent` (langchain >= 1.0) requires a chat model with native
tool-calling support. Hestia's default local model (Ollama "mistral",
per laptop_config.yaml) does not reliably emit the structured
tool-call format that requires — plugging it into `create_agent` would
either silently fail to call tools or raise on malformed tool-call
JSON. A classic text-based ReAct loop (Thought / Action / Action Input
/ Observation) degrades far more gracefully with a small local model:
worst case it can't parse a step and falls back to a direct answer,
rather than crashing.

This still uses real langchain primitives: `langchain_core.tools.Tool`
for the tool interface, `langchain_core.language_models.llms.LLM` as
the base class for the Ollama-backed model, and
`langchain_core.prompts.PromptTemplate` for the agent scaffold — it is
not a from-scratch reimplementation of langchain's concepts, just of
the outer control loop.

Scope: read-only / informational tools only (budget summary, spending
report, currency conversion, company lookup). `log_expense` is
deliberately NOT exposed to the agent — letting a multi-step LLM loop
autonomously decide to write financial records is a foot-gun; expense
logging stays on Hestia's normal, single-intent path.

## _PlutoOllamaLLM

```python
class _PlutoOllamaLLM(LLM)
```

Adapts Pluto's existing LLMClient (Ollama-or-Kimi, with retry) to
langchain_core's `LLM` interface, so the ReAct loop below is a real
langchain LLM call rather than a bespoke HTTP client.

### _PlutoOllamaLLM.Config

```python
class Config
```

Lets the language model wrapper hold any kind of object.

### _PlutoOllamaLLM._llm_type

```python
_llm_type() -> str
```

The name by which the wrapper is known.

**Returns**

- `str`: The name by which the wrapper is known.

### _PlutoOllamaLLM._call

```python
_call(prompt: str, stop: Optional[List[str]]=None, **kwargs: Any) -> str
```

Ask the language model, and stop where the advisor wants it.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.
- `stop` (`Optional[List[str]]`): Where the model should stop writing. Optional.
- `**kwargs` (`Any`): Extra keyword arguments, passed through.

**Returns**

- `str`: The finished text.

## FinancialAdvisorAgent

```python
class FinancialAdvisorAgent
```

Runs a bounded ReAct loop over a small toolset backed by
PersonalFinanceManager, using langchain_core primitives.

### FinancialAdvisorAgent.__init__

```python
__init__(pf_manager, llm_client: Optional[LLMClient]=None)
```

Initialise the ``FinancialAdvisorAgent``.

**Arguments**

- `pf_manager`: Keeps your expenses and investments.
- `llm_client` (`Optional[LLMClient]`): The language model. Optional.

### FinancialAdvisorAgent._build_tools

```python
_build_tools() -> List[Tool]
```

List what the advisor may look up.

**Returns**

- `List[Tool]`: What the advisor may look up.

### FinancialAdvisorAgent._safe

```python
_safe(fn) -> str
```

Run a lookup and give its text; an error becomes a sentence.

**Arguments**

- `fn`: Function to call.

**Returns**

- `str`: The text.

### FinancialAdvisorAgent._tool_convert_currency

```python
_tool_convert_currency(raw_input: str) -> str
```

Convert an amount that is written as "100 USD INR".

**Arguments**

- `raw_input` (`str`): What the language model wrote as input.

**Returns**

- `str`: The converted value.

### FinancialAdvisorAgent._tool_company_lookup

```python
_tool_company_lookup(raw_input: str) -> str
```

Look up a company.

**Arguments**

- `raw_input` (`str`): What the language model wrote as input.

**Returns**

- `str`: A company.

### FinancialAdvisorAgent._tool_by_name

```python
_tool_by_name(name: str) -> Optional[Tool]
```

Find a lookup by its name.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[Tool]`: A lookup by its name. None when there is nothing to give.

### FinancialAdvisorAgent.ask

```python
ask(question: str) -> dict
```

Answer a question about money, looking up figures where needed.

**Arguments**

- `question` (`str`): The user's question.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
