# modules/pluto/agents.py

[Source](../../../../modules/pluto/agents.py) · [Index](../../README.md)

The steps that explain a stock score: news, price figures, risk, then a summary.

The call (BUY, HOLD or SELL) comes from the score alone (``call_for_score``). The
language model only words the explanation, from the figures and headlines it is
given; it is never asked to recall news or company results.

## call_for_score

```python
call_for_score(score: float) -> str
```

The call a 0-1 score supports.

**Arguments**

- `score` (`float`): The quant score.

**Returns**

- `str`: ``BUY`` above 0.6, ``SELL`` below 0.4, else ``HOLD``.

## AgentState

```python
class AgentState(TypedDict)
```

Agent state record.

## LangGraphOrchestrator

```python
class LangGraphOrchestrator
```

Lang graph orchestrator.

### LangGraphOrchestrator.__init__

```python
__init__(llm_client: LLMClient)
```

Initializes the LangGraph workflow with an LLM client.

**Arguments**

- `llm_client` (`LLMClient`): The language model.

### LangGraphOrchestrator._build_graph

```python
_build_graph()
```

Set the order in which the analysts work.

**Returns**

- The value of ``workflow.compile()``.

### LangGraphOrchestrator.news_analyst

```python
news_analyst(state: AgentState) -> Dict[str, Any]
```

Analyze news sentiment and return only updated fields.

**Arguments**

- `state` (`AgentState`): Current state.

**Returns**

- `Dict[str, Any]`: A dictionary with ``news_analysis``.

### LangGraphOrchestrator.fundamental_analyst

```python
fundamental_analyst(state: AgentState) -> Dict[str, Any]
```

Analyze fundamentals and return only updated fields.

**Arguments**

- `state` (`AgentState`): Current state.

**Returns**

- `Dict[str, Any]`: A dictionary with ``fundamental_analysis``.

### LangGraphOrchestrator.risk_manager

```python
risk_manager(state: AgentState) -> Dict[str, Any]
```

Assess risk and return only updated fields.

**Arguments**

- `state` (`AgentState`): Current state.

**Returns**

- `Dict[str, Any]`: A dictionary with ``risk_assessment``.

### LangGraphOrchestrator.investment_committee

```python
investment_committee(state: AgentState) -> Dict[str, Any]
```

Final decision with validation and confidence scoring.

**Arguments**

- `state` (`AgentState`): Current state.

**Returns**

- `Dict[str, Any]`: A dictionary with ``final_recommendation`` and ``confidence``.

### LangGraphOrchestrator.run_analysis

```python
run_analysis(ticker: str, quant_score: float, facts: str='', headlines: str='') -> str
```

Run the full workflow and return the final recommendation string.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `quant_score` (`float`): The score from the indicators.
- `facts` (`str`): Figures worked out from the price history. Defaults to ``''``.
- `headlines` (`str`): Recent headlines, one per line. Defaults to ``''``.

**Returns**

- `str`: The text.
