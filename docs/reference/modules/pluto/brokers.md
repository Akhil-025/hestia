# modules/pluto/brokers.py

[Source](../../../../modules/pluto/brokers.py) · [Index](../../README.md)

Broker holdings sync.

Two sources, both read-only (Pluto never places orders):

* Zerodha Kite Connect: ``GET https://api.kite.trade/portfolio/holdings``. Needs
  ``KITE_API_KEY`` and ``KITE_ACCESS_TOKEN`` in the environment. Kite access
  tokens expire every day (the login is a browser step Pluto cannot do), so an
  expired token gets a clear message, not a retry loop. Credentials are never
  accepted through chat, so they cannot end up in logs or the conversation history.
* A holdings CSV (Groww, Zerodha Console, or any export with a symbol/name,
  quantity and average price column). Groww has no API Pluto uses.

Syncing is a preview unless ``confirm`` is set. It only ever ADDS a lot for
the shortfall when the broker shows more of a holding than Pluto tracks. When
Pluto tracks more than the broker shows, it reports that and removes
nothing, because the investments table is a log you may have entered by hand.
Holdings are matched ignoring case, spaces and a .NS/.BO suffix; new ones are
saved as SYMBOL.NS (or .BO) so live prices work.

Not tested against the live Kite endpoint here (no network access to it):
parsing and sync logic are exercised with fixtures shaped like Kite's documented
response.

## BrokerError

```python
class BrokerError(Exception)
```

A failure phrased for the user.

## BrokerHolding

```python
class BrokerHolding
```

Broker holding record.

## _num

```python
_num(value: Any) -> Optional[float]
```

Read a number; None when it isn't one.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[float]`: A number.

## parse_kite_holdings

```python
parse_kite_holdings(payload: Any) -> list[BrokerHolding]
```

Holdings from Kite's JSON. Skips rows that are unusable instead of failing the lot.

**Arguments**

- `payload` (`Any`): Request or event payload.

**Returns**

- `list[BrokerHolding]`: The parsed kite holdings.

**Raises**

- `BrokerError`: If ``not isinstance(payload, dict) or payload.get('status') not in (None...``.

## fetch_kite_holdings

```python
fetch_kite_holdings(api_key: str, access_token: str, get: Callable=requests.get) -> list[BrokerHolding]
```

Call Kite. Raises BrokerError with a user-facing message on any failure.

**Arguments**

- `api_key` (`str`): The key for the service.
- `access_token` (`str`): The token that the broker gave you.
- `get` (`Callable`): Fetches an address; for tests. Defaults to ``requests.get``.

**Returns**

- `list[BrokerHolding]`: The entries, each a ``BrokerHolding``.

**Raises**

- `BrokerError`: When the wrapped operation fails.

## _pick

```python
_pick(headers: dict, wanted: tuple) -> Optional[str]
```

Find the column with one of several names.

**Arguments**

- `headers` (`dict`): The titles of the columns.
- `wanted` (`tuple`): The names under which it may stand.

**Returns**

- `Optional[str]`: The column with one of several names. None when there is nothing to give.

## parse_holdings_csv

```python
parse_holdings_csv(path_text: str) -> list[BrokerHolding]
```

Read the holdings that a broker exported.

**Arguments**

- `path_text` (`str`): Where the file is.

**Returns**

- `list[BrokerHolding]`: The parsed holdings csv.

**Raises**

- `BrokerError`: If ``not out``.

## _match_key

```python
_match_key(name: str) -> str
```

Write a share's name so that brokers can be compared.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: A share's name so that brokers can be compared.

## BrokerSync

```python
class BrokerSync
```

Broker sync.

### BrokerSync.__init__

```python
__init__(db: Any, symbol: str='₹', env: Optional[dict]=None, kite_fn: Callable=fetch_kite_holdings)
```

Initialise the ``BrokerSync``.

**Arguments**

- `db` (`Any`): Database handle.
- `symbol` (`str`): Ticker symbol. Defaults to ``'₹'``.
- `env` (`Optional[dict]`): The environment variables; the real ones when left out.
- `kite_fn` (`Callable`): Fetches your holdings from Zerodha. Defaults to
  ``fetch_kite_holdings``.

### BrokerSync.sync

```python
sync(entities: dict) -> dict
```

Compare your records with those of your broker, and take over changes after your yes.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _reply

```python
_reply(text: str, confidence: float, data: Optional[dict]=None) -> dict
```

Build an answer.

**Arguments**

- `text` (`str`): The text to work on.
- `confidence` (`float`): How sure the answer is, from 0 to 1.
- `data` (`Optional[dict]`): Input data. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
