"""LLM-output fuzzer for every module's intents (run by tests/test_llm_output_fuzz.py, or directly).

Each engine gets a fake model that answers every prompt with JSON holding exactly the keys the prompt asks for,
all as plain strings ("str"), as "about 3 days" ("num"), or as null ("null"). Any exception raised by handle(),
or logged with a traceback, is reported. Real HTTP is blocked, exactly as in conftest.py.
"""
import sys, json, re, logging, inspect, tempfile, traceback, importlib, os, shutil
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, 'tests'))
sys.modules['tests'] = type(sys)('tests'); sys.modules['tests'].__path__ = [os.path.join(_ROOT, 'tests')]   # garmin-fit-sdk brings a folder of that name
os.environ.setdefault("HESTIA_TEST", "1")
# Engines open their databases at paths relative to the working folder (data/mnemosyne/mnemosyne.db, ...). Run in a
# throwaway folder so fuzzing never writes into your real data/, with copies of the read-only config files only
# (never laptop_config.yaml or credentials).
_WORK = tempfile.mkdtemp(prefix="hestia_fuzz_")
os.makedirs(os.path.join(_WORK, "config"))
for _f in os.listdir(os.path.join(_ROOT, "config")):
    if _f.endswith((".txt", ".yaml", ".yml")) and _f not in ("laptop_config.yaml",) and "credential" not in _f:
        shutil.copy2(os.path.join(_ROOT, "config", _f), os.path.join(_WORK, "config", _f))
os.chdir(_WORK)
# Mnemosyne finds its database through a config singleton rooted at the project folder; point it here too.
try:
    from modules.mnemosyne import config as _mcfg
    _mcfg._config = _mcfg.MnemosyneConfig(db_path=os.path.join(_WORK, "data", "mnemosyne", "mnemosyne.db"),
                                          chroma_dir=os.path.join(_WORK, "data", "mnemosyne", "chroma_db"))
except Exception as _e:
    print("could not isolate mnemosyne:", _e)
# Artemis (habits) and Dionysus keep their files at fixed paths under the project's data/ folder.
try:
    from pathlib import Path as _P
    import modules.artemis.tracker as _art
    _art._PROJECT_ROOT = _P(_WORK)
    _art._DEFAULT_PATH = _P(_WORK) / "data" / "artemis_state.json"
    _d = _art.ArtemisTracker.__init__.__defaults__          # the default path is bound when the class is defined
    _art.ArtemisTracker.__init__.__defaults__ = (_art._DEFAULT_PATH,) + tuple(_d[1:])
    import modules.dionysus.engine as _dio
    _dio._DB_PATH = os.path.join(_WORK, "data", "dionysus", "dionysus.db")
except Exception as _e:
    print("could not isolate artemis/dionysus:", _e)
from unittest.mock import MagicMock

try:  # no real internet, as in conftest.py's _no_real_http
    import requests
    import requests.sessions

    def _blocked(self, method, url, *a, **k):
        """Blocked.

        Args:
            method: The method.
            url: URL to fetch or open.
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.

        Raises:
            requests.exceptions.ConnectionError: When this point is reached.
        """
        raise requests.exceptions.ConnectionError(f"real network access is blocked in tests: {method} {url}")
    requests.sessions.Session.request = _blocked
except ImportError:
    pass
# ddgs (web search) has its own HTTP stack: block it at its client so no search engine is ever contacted, and
# websocket-client for the browser link. This harness runs in a subprocess, outside tests/conftest.py.
try:
    from ddgs import http_client as _ddgs_http

    def _no_search(self, *a, **k):
        """No search.

        Args:
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.

        Raises:
            ConnectionError: When this point is reached.
        """
        raise ConnectionError("real web search is blocked in tests")
    _ddgs_http.HttpClient.request = _no_search
except ImportError:
    pass
try:
    import websocket as _ws

    def _no_ws(url, *a, **k):
        """No ws.

        Args:
            url: URL to fetch or open.
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.

        Raises:
            ConnectionError: When this point is reached.
        """
        raise ConnectionError(f"real network access is blocked in tests: {url}")
    _ws.create_connection = _no_ws
except ImportError:
    pass
logging.disable(logging.NOTSET)

class Capture(logging.Handler):
    """Capture."""
    def __init__(self): 
        """Initialise the instance."""
        super().__init__(logging.ERROR); self.recs=[]
    def emit(self, r):
        """Emit the ``Capture``.

        Args:
            r: The r.
        """
        if r.exc_info: self.recs.append(r)
cap=Capture(); logging.getLogger().addHandler(cap); logging.getLogger().setLevel(logging.ERROR)

class LLM:
    """Answers any prompt with JSON whose keys are the ones the prompt asks for, all as plain strings."""
    def __init__(self, mode): 
        """Initialise the instance.

        Args:
            mode: Mode to run in.
        """
        self.mode=mode
    def _answer(self, prompt):
        """Answer the ``LLM``.

        Args:
            prompt: Prompt sent to the language model.

        Returns:
            The result of answer.
        """
        keys=list(dict.fromkeys(re.findall(r'"([a-z_][a-z0-9_]{1,40})"\s*:', str(prompt))))
        if not keys: return json.dumps({"response": "fine"})
        if self.mode=="str": return json.dumps({k: "first item\nsecond item" for k in keys})
        if self.mode=="num": return json.dumps({k: "about 3 days" for k in keys})
        return json.dumps({k: None for k in keys})
    def generate(self, prompt=None, *a, **k): 
        """Generate the ``LLM``.

        Args:
            prompt: Prompt sent to the language model. Optional.
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.

        Returns:
            The generated result.
        """
        return self._answer(prompt if prompt is not None else (a[0] if a else k))
    def chat(self, messages=None, *a, **k): 
        """Return the chat.

        Args:
            messages: The messages. Optional.
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.

        Returns:
            The chat.
        """
        return self._answer(messages)
    def generate_json(self, prompt=None, *a, **k):
        """Generate json.

        Args:
            prompt: Prompt sent to the language model. Optional.
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.

        Returns:
            The generated json.
        """
        try: return json.loads(self._answer(prompt))
        except Exception: return {}
    def __call__(self, prompt=None, *a, **k): 
        """Call the object.

        Args:
            prompt: Prompt sent to the language model. Optional.
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.

        Returns:
            The result.
        """
        return self._answer(prompt)
    def __getattr__(self, n):
        """Look up an attribute that was not found normally.

        Args:
            n: How many items to return.

        Returns:
            The result.
        """
        return lambda *a, **k: self._answer(a or k)

ENGINES = {
 "metis": ("modules.metis.engine", "MetisEngine"), "orpheus": ("modules.orpheus.engine", "OrpheusEngine"),
 "dionysus": ("modules.dionysus.engine", "DionysusEngine"), "apollo": ("modules.apollo.engine", "ApolloEngine"),
 "hephaestus": ("modules.hephaestus.engine", "HephaestusEngine"), "hermes": ("modules.hermes.engine", "HermesEngine"),
 "artemis": ("modules.artemis.engine", "ArtemisEngine"), "ares": ("modules.ares.engine", "AresEngine"),
 "mnemosyne": ("modules.mnemosyne.engine", "MnemosyneEngine"),
}
SKIP_WORDS = ("send", "delete", "remove", "forget", "book", "submit", "post", "clear", "fill", "click", "apply")
results = {}
for mod, (path, cls_name) in ENGINES.items():
    try:
        cls = getattr(importlib.import_module(path), cls_name)
    except Exception as e:
        print(mod, "import failed:", e); continue
    for mode in ("str", "num", "null"):
        tmp = tempfile.mkdtemp()
        kwargs = {}
        sig = inspect.signature(cls.__init__)
        for name, prm in sig.parameters.items():
            if name == "self": continue
            if name in ("llm", "llm_client", "_llm", "hestia_llm"): kwargs[name] = LLM(mode)
            elif "db_path" in name or name.endswith("_path") or name in ("path",):
                from pathlib import Path
                kwargs[name] = Path(tmp) / f"{name}.db"
            elif name.endswith("_dir") or name == "data_dir":
                from pathlib import Path
                kwargs[name] = Path(tmp)
            elif name in ("memory", "mnemosyne"):
                from test_ares import FakeMemory
                class Mem(FakeMemory):
                    """Mem."""
                    def get_preference(self, *a, **k): 
                        """Return the preference.

                        Args:
                            *a: Extra positional arguments, passed through.
                            **k: Extra keyword arguments, passed through.
                        """
                        return None
                    def __getattr__(self, n): 
                        """Look up an attribute that was not found normally.

                        Args:
                            n: How many items to return.

                        Returns:
                            The result.
                        """
                        return lambda *a, **k: None
                kwargs[name] = Mem()
        try:
            eng = cls(**kwargs)
        except Exception as e:
            print(mod, "construct failed:", type(e).__name__, e); break
        for attr in ("_llm_instance", "_llm", "llm"):
            if hasattr(eng, attr):
                try: setattr(eng, attr, LLM(mode))
                except Exception: pass
        intents = sorted(getattr(eng, "_INTENTS", ()) or ())
        for intent in intents:
            if any(w in intent for w in SKIP_WORDS): continue
            ents = {"topic": "productivity", "text": "This is a short paragraph of my writing about learning to code.",
                    "name": "reading", "title": "My essay", "query": "learning", "content": "A short draft text.",
                    "genre": "comedy", "mood": "happy", "goal": "run 5k", "options": "A, B"}
            cap.recs.clear()
            try:
                r = eng.handle(intent, dict(ents), {"raw_query": f"{intent.replace('_', ' ')} productivity"})
                err = None
            except Exception as e:
                err = f"RAISED {type(e).__name__}: {e}"
                tb = traceback.extract_tb(e.__traceback__)[-1]
                err += f" @ {os.path.relpath(tb.filename)}:{tb.lineno}"
            if err is None and cap.recs:
                rec = cap.recs[0]; et, ev, etb = rec.exc_info
                tb = traceback.extract_tb(etb)[-1]
                if not isinstance(ev, (ConnectionError, OSError, TimeoutError)) and "requests" not in str(type(ev)):
                    err = f"LOGGED {et.__name__}: {str(ev)[:80]} @ {os.path.relpath(tb.filename)}:{tb.lineno}"
            if err:
                results.setdefault((mod, intent), set()).add(f"[{mode}] {err}")
for (mod, intent), errs in sorted(results.items()):
    print(f"{mod}.{intent}:")
    for e in sorted(errs)[:3]: print("   ", e[:220])
print("total failing intents:", len(results))
