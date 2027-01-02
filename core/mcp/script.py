"""
core/mcp/script.py

A small language, written like Python, in which an app combines several of Hestia's abilities in one go. It is read and carried out here
step by step; nothing of it is ever run as Python, so it can't reach files, the network or other programs.

What comes from a module of yours that is *sealed* stays sealed, and so does everything worked out from it. The script can add it up, sort it
and compare it, but out of the script comes only a yes or no, or how large a number is ("between 10,000 and 20,000"). Each of these answers
counts against a daily limit, because many small answers would add up to the value itself.
"""
from __future__ import annotations

import ast
import operator
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

STEPS, SIZE, CALLS = 20_000, 200_000, 20
GUIDE = '''A script looks like Python. Everything you want back goes through show().

do("request")        an ability's answer as text, worded as in hestia_find
data("request")      the same as values (a dict), when the ability has them
numbers(text)        all numbers in a text, as a list
lines(text)          its lines, as a list
show("label", value) what you get back; give each value its own place

You can use: = += if elif else for while break continue, list and dict comprehensions, + - * / // % **, and or not in, comparisons, slices,
f"..." with formats such as {x:,.2f}, and len sum min max round abs sorted reversed any all range enumerate zip int float str bool list dict set,
text methods lower upper title strip split splitlines startswith endswith replace count find join isdigit, dict methods get keys values items,
and name.append(x). There are no imports, functions, classes or files.

Values of a sealed module can be used in every calculation, but show() gives only a yes/no for them, or the range of a number. So compare inside
the script: show("over budget", sum(numbers(do("how much did I spend this month"))) > 10000)

Example, which needs one call and not four:
best = None
for bar in [0.05, 0.1, 0.2, 0.3]:
    text = do(f"rankine cycle 80 bar 500 C condenser {bar} bar")
    eff = numbers(text)[0]
    if best is None or eff > best[1]:
        best = [bar, eff]
show("best condenser pressure in bar", best[0])
show("efficiency in %", best[1])'''


class ScriptError(ValueError):
    """The script has a mistake; the text says which and where."""


@dataclass(frozen=True)
class Sealed:
    """A value that comes from modules whose content doesn't leave."""

    value: Any
    of: frozenset


def opened(v: Any) -> tuple[Any, frozenset]:
    """A value without seals, and whose seals were on it, however deep.

    Args:
        v (Any): The value.

    Returns:
        tuple[Any, frozenset]: The plain value and the modules.
    """
    if isinstance(v, Sealed):
        inner, more = opened(v.value)
        return inner, v.of | more
    if isinstance(v, (list, tuple, set)):
        parts = [opened(x) for x in v]
        return type(v)(p[0] for p in parts), frozenset().union(*(p[1] for p in parts)) if parts else frozenset()
    if isinstance(v, dict):
        keys, vals = [opened(k) for k in v], [opened(x) for x in v.values()]
        return dict(zip([k[0] for k in keys], [x[0] for x in vals])), frozenset().union(*(p[1] for p in keys + vals)) if v else frozenset()
    return v, frozenset()


def sealed(v: Any, of: frozenset) -> Any:
    """Put seals on a value.

    Args:
        v (Any): The value.
        of (frozenset): The modules; none leaves it open.

    Returns:
        Any: The value.
    """
    return Sealed(v, of) if of else v


def size(x: float) -> str:
    """How large a number is, in steps of 1, 2 and 5.

    Args:
        x (float): The number.

    Returns:
        str: Such as "between 10,000 and 20,000".
    """
    if x != x or x in (float("inf"), float("-inf")):
        return "no number"
    if x == 0:
        return "zero"
    a, low = abs(x), 1.0
    while low * 10 <= a:
        low *= 10
    while low > a:
        low /= 10
    low, high = next((low * p, low * q) for p, q in ((5, 10), (2, 5), (1, 2)) if a >= low * p)
    return f"{'minus ' if x < 0 else ''}between {low:,.6g} and {high:,.6g}"


def numbers(text: Any) -> list[float]:
    """The numbers in a text.

    Args:
        text (Any): The text, or values.

    Returns:
        list[float]: In their order.
    """
    return [float(n.replace(",", "")) for n in re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", str(text))]


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
        ast.Is: operator.is_, ast.IsNot: operator.is_not}
_FNS: dict[str, Callable] = {"len": len, "sum": sum, "min": min, "max": max, "round": round, "abs": abs, "sorted": sorted, "reversed": lambda x: list(x)[::-1], "any": any, "all": all, "enumerate": lambda x, start=0: [list(p) for p in enumerate(x, start)],
                             "zip": lambda *x: [list(p) for p in zip(*x)], "int": int, "float": float, "str": str, "bool": bool, "list": list, "dict": dict, "set": set, "numbers": numbers, "lines": lambda t: str(t).splitlines()}
_TEXT = frozenset("lower upper title strip lstrip rstrip split splitlines startswith endswith replace count find join isdigit".split())
_DICT = frozenset("get keys values items".split())


class Script:
    """One run of a script."""

    def __init__(self, do: Callable[[str, bool, bool], tuple[Any, frozenset]], charge: Callable[[frozenset], None], release: Callable[[Any, frozenset], Optional[str]]) -> None:
        """Say what the script may use.

        Args:
            do (Callable[[str, bool, bool], tuple[Any, frozenset]]): Runs an ability: the request, whether values are wanted, and whether the
                request holds or depends on something sealed -> the answer and whose seal it bears.
            charge (Callable[[frozenset], None]): Counts one answer against the limit of these modules; raises ``ScriptError`` when it is used up.
            release (Callable[[Any, frozenset], Optional[str]]): The text for a value whose modules may be read with tokens; None when they may not.
        """
        self._do, self._charge, self._release = do, charge, release
        self.out: list[str] = []
        self._vars: dict[str, Any] = {"True": True}
        self._steps = self._calls = 0
        self._hidden: list[frozenset] = []                          # the sealed conditions that the present step depends on
        self._touched: frozenset = frozenset()

    # -- help ----------------------------------------------------------------
    def _under(self) -> frozenset:
        """Whose sealed values decided that the present step is reached.

        Returns:
            frozenset: The modules.
        """
        return frozenset().union(*self._hidden) if self._hidden else frozenset()

    @contextmanager
    def _hide(self, of: frozenset) -> Iterator[None]:
        """While this is open, every step depends on a sealed value. A mistake in it gets no explanation, because its text would tell which way
        the value decided.

        Args:
            of (frozenset): Whose value; none changes nothing.

        Yields:
            None: Nothing.
        """
        if not of:
            yield
            return
        self._hidden.append(of)
        self._touched |= of
        try:
            yield
        except _Open as exc:
            exc.open = False
            raise
        finally:
            self._hidden.pop()

    def _step(self, node: ast.AST) -> None:
        """Count a step.

        Args:
            node (ast.AST): Where it is.

        Raises:
            ScriptError: When there are too many.
        """
        self._steps += 1
        if self._steps > STEPS:
            raise ScriptError(f"The script takes too many steps (line {getattr(node, 'lineno', '?')}). Use smaller lists or fewer rounds")

    @staticmethod
    def _small(v: Any) -> Any:
        """Refuse a value that would fill the memory.

        Args:
            v (Any): The value.

        Returns:
            Any: The same value.

        Raises:
            ScriptError: When it is too large.
        """
        if isinstance(v, (str, list, tuple, dict, set)) and len(v) > SIZE or isinstance(v, int) and v.bit_length() > 2000:
            raise ScriptError("A value became too large")
        return v

    def _apply(self, fn: Callable, *args: Any, **kw: Any) -> Any:
        """Calculate with open values and put the seals back.

        Args:
            fn (Callable): What to do.
            *args (Any): With what.
            **kw (Any): Named arguments.

        Returns:
            Any: The result.
        """
        plain = [opened(a) for a in args]
        named = {k: opened(v) for k, v in kw.items()}
        of = frozenset().union(*(p[1] for p in plain), *(p[1] for p in named.values()))
        self._touched |= of
        return sealed(self._small(fn(*(p[0] for p in plain), **{k: v[0] for k, v in named.items()})), of)

    def _truth(self, node: ast.AST) -> tuple[bool, frozenset]:
        """Whether a condition holds.

        Args:
            node (ast.AST): The condition.

        Returns:
            tuple[bool, frozenset]: The answer, and whose seal is on it.
        """
        v, of = opened(self._eval(node))
        self._touched |= of
        return bool(v), of

    # -- running ---------------------------------------------------------------
    def run(self, code: str) -> str:
        """Carry out a script.

        Args:
            code (str): The script.

        Returns:
            str: What it showed.

        Raises:
            ScriptError: When it has a mistake. Nothing sealed is in the message.
        """
        if len(code) > 20_000:
            raise ScriptError("The script is too long")
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            raise ScriptError(f"Line {getattr(exc, 'lineno', '?')}: {getattr(exc, 'msg', 'it can not be read')}") from None
        try:
            self._block(tree.body)
        except (_Break, _Continue):
            raise ScriptError("break and continue belong in a loop") from None
        except ScriptError as exc:
            if getattr(exc, "open", False) or not self._touched:
                raise
            self._charge(self._touched)                              # that it failed is an answer too, and its text may not say more
            raise ScriptError("A step with sealed values didn't work. Test the script with values of your own first") from None
        except RecursionError:
            raise ScriptError("The script is nested too deeply") from None
        except Exception as exc:
            if self._touched:
                self._charge(self._touched)
                raise ScriptError("A step with sealed values didn't work. Test the script with values of your own first") from None
            raise ScriptError(f"{type(exc).__name__}: {str(exc)[:200]}") from None
        return "\n".join(self.out)

    def _block(self, body: list) -> None:
        """Carry out statements.

        Args:
            body (list): The statements.
        """
        for s in body:
            self._step(s)
            self._say(s)

    def _say(self, s: ast.stmt) -> None:
        """Carry out one statement.

        Args:
            s (ast.stmt): The statement.

        Raises:
            ScriptError: For what the language doesn't have.
        """
        if isinstance(s, ast.Expr):
            c = s.value
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "append" and isinstance(c.func.value, ast.Name) and len(c.args) == 1:
                have = self._name(c.func.value)
                plain, of = (have.value, have.of) if isinstance(have, Sealed) else (have, frozenset())
                if not isinstance(plain, list):
                    raise ScriptError(f"Line {s.lineno}: append works on a list")
                self._set(c.func.value.id, sealed(self._small([*plain, self._eval(c.args[0])]), of))
            else:
                self._eval(c)
        elif isinstance(s, ast.Assign) and len(s.targets) == 1:
            self._assign(s.targets[0], self._eval(s.value))
        elif isinstance(s, ast.AugAssign) and type(s.op) in _BIN:
            self._assign(s.target, self._binary(s.op, self._eval(s.target), self._eval(s.value)))
        elif isinstance(s, ast.If):
            ok, of = self._truth(s.test)
            self._decided(of, [*s.body, *s.orelse], s.body if ok else s.orelse)
        elif isinstance(s, ast.For) and not s.orelse:
            self._for(s)
        elif isinstance(s, ast.While) and not s.orelse:
            self._while(s)
        elif isinstance(s, ast.Break):
            raise _Break
        elif isinstance(s, ast.Continue):
            raise _Continue
        elif not isinstance(s, ast.Pass):
            raise ScriptError(f"Line {s.lineno}: {type(s).__name__} isn't part of this language. Read hestia://script")

    def _decided(self, of: frozenset, every: list, chosen: list) -> None:
        """Carry out statements that were reached because of a sealed value: whatever they could have changed is sealed afterwards.

        Args:
            of (frozenset): Whose value decided; none makes this an ordinary block.
            every (list): All statements that could have been chosen.
            chosen (list): Those that were.
        """
        if not of:
            self._block(chosen)
            return
        self._guard(of, every)
        with self._hide(of):
            self._block(chosen)
        self._seal_all(every, of)

    def _guard(self, of: frozenset, every: list) -> None:
        """Look at statements that depend on a sealed value before any of them runs.

        Args:
            of (frozenset): Whose value.
            every (list): The statements.

        Raises:
            ScriptError: When one would give the value away.
        """
        nodes = [n for s in every for n in ast.walk(s)]
        if any(isinstance(n, (ast.Break, ast.Continue)) for n in nodes):
            raise _Open(f"Line {every[0].lineno}: break and continue can't depend on a sealed value")
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "show" for n in nodes):
            self._charge(of)                                          # whether something is shown is itself an answer

    def _seal_all(self, every: list, of: frozenset) -> None:
        """Seal every variable that statements could have changed.

        Args:
            every (list): The statements.
            of (frozenset): Whose seal.
        """
        for s in every:
            for n in ast.walk(s):
                names = [n.id] if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) else []
                if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) or isinstance(n, ast.Attribute) and n.attr == "append" and isinstance(n.value, ast.Name):
                    names = [n.value.id]
                for name in names:
                    plain, more = opened(self._vars.get(name))
                    self._vars[name] = sealed(plain, of | more)

    def _for(self, s: ast.For) -> None:
        """Carry out a loop over a list.

        Args:
            s (ast.For): The loop.
        """
        over = self._eval(s.iter)
        whole, of = (opened(over) if isinstance(over, Sealed) else (over, frozenset()))
        if not isinstance(whole, (list, tuple, set, dict, str, range)):
            raise ScriptError(f"Line {s.lineno}: a loop needs a list")
        self._touched |= of
        if of:
            self._guard(of, s.body)
        with self._hide(of):
            for x in list(whole):
                self._step(s)
                if of and any(isinstance(n, ast.Name) and n.id == "show" for b in s.body for n in ast.walk(b)):
                    self._charge(of)
                self._assign(s.target, sealed(x, of))
                try:
                    self._block(s.body)
                except _Continue:
                    continue
                except _Break:
                    break
        if of:
            self._seal_all([s], of)

    def _while(self, s: ast.While) -> None:
        """Carry out a loop with a condition. The condition must be open, because the number of rounds would show in the time it takes.

        Args:
            s (ast.While): The loop.

        Raises:
            ScriptError: When the condition is sealed.
        """
        while True:
            self._step(s)
            ok, of = self._truth(s.test)
            if of:
                raise _Open(f"Line {s.lineno}: a while loop can't depend on a sealed value. Use for")
            if not ok:
                return
            try:
                self._block(s.body)
            except _Continue:
                continue
            except _Break:
                return

    def _set(self, name: str, v: Any) -> None:
        """Keep a variable.

        Args:
            name (str): Its name.
            v (Any): Its value.

        Raises:
            ScriptError: When the name is taken by the language.
        """
        if name in _FNS or name in ("do", "data", "show"):
            raise _Open(f"{name} belongs to the language. Choose another name")
        of = self._under()
        self._vars[name] = sealed(v, of) if of else v

    def _assign(self, target: ast.expr, v: Any) -> None:
        """Keep a value under a name, in a list or a dict, or spread over several names.

        Args:
            target (ast.expr): Where to.
            v (Any): The value.

        Raises:
            ScriptError: When it can't be put there.
        """
        if isinstance(target, ast.Name):
            self._set(target.id, v)
        elif isinstance(target, (ast.Tuple, ast.List)):
            whole, of = (v.value, v.of) if isinstance(v, Sealed) else (v, frozenset())
            parts = list(whole)
            if len(parts) != len(target.elts):
                raise ScriptError(f"Line {target.lineno}: {len(target.elts)} names for {'another number of' if of else len(parts)} values")
            for t, x in zip(target.elts, parts):
                self._assign(t, sealed(x, of))
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            have = self._name(target.value)
            whole, of = (have.value, have.of) if isinstance(have, Sealed) else (have, frozenset())
            key, kof = opened(self._eval(target.slice))
            if not isinstance(whole, (list, dict)):
                raise ScriptError(f"Line {target.lineno}: only lists and dicts can be changed")
            new = type(whole)(whole)                                  # a copy, so that no second name sees the change
            new[key] = v
            self._set(target.value.id, sealed(self._small(new), of | kof))
        else:
            raise ScriptError(f"Line {target.lineno}: I can't put a value there")

    def _name(self, n: ast.Name) -> Any:
        """The value of a variable.

        Args:
            n (ast.Name): The name.

        Returns:
            Any: Its value.

        Raises:
            ScriptError: When it doesn't exist.
        """
        if n.id not in self._vars:
            raise _Open(f"Line {n.lineno}: there is no {n.id}")
        return self._vars[n.id]

    def _binary(self, op: ast.operator, a: Any, b: Any) -> Any:
        """Calculate with two values.

        Args:
            op (ast.operator): What to do.
            a (Any): The first.
            b (Any): The second.

        Returns:
            Any: The result.
        """
        def go(x: Any, y: Any) -> Any:
            """Calculate, unless the result would be huge.

            Args:
                x (Any): The first.
                y (Any): The second.

            Returns:
                Any: The result.
            """
            if isinstance(op, ast.Pow) and (abs(y) > 200 or isinstance(x, int) and isinstance(y, int) and x.bit_length() * abs(y) > 2000):
                raise ScriptError("That power is too large")
            if isinstance(op, ast.Mult) and any(isinstance(p, (str, list, tuple)) and isinstance(q, int) and len(p) * max(0, q) > SIZE for p, q in ((x, y), (y, x))):
                raise ScriptError("A value became too large")
            if isinstance(op, ast.Mod) and isinstance(x, str):
                raise ScriptError("Use f\"...\" to put values into a text")
            return _BIN[type(op)](x, y)
        return self._apply(go, a, b)

    def _eval(self, n: ast.AST) -> Any:
        """Work out an expression.

        Args:
            n (ast.AST): The expression.

        Returns:
            Any: Its value.

        Raises:
            ScriptError: For what the language doesn't have.
        """
        self._step(n)
        if isinstance(n, ast.Constant) and isinstance(n.value, (str, int, float, bool, type(None))):
            return self._small(n.value)
        if isinstance(n, ast.Name):
            return self._name(n)
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return self._binary(n.op, self._eval(n.left), self._eval(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)):
            return self._apply({ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}[type(n.op)], self._eval(n.operand))
        if isinstance(n, ast.BoolOp):
            stop, of, v = isinstance(n.op, ast.Or), frozenset(), None
            for part in n.values:
                with self._hide(of):                                     # whether the next part is looked at depends on those before
                    v = self._eval(part)
                plain, more = opened(v)
                of |= more
                self._touched |= more
                if bool(plain) is stop:
                    break
            return sealed(opened(v)[0], of)
        if isinstance(n, ast.Compare) and all(type(o) in _CMP for o in n.ops):
            left, of, ok = self._eval(n.left), frozenset(), True
            for o, right in zip(n.ops, n.comparators):
                r = self._eval(right)
                got, more = opened(self._apply(_CMP[type(o)], left, r))
                ok, of, left = ok and bool(got), of | more, r
            return sealed(ok, of)
        if isinstance(n, ast.IfExp):
            ok, of = self._truth(n.test)
            if of:
                self._guard(of, [ast.Expr(n.body, lineno=n.lineno), ast.Expr(n.orelse, lineno=n.lineno)])
            with self._hide(of):
                v = self._eval(n.body if ok else n.orelse)
            plain, more = opened(v)
            return sealed(plain, of | more) if of else v
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and not any(isinstance(e, ast.Starred) for e in n.elts):
            vals = [self._eval(e) for e in n.elts]
            return self._apply(set, vals) if isinstance(n, ast.Set) else vals
        if isinstance(n, ast.Dict) and all(k is not None for k in n.keys):
            keys = [opened(self._eval(k)) for k in n.keys]                                            # type: ignore[arg-type]
            return sealed(dict(zip([k[0] for k in keys], [self._eval(v) for v in n.values])), frozenset().union(*(k[1] for k in keys)) if keys else frozenset())
        if isinstance(n, ast.Subscript):
            return self._at(n)
        if isinstance(n, ast.JoinedStr):
            return self._joined(n)
        if isinstance(n, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)) and len(n.generators) <= 2:
            return self._comprehension(n)
        if isinstance(n, ast.Call):
            return self._call(n)
        raise ScriptError(f"Line {getattr(n, 'lineno', '?')}: {type(n).__name__} isn't part of this language. Read hestia://script")

    def _at(self, n: ast.Subscript) -> Any:
        """One item, or a slice.

        Args:
            n (ast.Subscript): The expression.

        Returns:
            Any: The value.
        """
        have = self._eval(n.value)
        whole, of = (have.value, have.of) if isinstance(have, Sealed) else (have, frozenset())
        if isinstance(n.slice, ast.Slice):
            a, b, c = (opened(self._eval(x)) if x is not None else (None, frozenset()) for x in (n.slice.lower, n.slice.upper, n.slice.step))
            return sealed(whole[slice(a[0], b[0], c[0])], of | a[1] | b[1] | c[1])
        key, more = opened(self._eval(n.slice))
        self._touched |= of | more
        return sealed(whole[key], of | more)

    def _joined(self, n: ast.JoinedStr) -> Any:
        """A text with values in it.

        Args:
            n (ast.JoinedStr): The expression.

        Returns:
            Any: The text.

        Raises:
            ScriptError: For a format the language doesn't have.
        """
        out, of = [], frozenset()
        for p in n.values:
            if isinstance(p, ast.Constant):
                out.append(str(p.value))
                continue
            form = "".join(str(c.value) for c in p.format_spec.values if isinstance(c, ast.Constant)) if isinstance(p.format_spec, ast.JoinedStr) else ""      # type: ignore[attr-defined]
            if not re.fullmatch(r",?(?:\.\d{1,2})?[fdge%]?", form):
                raise _Open(f"Line {n.lineno}: I know formats such as ,.2f")
            v, more = opened(self._eval(p.value))                                                      # type: ignore[attr-defined]
            of |= more
            self._touched |= more
            out.append(format(v, form) if form else str(v))
        return sealed(self._small("".join(out)), of)

    def _comprehension(self, n: Any) -> Any:
        """A list, set or dict made in one expression.

        Args:
            n (Any): The expression.

        Returns:
            Any: The value; sealed as a whole when a sealed value decided what is in it.
        """
        keep, out, of = dict(self._vars), [], frozenset()

        def go(i: int) -> None:
            """Run one of its loops.

            Args:
                i (int): Which.
            """
            nonlocal of
            if i == len(n.generators):
                out.append((self._eval(n.key), self._eval(n.value)) if isinstance(n, ast.DictComp) else self._eval(n.elt))
                self._small(out)
                return
            g = n.generators[i]
            over = self._eval(g.iter)
            whole, more = opened(over) if isinstance(over, Sealed) else (over, frozenset())
            of |= more
            for x in list(whole):
                self._step(n)
                self._assign(g.target, sealed(x, more))
                good = True
                for cond in g.ifs:
                    with self._hide(of):
                        ok, why = self._truth(cond)
                    of |= why
                    good = good and ok
                if good:
                    with self._hide(of):
                        go(i + 1)
        if any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "show" for x in ast.walk(n)):
            raise _Open(f"Line {n.lineno}: show belongs in a line of its own")
        go(0)
        self._vars = keep
        if isinstance(n, ast.DictComp):
            keys = [opened(k) for k, _ in out]
            v: Any = dict(zip([k[0] for k in keys], [x for _, x in out]))
            of = of.union(*(k[1] for k in keys))
        else:
            v = self._apply(set, out) if isinstance(n, ast.SetComp) else out
        if of:
            plain, more = opened(v)
            return sealed(plain, of | more)
        return v

    def _call(self, n: ast.Call) -> Any:
        """Use one of the functions of the language.

        Args:
            n (ast.Call): The expression.

        Returns:
            Any: The result.

        Raises:
            ScriptError: When there is no such function, or it is used wrongly.
        """
        if any(isinstance(a, ast.Starred) for a in n.args) or any(k.arg is None for k in n.keywords):
            raise _Open(f"Line {n.lineno}: * isn't part of this language")
        args = [self._eval(a) for a in n.args]
        kw = {str(k.arg): self._eval(k.value) for k in n.keywords}
        if isinstance(n.func, ast.Attribute):
            return self._method(n, args, kw)
        name = n.func.id if isinstance(n.func, ast.Name) else ""
        if name == "show":
            self._show(args)
            return None
        if name in ("do", "data"):
            if len(args) != 1:
                raise _Open(f"Line {n.lineno}: {name} takes one request")
            self._calls += 1
            if self._calls > CALLS:
                raise _Open(f"At most {CALLS} requests in one script")
            text, of = opened(args[0])
            v, whose = self._do(str(text), name == "data", bool(of or self._under()))
            return sealed(v, whose | of)
        if name == "range":
            plain = [opened(a) for a in args]
            r = range(*(int(p[0]) for p in plain))
            if len(r) > STEPS:
                raise ScriptError("That range is too long")
            return sealed(list(r), frozenset().union(*(p[1] for p in plain)))
        if name not in _FNS or set(kw) - ({"reverse"} if name == "sorted" else {"start"} if name == "enumerate" else {"default"} if name in ("min", "max") else set()):
            raise _Open(f"Line {n.lineno}: there is no {name or 'such'} function here, or not with these arguments. Read hestia://script")
        return self._apply(_FNS[name], *args, **kw)

    def _method(self, n: ast.Call, args: list, kw: dict) -> Any:
        """Use a method of a text, a dict or a list.

        Args:
            n (ast.Call): The expression.
            args (list): Its arguments.
            kw (dict): Its named arguments.

        Returns:
            Any: The result.
        """
        name, have = n.func.attr, self._eval(n.func.value)                                            # type: ignore[attr-defined]

        def go(x: Any, *a: Any) -> Any:
            """Call it, when it is allowed for this kind of value.

            Args:
                x (Any): The value.
                *a (Any): The arguments.

            Returns:
                Any: The result.
            """
            if isinstance(x, str) and name in _TEXT:
                if name == "replace" and len(a) >= 2 and (x.count(a[0]) + 1) * len(a[1]) > SIZE or name == "join" and len(x) * len(a[0]) > SIZE:
                    raise ScriptError("A value became too large")
                return getattr(x, name)(*a)
            if isinstance(x, dict) and name in _DICT:
                got = getattr(x, name)(*a)
                return got if name == "get" else [list(p) if isinstance(p, tuple) else p for p in got]
            if isinstance(x, (list, tuple)) and name in ("count", "index"):
                return getattr(x, name)(*a)
            raise _Open(f"Line {n.lineno}: .{name}() isn't part of this language for that value")
        if kw:
            raise _Open(f"Line {n.lineno}: .{name}() takes no named arguments here")
        return self._apply(go, have, *args)

    def _show(self, args: list) -> None:
        """Give values back to the app.

        Args:
            args (list): Labels and values.

        Raises:
            ScriptError: When one is sealed and is neither a yes/no nor a number.
        """
        line = []
        for a in args:
            v, of = opened(a)
            if not of:
                line.append(str(v))
                continue
            if (text := self._release(v, of)) is not None:
                line.append(text)
            elif isinstance(v, bool):
                self._charge(of)
                line.append("yes" if v else "no")
            elif isinstance(v, (int, float)):
                self._charge(of)
                line.append(size(float(v)))
            else:
                raise _Open("That value is sealed. show() gives a yes/no or the size of a number for it, so compare, count or add up in the script. Put a label in its own place: show(\"label\", value)")
        self.out.append(" ".join(line))
        if sum(map(len, self.out)) > 20_000:
            raise _Open("The script shows too much. Show only what you need")


class _Break(Exception):
    """Leave a loop."""


class _Continue(Exception):
    """Go on with the next round."""


class _Open(ScriptError):
    """A mistake in the script itself. It doesn't depend on any value, so its text may always be shown."""

    open = True
