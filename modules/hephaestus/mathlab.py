"""
modules/hephaestus/mathlab.py

Exact and numerical mathematics on expressions you type: SymPy for calculus, equations and matrices, SciPy for integrals,
roots, differential equations and optimisation, Pint for units and CoolProp for the properties of fluids.

SymPy's own reader runs Python code, so nothing you type reaches it unchecked: ``read`` accepts numbers, operators, known
functions and short names only.
"""
from __future__ import annotations

import ast
import operator
import math
import re
from typing import Any, Callable

import numpy as np

FUNCTIONS = {"sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "log", "ln", "sqrt", "abs", "erf", "gamma", "sec", "csc", "cot", "sign", "floor", "ceiling", "atan2", "Max", "Min", "Heaviside", "DiracDelta"}
CONSTANTS = {"pi", "e", "E", "I", "oo", "inf", "infinity"}


def tidy(text: str) -> str:
    """Write an expression the way Python does.

    Args:
        text (str): As typed: ``2x^2 + 3x``.

    Returns:
        str: ``2*x**2 + 3*x``.
    """
    t = text.strip().rstrip(".?!").replace("−", "-").replace("·", "*").replace("×", "*").replace("÷", "/").replace("π", "pi").replace("√", "sqrt").replace("²", "^2").replace("³", "^3").replace("^", "**")
    t = re.sub(r"\bln\b", "log", t)
    t = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?=[A-Za-z(])(?![eE][+-]?\d)", r"\1*", t)          # 2x, 3sin(x), 2(x+1)
    t = re.sub(r"\)\s*(?=[A-Za-z(\d])", ")*", t)
    return re.sub(r"\b([a-zA-Z])\s+(?=[a-zA-Z(])", r"\1*", t) if not re.search(r"\b(?:and|or|not|if|else|for|in|is)\b", t) else t


def check(text: str, functions: frozenset = frozenset()) -> ast.AST:
    """Make sure that an expression is only mathematics.

    Args:
        text (str): Python notation.
        functions (frozenset): Unknown functions that may occur, such as ``y`` in a differential equation. Optional.

    Returns:
        ast.AST: The parsed expression.

    Raises:
        ValueError: When it holds anything else.
    """
    if len(text) > 600:
        raise ValueError("That expression is too long")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise ValueError(f"I can't read \"{text}\" as an expression") from None
    ok = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Mod)
    for n in ast.walk(tree):
        if not isinstance(n, ok):
            raise ValueError(f"I can't use \"{text}\": only numbers, + - * / ^ and functions such as sin and exp")
        if isinstance(n, ast.Constant) and not isinstance(n.value, (int, float)):
            raise ValueError("Only numbers are possible there")
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and abs(n.value) > 1e300:
            raise ValueError("That number is too large")
        if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in FUNCTIONS | functions or n.keywords):
            raise ValueError(f"I don't know the function {getattr(n.func, 'id', '?')}")
        if isinstance(n, ast.Name) and (n.id.startswith("_") or len(n.id) > 24):
            raise ValueError(f"I can't use the name {n.id}")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and isinstance(n.right, ast.Constant) and isinstance(n.right.value, (int, float)) and abs(n.right.value) > 400:
            raise ValueError("That power is too large")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) and isinstance(n.right, ast.BinOp) and isinstance(n.right.op, ast.Pow):
            raise ValueError("Towers of powers are too large")
        if isinstance(n, ast.BinOp):
            _number(n)
    return tree


def _number(n: ast.AST) -> Any:
    """The value of a part that holds only numbers, or None. A power with thousands of digits is refused before it is computed.

    Args:
        n (ast.AST): The node.

    Returns:
        Any: The number, or None when there is a name or a function in it.

    Raises:
        ValueError: When the number would be too large to work with.
    """
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.UnaryOp):
        v = _number(n.operand)
        return None if v is None else -v if isinstance(n.op, ast.USub) else v
    if not isinstance(n, ast.BinOp):
        return None
    a, b = _number(n.left), _number(n.right)
    if isinstance(n.op, ast.Pow) and b is not None and abs(b) > 400:       # the same limit as for a power written as one number
        raise ValueError("That power is too large")
    if a is None or b is None:
        return None
    try:
        if isinstance(n.op, ast.Pow) and abs(a) > 1 and abs(b) * math.log10(abs(a)) > 2000:
            raise ValueError("That power is too large")
        return {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
                ast.Pow: operator.pow, ast.Mod: operator.mod}[type(n.op)](a, b)
    except ZeroDivisionError:
        return None
    except OverflowError:
        raise ValueError("That number is too large") from None


def names(text: str) -> list[str]:
    """The variables of an expression.

    Args:
        text (str): Python notation.

    Returns:
        list[str]: Sorted names without functions and constants.
    """
    tree = check(text)
    used = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - used - CONSTANTS)


def read(text: str, functions: frozenset = frozenset(), variables: frozenset = frozenset()) -> Any:
    """An expression for SymPy.

    Args:
        text (str): As typed.
        functions (frozenset): Unknown functions that may occur. Optional.
        variables (frozenset): Names that are variables here even if they usually mean a constant, such as E and I. Optional.

    Returns:
        Any: The SymPy expression.
    """
    import sympy as sp
    t = tidy(text)
    tree = check(t, functions)
    known = {**{f: getattr(sp, {"ln": "log", "abs": "Abs"}.get(f, f)) for f in FUNCTIONS}, "pi": sp.pi, "e": sp.E, "E": sp.E, "I": sp.I, "oo": sp.oo, "inf": sp.oo, "infinity": sp.oo, **{f: sp.Function(f) for f in functions}}
    known = {k: v for k, v in known.items() if k not in variables}

    def go(n: ast.AST) -> Any:
        """Build one node; nothing is evaluated as code.

        Args:
            n (ast.AST): The node.

        Returns:
            Any: Its SymPy form.
        """
        if isinstance(n, ast.Expression):
            return go(n.body)
        if isinstance(n, ast.Constant):
            return sp.Integer(n.value) if isinstance(n.value, int) else sp.nsimplify(str(n.value), rational=True)
        if isinstance(n, ast.Name):
            return known.get(n.id, sp.Symbol(n.id))
        if isinstance(n, ast.UnaryOp):
            return -go(n.operand) if isinstance(n.op, ast.USub) else go(n.operand)
        if isinstance(n, ast.Call):
            return known[n.func.id](*map(go, n.args))                                        # type: ignore[attr-defined]
        a, b = go(n.left), go(n.right)                                                       # type: ignore[attr-defined]
        return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b, ast.Pow: lambda: a ** b, ast.Mod: lambda: a % b}[type(n.op)]()        # type: ignore[attr-defined]
    return go(tree)


def function(text: str, over: list[str]) -> Callable[..., Any]:
    """An expression as a fast numerical function.

    Args:
        text (str): As typed.
        over (list[str]): Its variables, in order.

    Returns:
        Callable[..., Any]: Takes numbers or arrays.

    Raises:
        ValueError: When it has other variables as well.
    """
    import sympy as sp
    ex = read(text, variables=frozenset(over))
    more = sorted(str(s) for s in ex.free_symbols if str(s) not in over)
    if more:
        raise ValueError(f"What is {', '.join(more)}? I expected only {', '.join(over)}")
    f = sp.lambdify([sp.Symbol(v) for v in over], ex, ["scipy", "numpy"])

    def run(*xs: Any) -> Any:
        """Evaluate; a constant is spread over an array.

        Args:
            *xs (Any): The values.

        Returns:
            Any: The result.
        """
        with np.errstate(all="ignore"):
            out = f(*xs)
        shape = np.broadcast(*xs).shape if xs else ()
        return np.broadcast_to(np.asarray(out, dtype=float), shape) if shape else float(np.real(out))
    return run


def show(ex: Any) -> str:
    """An exact result in plain characters, with its value.

    Args:
        ex (Any): The SymPy result.

    Returns:
        str: Such as ``sqrt(2)/2 ≈ 0.707107``.
    """
    import sympy as sp
    s = str(ex).replace("**", "^")
    if getattr(ex, "is_number", False) and not getattr(ex, "is_Integer", False) and ex not in (sp.oo, -sp.oo, sp.zoo, sp.nan):
        v = complex(ex.evalf(10))
        near = f"{v.real:.6g}" if abs(v.imag) < 1e-12 else f"{v.real:.6g}{v.imag:+.6g}i"
        return s if s == near else f"{s} ≈ {near}"
    return s


# -- units ------------------------------------------------------------------------------------------------------------
_REG: Any = None


def units() -> Any:
    """The unit registry.

    Returns:
        Any: Pint's registry.

    Raises:
        ValueError: When Pint isn't installed.
    """
    global _REG
    if _REG is None:
        try:
            import pint
        except ImportError:
            raise ValueError("Unit checks need one more package: pip install pint") from None
        _REG = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
        _REG.define("rpm = revolution / minute")
        _REG.define("LPM = liter / minute")
    return _REG


def unit(text: str) -> Any:
    """A unit in words.

    Args:
        text (str): Such as ``W/(m^2 K)`` or ``m/s²``.

    Returns:
        Any: The Pint unit.

    Raises:
        ValueError: When it isn't one.
    """
    t = text.strip().replace("²", "^2").replace("³", "^3").replace("·", "*").replace("^", "**").replace("°C", "degC").replace("°", "deg")
    t = re.sub(r"(?<=[A-Za-z\d)])\s+(?=[A-Za-z(])", "*", t)
    if not re.fullmatch(r"[\w*/().\-+ %µΩ]*", t) or len(t) > 60:
        raise ValueError(f"I don't know the unit {text}")
    known = units()                                          # says so when the package for units isn't installed
    try:
        return known.parse_units(t or "dimensionless")
    except Exception:
        raise ValueError(f"I don't know the unit {text}") from None


def dimensions(equation: str, given: dict[str, str]) -> dict:
    """Whether both sides of an equation, and every sum in it, have the same dimension.

    Args:
        equation (str): Such as ``F = m*a``.
        given (dict[str, str]): The unit of each variable.

    Returns:
        dict: ``ok``, ``left``, ``right`` and ``why``.

    Raises:
        ValueError: When a unit is missing or the equation can't be read.
    """
    sides = [tidy(s) for s in equation.split("=")]
    if len(sides) != 2:
        raise ValueError("Give an equation with one equals sign")
    u = {k: 1 * unit(v) for k, v in given.items()}

    def go(n: ast.AST) -> Any:
        """The dimension of a node.

        Args:
            n (ast.AST): The node.

        Returns:
            Any: A quantity of size one.

        Raises:
            ValueError: When it makes no sense.
        """
        one = units().Quantity(1.0)
        if isinstance(n, ast.Expression):
            return go(n.body)
        if isinstance(n, ast.Constant):
            return one
        if isinstance(n, ast.Name):
            if n.id in CONSTANTS and n.id not in u:
                return one
            if n.id not in u:
                raise ValueError(f"What is the unit of {n.id}? Say it like \"{n.id} in m\"")
            return units().Quantity(1.0, u[n.id].to_base_units().units)
        if isinstance(n, ast.UnaryOp):
            return go(n.operand)
        if isinstance(n, ast.Call):
            a = [go(x) for x in n.args]
            f = n.func.id                                                                    # type: ignore[attr-defined]
            if f == "sqrt":
                return units().Quantity(1.0, (a[0] ** 0.5).units)
            if f in ("abs", "Max", "Min"):
                return a[0]
            if any(not x.dimensionless for x in a):
                raise ArithmeticError(f"{f}(...) needs a pure number, but {ast.unparse(n.args[0])} has the dimension {_dim(a[0])}")
            return one
        a = go(n.left)                                                                       # type: ignore[attr-defined]
        op = type(n.op)                                                                      # type: ignore[attr-defined]
        if op is ast.Pow:
            try:
                p = float(eval(compile(ast.Expression(n.right), "", "eval"), {"__builtins__": {}}))        # type: ignore[attr-defined]  # numbers only: names fail
            except Exception:
                if a.dimensionless and go(n.right).dimensionless:                            # type: ignore[attr-defined]
                    return one
                raise ArithmeticError(f"the power in {ast.unparse(n)} must be a number") from None
            return units().Quantity(1.0, (a ** p).units)
        b = go(n.right)                                                                      # type: ignore[attr-defined]
        if op in (ast.Add, ast.Sub):
            if a.dimensionality != b.dimensionality:
                raise ArithmeticError(f"{ast.unparse(n.left)} has the dimension {_dim(a)}, but {ast.unparse(n.right)} has {_dim(b)}, so they can't be added")       # type: ignore[attr-defined]
            return a
        return units().Quantity(1.0, (a * b if op is ast.Mult else a / b).units)
    try:
        left, right = (go(check(s)) for s in sides)
    except ArithmeticError as exc:
        return {"ok": False, "left": "", "right": "", "why": str(exc)}
    same = left.dimensionality == right.dimensionality
    return {"ok": same, "left": _dim(left), "right": _dim(right), "why": "" if same else f"the left side has the dimension {_dim(left)}, the right side {_dim(right)}"}


def _dim(q: Any) -> str:
    """A dimension in base units.

    Args:
        q (Any): The quantity.

    Returns:
        str: Such as ``kg·m/s²``.
    """
    return f"{q.to_base_units().units:~P}" or "1 (a pure number)"


# -- fluids -------------------------------------------------------------------------------------------------------------
FLUIDS = {"water": "Water", "steam": "Water", "air": "Air", "nitrogen": "Nitrogen", "oxygen": "Oxygen", "hydrogen": "Hydrogen", "carbon dioxide": "CarbonDioxide", "co2": "CarbonDioxide", "ammonia": "Ammonia", "methane": "Methane", "propane": "n-Propane", "butane": "n-Butane", "helium": "Helium", "argon": "Argon",
          "r134a": "R134a", "r32": "R32", "r410a": "R410A", "r22": "R22", "r1234yf": "R1234yf", "r290": "n-Propane", "ethanol": "Ethanol", "methanol": "Methanol"}
PROPS = {"enthalpy": ("H", 1e-3, "kJ/kg"), "entropy": ("S", 1e-3, "kJ/(kg K)"), "density": ("D", 1.0, "kg/m³"), "specific volume": ("D", 1.0, "m³/kg"), "internal energy": ("U", 1e-3, "kJ/kg"), "specific heat": ("C", 1e-3, "kJ/(kg K)"), "cp": ("C", 1e-3, "kJ/(kg K)"), "cv": ("O", 1e-3, "kJ/(kg K)"),
         "viscosity": ("V", 1e6, "µPa s"), "thermal conductivity": ("L", 1.0, "W/(m K)"), "conductivity": ("L", 1.0, "W/(m K)"), "speed of sound": ("A", 1.0, "m/s"), "prandtl number": ("PRANDTL", 1.0, ""), "quality": ("Q", 1.0, ""), "saturation temperature": ("T", 1.0, "°C"), "boiling point": ("T", 1.0, "°C"), "saturation pressure": ("P", 1e-5, "bar"), "vapour pressure": ("P", 1e-5, "bar"), "vapor pressure": ("P", 1e-5, "bar"),
         "temperature": ("T", 1.0, "°C"), "pressure": ("P", 1e-5, "bar"), "latent heat": ("LH", 1e-3, "kJ/kg")}


def state(text: str) -> tuple[str, dict[str, float]]:
    """The fluid and its state from a sentence.

    Args:
        text (str): Such as "steam at 200 C and 10 bar".

    Returns:
        tuple[str, dict[str, float]]: CoolProp's name and the inputs in SI units.

    Raises:
        ValueError: Without a fluid.
    """
    low = text.lower().replace("°", "")
    fluid = next((v for k, v in sorted(FLUIDS.items(), key=lambda x: -len(x[0])) if re.search(rf"\b{re.escape(k)}\b", low)), None)
    if fluid is None:
        raise ValueError("Which fluid? I know water, steam, air, hydrogen, nitrogen, oxygen, CO2, ammonia, methane, propane, R134a, R32, R410A and more")
    out: dict[str, float] = {}
    if m := re.search(r"(-?\d+(?:\.\d+)?)\s*(?:deg(?:rees)?\s*)?(c|celsius|k|kelvin|f|fahrenheit)\b", low):
        v = float(m[1])
        out["T"] = v + 273.15 if m[2][0] == "c" else v if m[2][0] == "k" else (v - 32) / 1.8 + 273.15
    if m := re.search(r"(\d+(?:\.\d+)?)\s*(bara?|kpa|mpa|pa|atm|psi)\b", low):
        out["P"] = float(m[1]) * {"b": 1e5, "k": 1e3, "m": 1e6, "p": 1.0, "a": 101325.0}[m[2][0]] * (6894.757 if m[2] == "psi" else 1)
    if m := re.search(r"(?:quality|dryness(?: fraction)?)(?: of)?\s*(\d+(?:\.\d+)?)\s*(%)?|\bx\s*=\s*(\d+(?:\.\d+)?)", low):
        out["Q"] = float(m[1] or m[3]) / (100 if m[2] or float(m[1] or m[3]) > 1 else 1)
    elif re.search(r"saturated (?:vapou?r|steam)|dry steam", low):
        out["Q"] = 1.0
    elif re.search(r"saturated (?:liquid|water)", low):
        out["Q"] = 0.0
    if m := re.search(r"(?:enthalpy|h)\s*(?:of|=)\s*(\d+(?:\.\d+)?)\s*kj/kg\b", low):
        out["H"] = float(m[1]) * 1e3
    if m := re.search(r"(?:entropy|s)\s*(?:of|=)\s*(\d+(?:\.\d+)?)\s*kj/\(?kg", low):
        out["S"] = float(m[1]) * 1e3
    return fluid, out


def fluid_property(what: str, fluid: str, at: dict[str, float]) -> tuple[float, str, str]:
    """Look up a property of a fluid at a pressure and temperature.

    Args:
        what (str): Its name, as in ``PROPS``.
        fluid (str): CoolProp's name.
        at (dict[str, float]): Two inputs in SI units; one with saturation or latent heat.

    Returns:
        tuple[float, str, str]: The value, its unit and the phase.

    Raises:
        ValueError: When the state is incomplete or impossible.
    """
    try:
        from CoolProp.CoolProp import PhaseSI, PropsSI
    except ImportError:
        raise ValueError("Fluid properties need one more package: pip install CoolProp") from None
    key, scale, unit_name = PROPS[what]
    inputs = dict(at)
    try:
        if key == "LH":
            k = "T" if "T" in at else "P"
            return (PropsSI("H", k, at[k], "Q", 1, fluid) - PropsSI("H", k, at[k], "Q", 0, fluid)) * scale, unit_name, "evaporating"
        if what in ("saturation temperature", "boiling point", "saturation pressure", "vapour pressure", "vapor pressure"):
            inputs = {k: v for k, v in at.items() if k in "TP"}
            inputs.setdefault("Q", 0.0)
            if "T" not in inputs and "P" not in inputs:
                inputs["P"] = 101325.0
        if len(inputs) == 1 and "Q" not in inputs:
            inputs["P" if "P" not in inputs else "T"] = 101325.0 if "P" not in inputs else 298.15
        if len(inputs) != 2:
            raise ValueError("Give two of temperature, pressure, quality, enthalpy and entropy")
        (a, x), (b, y) = inputs.items()
        v = PropsSI(key, a, x, b, y, fluid)
        phase = "" if "Q" in inputs else str(PhaseSI(a, x, b, y, fluid)).replace("_", " ")
    except ValueError as exc:
        if str(exc).startswith("Give two"):
            raise
        raise ValueError("That state is impossible or outside the range of the equations: " + str(exc).split(":")[0][:160]) from None
    if not math.isfinite(v):
        raise ValueError("There is no value for that state")
    if unit_name == "°C":
        v -= 273.15
    return (1 / v if what == "specific volume" else v * scale), unit_name, phase


# -- optimisation ----------------------------------------------------------------------------------------------------------
def ranges(text: str) -> dict[str, tuple[float, float]]:
    """Bounds such as "x 0 to 5" or "0 <= x <= 5".

    Args:
        text (str): The request.

    Returns:
        dict[str, tuple[float, float]]: Variable to lower and upper bound.
    """
    n = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"
    out = {m[1]: (float(m[2]), float(m[3])) for m in re.finditer(rf"\b([A-Za-z]\w*)\s*(?:from|between|in|=|:)?\s*\[?{n}\s*(?:to|and|\.\.|,|-(?=\d))\s*{n}\]?", text) if m[1] not in ("to", "and", "from", "between", "for", "in", "with")}
    out.update({m[2]: (float(m[1]), float(m[3])) for m in re.finditer(rf"{n}\s*<=?\s*([A-Za-z]\w*)\s*<=?\s*{n}", text)})
    return {k: (min(v), max(v)) for k, v in out.items()}


def minimise(goal: str, limits: list[str], bounds: dict[str, tuple[float, float]], most: bool = False) -> dict:
    """Find the best values of the variables within the limits.

    Args:
        goal (str): The expression.
        limits (list[str]): Conditions such as ``x + y >= 1``.
        bounds (dict[str, tuple[float, float]]): The range of every variable.
        most (bool): Look for the largest value instead. Defaults to ``False``.

    Returns:
        dict: ``x`` by name, ``value``, ``ok`` and ``active`` limits.

    Raises:
        ValueError: When something can't be read or nothing fits.
    """
    from scipy.optimize import NonlinearConstraint, differential_evolution, minimize
    over = sorted(bounds)
    f, cons = function(goal, over), []
    for c in limits:
        m = re.fullmatch(r"(.+?)(<=|>=|<|>|=)(.+)", c.replace("≤", "<=").replace("≥", ">="))
        if not m:
            raise ValueError(f"I can't read the limit \"{c}\"")
        g = function(f"({m[1]}) - ({m[3]})", over)
        cons.append((g, -np.inf if m[2][0] == "<" else 0.0, 0.0 if m[2][0] in "<=" else np.inf, c.strip()))
    sign, box = -1.0 if most else 1.0, [bounds[v] for v in over]
    wide = [NonlinearConstraint(lambda x, g=g: g(*x), lo - (1e-4 if lo == hi else 0), hi + (1e-4 if lo == hi else 0)) for g, lo, hi, _ in cons]
    best = differential_evolution(lambda x: sign * f(*x), box, constraints=wide, seed=1, tol=1e-9, maxiter=400, polish=False)
    spec = [d for g, lo, hi, _ in cons for d in ([{"type": "eq", "fun": lambda x, g=g: g(*x)}] if lo == hi else [{"type": "ineq", "fun": (lambda x, g=g: g(*x)) if hi == np.inf else (lambda x, g=g: -g(*x))}])]
    fine = minimize(lambda x: sign * f(*x), best.x, bounds=box, constraints=spec, method="SLSQP", options={"ftol": 1e-12, "maxiter": 300})

    def fits(x: Any) -> bool:
        """Whether a point respects every limit.

        Args:
            x (Any): The point.

        Returns:
            bool: True if so.
        """
        return all(lo - 1e-4 <= g(*x) <= hi + 1e-4 for g, lo, hi, _ in cons)
    x = fine.x if fits(fine.x) and (not fits(best.x) or fine.fun <= best.fun + 1e-9) else best.x
    if not fits(x):
        raise ValueError("Nothing within those ranges meets every limit")
    return {"x": dict(zip(over, map(float, x))), "value": float(f(*x)), "active": [t for g, lo, hi, t in cons if abs(g(*x)) < 1e-3 * (1 + abs(float(f(*x))))] + [f"{v} at its {'lower' if abs(q - bounds[v][0]) < 1e-6 * (1 + abs(q)) else 'upper'} bound" for v, q in zip(over, x) if min(abs(q - bounds[v][0]), abs(q - bounds[v][1])) < 1e-6 * (1 + abs(q))]}


def pareto(goals: list[tuple[str, bool]], bounds: dict[str, tuple[float, float]], limits: list[str], size: int = 120, rounds: int = 150) -> list[dict]:
    """The best compromises between two or more goals (NSGA-II).

    Args:
        goals (list[tuple[str, bool]]): Expression and whether more is better.
        bounds (dict[str, tuple[float, float]]): The range of every variable.
        limits (list[str]): Conditions.
        size (int): Designs in each generation. Defaults to ``120``.
        rounds (int): Generations. Defaults to ``150``.

    Returns:
        list[dict]: ``x`` by name and ``f``, sorted by the first goal.
    """
    over = sorted(bounds)
    lo, hi = np.array([bounds[v][0] for v in over]), np.array([bounds[v][1] for v in over])
    fs = [(function(g, over), -1.0 if up else 1.0) for g, up in goals]
    cs = []
    for c in limits:
        m = re.fullmatch(r"(.+?)(<=|>=|<|>)(.+)", c)
        if not m:
            raise ValueError(f"I can't read the limit \"{c}\"")
        cs.append((function(f"({m[1]}) - ({m[3]})", over), 1.0 if m[2][0] == "<" else -1.0))
    rng = np.random.default_rng(3)

    def score(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Goals and broken limits of many designs.

        Args:
            x (np.ndarray): The designs.

        Returns:
            tuple[np.ndarray, np.ndarray]: Goals (less is better) and how much the limits are broken.
        """
        cols = [x[:, i] for i in range(x.shape[1])]
        f = np.stack([s * g(*cols) for g, s in fs], 1)
        v = sum((np.maximum(0, s * g(*cols)) for g, s in cs), np.zeros(len(x)))
        return np.where(np.isfinite(f), f, 1e30), v

    def rank(f: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which front each design is on, and how lonely it is there.

        Args:
            f (np.ndarray): The goals.
            v (np.ndarray): The broken limits.

        Returns:
            tuple[np.ndarray, np.ndarray]: Front numbers and distances.
        """
        better = (np.all(f[:, None] <= f[None], 2) & np.any(f[:, None] < f[None], 2) & (v[:, None] <= 1e-9) & (v[None] <= 1e-9)) | (v[:, None] < v[None] - 1e-12)
        left, front, n = better.sum(0), np.full(len(f), -1), 0
        while (front < 0).any():
            now = (left == 0) & (front < 0)
            if not now.any():
                front[front < 0] = n
                break
            front[now] = n
            left = left - better[now].sum(0)
            n += 1
        far = np.zeros(len(f))
        for k in range(front.max() + 1):
            idx = np.where(front == k)[0]
            for j in range(f.shape[1]):
                o = idx[np.argsort(f[idx, j])]
                far[o[0]] = far[o[-1]] = np.inf
                span = f[o[-1], j] - f[o[0], j] or 1.0
                far[o[1:-1]] += (f[o[2:], j] - f[o[:-2], j]) / span
        return front, far
    x = rng.uniform(lo, hi, (size, len(over)))
    f, v = score(x)
    for _ in range(rounds):
        front, far = rank(f, v)
        i, j = rng.integers(0, size, (2, size, 2))
        pick = [np.where((front[a[:, 0]] < front[a[:, 1]]) | ((front[a[:, 0]] == front[a[:, 1]]) & (far[a[:, 0]] > far[a[:, 1]])), a[:, 0], a[:, 1]) for a in (i, j)]
        a, b = x[pick[0]], x[pick[1]]
        u = rng.random(a.shape)
        beta = np.where(u < 0.5, (2 * u) ** (1 / 16), (1 / (2 * (1 - u) + 1e-12)) ** (1 / 16))
        kids = 0.5 * ((1 + beta) * a + (1 - beta) * b)
        kids += np.where(rng.random(a.shape) < 1 / len(over), rng.normal(0, 0.08, a.shape) * (hi - lo), 0)
        kids = np.clip(kids, lo, hi)
        kf, kv = score(kids)
        x, f, v = np.vstack([x, kids]), np.vstack([f, kf]), np.concatenate([v, kv])
        front, far = rank(f, v)
        keep = np.lexsort((-far, front))[:size]
        x, f, v = x[keep], f[keep], v[keep]
    front, _ = rank(f, v)
    good = (front == 0) & (v <= 1e-6)
    rows = [{"x": dict(zip(over, map(float, xi))), "f": [float(s * y) for (_, s), y in zip(fs, fi)]} for xi, fi in zip(x[good], f[good])]
    return sorted(rows, key=lambda r: r["f"][0])
