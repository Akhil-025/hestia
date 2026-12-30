"""Descriptive PV checks using explicit units and one observation per record.

Needed columns: ``setup``, ``tilt_deg``, ``Pm_W`` (W) and ``G_W_m2`` (W/m²). Optional: ``session``, ``time`` and ``fault``.
Pm/G has the unit m². It is not an efficiency, because nothing here knows the module's area.
"""
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import isclose, isfinite, sqrt
from statistics import mean, stdev

FIELDS = ("setup", "tilt_deg", "Pm_W", "G_W_m2")
#: Sunlight on the ground rarely passes this, so more is probably another unit or a faulty sensor.
MAX_G = 1500
USED, OUT, CHECK = "Included", "Excluded", "Check"
_NO_FAULT = {"", "0", "no", "false", "ok", "none", "n"}
_BASE = ("bare", "no reflector", "without", "none", "reference", "baseline", "control")


def numbers(row):
    """The checked values of one record.

    Args:
        row (dict): Column to text.

    Returns:
        tuple[str, Decimal, Decimal, Decimal]: Setup, tilt in degrees, power in W and irradiance in W/m².

    Raises:
        ValueError: When one is missing or impossible.
    """
    name = row["setup"].strip()
    try:
        angle, power, irradiance = [Decimal(row[k].strip()) for k in FIELDS[1:]]
    except InvalidOperation as exc:
        raise ValueError("a value isn't a number") from exc
    if not name:
        raise ValueError("no setup")
    if not all(v.is_finite() and abs(v.adjusted()) < 50 for v in (angle, power, irradiance)):
        raise ValueError("a value isn't a number")
    if not 0 <= angle <= 90:
        raise ValueError("tilt outside 0 to 90 degrees")
    if power < 0:
        raise ValueError("negative power")
    if irradiance <= 0:
        raise ValueError("irradiance is zero or negative")
    return name, angle, power, irradiance


def quality(rows, without=()):
    """Decide for every record whether it counts. Nothing is dropped silently.

    Args:
        rows (list[list[str]]): The table with its header first.
        without (Iterable[dict]): Your own exclusions: ``column`` and ``values``, or ``records`` (numbers from 1), each with a ``why``.

    Returns:
        list[dict]: For each record ``record``, ``state``, ``why`` and, when readable, ``setup``, ``tilt``, ``power``, ``irradiance``,
        ``ratio`` and ``session``.

    Raises:
        ValueError: When a column is missing, there is no record, or an exclusion matches nothing.
    """
    header, *records = rows
    header = [h.strip() for h in header]
    if len(header) != len(set(header)) or not set(FIELDS).issubset(header):
        raise ValueError("Require unique headers including " + ", ".join(FIELDS))
    if not records:
        raise ValueError("No observations")
    without = [dict(w) for w in without]
    for w in without:
        if w.get("column") and w["column"] not in header:
            raise ValueError(f"There is no column {w['column']} to exclude by")
    hits, seen, out = [0] * len(without), {}, []
    for index, values in enumerate(records, 1):
        row = dict(zip(header, values))
        item = {"record": index, "state": USED, "why": "", "session": row.get("session", "").strip()}
        out.append(item)
        try:
            name, angle, power, irradiance = numbers(row)
            ratio = float(power / irradiance)
            if not isfinite(ratio) or not isclose(ratio, float(power) / float(irradiance), rel_tol=1e-12):
                raise ArithmeticError("Inconsistent normalized power")
            item.update(setup=name, tilt=angle, power=power, irradiance=irradiance, ratio=ratio)
        except ValueError as exc:
            item.update(state=OUT, why=str(exc))
        for n, w in enumerate(without):
            wanted = {str(v).strip().lower() for v in w.get("values") or ()}
            if index in (w.get("records") or ()) or w.get("column") and row[w["column"]].strip().lower() in wanted:
                hits[n] += 1
                if item["state"] != OUT:
                    item.update(state=OUT, why=w.get("why") or "you excluded it")
        if item["state"] == OUT:
            continue
        if row.get("fault", "").strip().lower() not in _NO_FAULT:
            item.update(state=OUT, why="marked as a sensor fault")
        elif irradiance > MAX_G:
            item.update(state=CHECK, why=f"irradiance above {MAX_G} W/m²: check the unit or the sensor")
        elif row.get("time", "").strip():
            key = (name, angle, item["session"], row["time"].strip())
            if key in seen:
                item.update(state=CHECK, why=f"same setup, tilt and time as record {seen[key]}")
            seen.setdefault(key, index)
    for n, w in enumerate(without):
        if not hits[n]:
            raise ValueError(f"No record matches the exclusion {w.get('records') or w.get('values')}")
    return out


def groups(records):
    """Average the counted records by setup and tilt, and work the averages out again in another way.

    Args:
        records (list[dict]): From ``quality``.

    Returns:
        list[dict]: ``setup``, ``tilt``, ``n``, ``mean`` and ``sd`` (None for a single value), in m².

    Raises:
        ValueError: When no record counts.
        ArithmeticError: When the two calculations differ.
    """
    by = defaultdict(list)
    for r in records:
        if r["state"] == USED:
            by[(r["setup"], r["tilt"])].append(r)
    if not by:
        raise ValueError("All records failed quality checks")
    out = []
    for (name, angle), rs in sorted(by.items()):
        values = [r["ratio"] for r in rs]
        exact = [Fraction(r["power"]) / Fraction(r["irradiance"]) for r in rs]
        middle = sum(exact) / len(exact)
        again = sqrt(sum((x - middle) ** 2 for x in exact) / (len(exact) - 1)) if len(exact) > 1 else None
        m, sd = mean(values), stdev(values) if len(values) > 1 else None
        if not isclose(m, float(middle), rel_tol=1e-9, abs_tol=1e-300) or sd is not None and not isclose(sd, again, rel_tol=1e-6, abs_tol=1e-12):
            raise ArithmeticError(f"Two calculations of {name} at {angle} degrees disagree")
        out.append({"setup": name, "tilt": angle, "n": len(values), "mean": m, "sd": sd})
    return out


def _quantile(df):
    """The 97.5 % point of Student's t.

    Args:
        df (float): Degrees of freedom.

    Returns:
        Optional[float]: The value, or None without SciPy.
    """
    try:
        from scipy.stats import t
    except ImportError:
        return None
    return float(t.ppf(0.975, df))


def compare(records, table):
    """Compare each setup with the plain module at the same tilt, and say what stands in the way of a conclusion.

    Args:
        records (list[dict]): From ``quality``.
        table (list[dict]): From ``groups``.

    Returns:
        dict: ``baseline``, ``rows`` (difference in percent, with a 95 % range where there are at least 3 values on each side), ``limits``
        (sentences) and ``conclusive``.
    """
    names = sorted({g["setup"] for g in table})
    base = next((n for word in _BASE for n in names if word in n.lower()), "")
    at = {(g["setup"], g["tilt"]): g for g in table}
    rows, limits, mixed = [], [], False
    for g in table:
        b = at.get((base, g["tilt"]))
        if not base or g["setup"] == base or b is None or not b["mean"]:
            continue
        row = {"setup": g["setup"], "tilt": g["tilt"], "percent": 100 * (g["mean"] / b["mean"] - 1), "low": None, "high": None, "verdict": "too few values to judge"}
        if min(g["n"], b["n"]) >= 3:
            u, v = g["sd"] ** 2 / g["n"], b["sd"] ** 2 / b["n"]
            se = sqrt(u + v)
            q = _quantile((u + v) ** 2 / (u ** 2 / (g["n"] - 1) + v ** 2 / (b["n"] - 1))) if se else 0.0
            if q is not None:
                d = g["mean"] - b["mean"]
                row["low"], row["high"] = 100 * (d - q * se) / b["mean"], 100 * (d + q * se) / b["mean"]
                row["verdict"] = "higher" if row["low"] > 0 else "lower" if row["high"] < 0 else "no clear difference"
        rows.append(row)
    if not base:
        limits.append("No setup looks like the plain module (such as Bare), so there is no comparison.")
    used = [r for r in records if r["state"] == USED]
    sessions = defaultdict(set)
    for r in used:
        sessions[r["setup"]].add(r["session"])
    if not any(r["session"] for r in used):
        mixed = True
        limits.append("The data name no session, so an effect of the day can't be told from an effect of the reflector.")
    elif len(names) > 1 and any(a != b and not sessions[a] & sessions[b] for a in names for b in names):
        mixed = True
        alone = [n for n in names if not any(sessions[n] & sessions[o] for o in names if o != n)]
        limits.append(f"{' and '.join(alone) or 'Some setups'} shared no session with the others, so the reflector and the day are mixed up. These data can't separate them.")
    if any(g["n"] < 3 for g in table):
        limits.append("Some groups have fewer than 3 values, so their spread says little.")
    if any(r["low"] is not None for r in rows):
        limits.append("The 95 % ranges treat readings as independent. Readings taken close together aren't fully independent, so the real ranges are wider.")
    limits.append("Module temperature, shading and rear-side light were not corrected for.")
    return {"baseline": base, "rows": rows, "limits": limits, "conclusive": bool(rows) and not mixed and all(r["low"] is not None for r in rows)}


def study(rows, without=()):
    """Everything the documents need.

    Args:
        rows (list[list[str]]): The table with its header first.
        without (Iterable[dict]): Your own exclusions, as for ``quality``.

    Returns:
        dict: ``records``, ``groups``, ``compare`` and ``counts``.

    Raises:
        ArithmeticError: When records got lost.
    """
    records = quality(rows, without)
    table = groups(records)
    counts = Counter(r["state"] for r in records)
    if sum(counts.values()) != len(rows) - 1 or sum(g["n"] for g in table) != counts[USED]:
        raise ArithmeticError("Record counts do not reconcile")
    return {"records": records, "groups": table, "compare": compare(records, table), "counts": {k: counts[k] for k in (USED, OUT, CHECK)}}


def analyse(rows):
    """The static sheets and report text for ``workshop.py pv``.

    Args:
        rows (list[list[str]]): The table with its header first.

    Returns:
        tuple[dict, str]: Sheet name to rows, and the report.
    """
    got = study(rows)
    left_out = got["counts"][OUT] + got["counts"][CHECK]
    qc = [["Record", "QC", "Pm/G (m²)"]]
    qc += [[r["record"], r["state"] + (f" - {r['why']}" if r["why"] else ""), format(r["ratio"], ".12g") if r["state"] == USED else ""] for r in got["records"]]
    summary = [["Setup", "Tilt (deg)", "n", "Mean Pm/G (m²)", "Sample SD (m²)"]]
    report = ["## Scope", f"{len(rows) - 1} records, {left_out} excluded. Each accepted observation has equal weight.",
              "Pm/G is power divided by irradiance. It has units of area and is not efficiency.",
              "The grouped means are descriptive. Check session, shading and temperature effects before attributing differences to reflectors."]
    for g in got["groups"]:
        avg, sd = format(g["mean"], ".12g"), format(g["sd"], ".12g") if g["sd"] is not None else "N/A"
        summary.append([g["setup"], str(g["tilt"]), g["n"], avg, sd])
        report.extend([f"## {g['setup']} at {g['tilt']} degrees", f"n = {g['n']}. Mean Pm/G = {avg} m². Sample SD (m²) = {sd}."])
    return {"Measurements": rows, "Quality": qc, "Summary": summary}, "\n".join(report)
