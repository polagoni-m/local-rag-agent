"""Agent tools: JSON schemas, implementations and a registry that validates calls.

Tools
-----
search_docs       hybrid retrieval over the ROS 2 documentation snapshot
calculator        safe arithmetic (AST whitelist) plus days_between() for dates
convert_units     unit conversion inside one physical dimension
ros2_distro_info  lookup in the ROS 2 distribution table (release / EOL dates, ROS Boss)
"""

from __future__ import annotations

import ast
import csv
import json
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import jsonschema


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]

    def schema(self) -> dict:
        """OpenAI/Qwen-style function schema."""
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class ToolResult:
    ok: bool
    content: Any
    error: str | None = None

    def to_text(self, max_chars: int = 4000) -> str:
        payload = {"ok": self.ok, "result": self.content} if self.ok else {"ok": False, "error": self.error}
        s = json.dumps(payload, ensure_ascii=False)
        return s if len(s) <= max_chars else s[: max_chars - 3] + "..."


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        jsonschema.Draft202012Validator.check_schema(tool.parameters)
        self.tools[tool.name] = tool

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def validate(self, name: str, arguments: Any) -> str | None:
        """Return an error string, or None if the call matches a registered tool's schema."""
        if name not in self.tools:
            return f"unknown tool '{name}'. Available: {', '.join(self.tools)}"
        if not isinstance(arguments, dict):
            return "arguments must be a JSON object"
        errors = sorted(jsonschema.Draft202012Validator(self.tools[name].parameters).iter_errors(arguments),
                        key=lambda e: list(e.path))
        if errors:
            e = errors[0]
            where = "/".join(str(p) for p in e.path) or "(root)"
            return f"invalid arguments at {where}: {e.message}"
        return None

    def call(self, name: str, arguments: Any) -> ToolResult:
        err = self.validate(name, arguments)
        if err:
            return ToolResult(False, None, err)
        try:
            return ToolResult(True, self.tools[name].fn(**arguments))
        except ToolError as e:
            return ToolResult(False, None, str(e))
        except Exception as e:  # noqa: BLE001 - tool failures are reported to the model, not raised
            return ToolResult(False, None, f"{type(e).__name__}: {e}")


class ToolError(ValueError):
    """An expected, user-facing tool failure (bad unit, unknown distro, ...)."""


# --------------------------------------------------------------------------- calculator

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def days_between(start: str, end: str) -> int:
    """Days from ISO date ``start`` to ISO date ``end`` (YYYY-MM-DD)."""
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


_FUNCS: dict[str, Callable] = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin,
    "acos": math.acos, "atan": math.atan, "atan2": math.atan2, "log": math.log, "log10": math.log10,
    "exp": math.exp, "abs": abs, "round": round, "min": min, "max": max, "floor": math.floor,
    "ceil": math.ceil, "radians": math.radians, "degrees": math.degrees, "days_between": days_between,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float | int:
    """Evaluate an arithmetic expression without exec/eval: only numbers, + - * / // % **,
    parentheses, the whitelisted functions and the constants pi and e."""
    expression = expression.replace("^", "**")
    if len(expression) > 200:
        raise ToolError("expression too long (max 200 characters)")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ToolError(f"could not parse expression: {e.msg}") from None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value  # only meaningful as a days_between() argument
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolError("exponent too large")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolError(f"unsupported syntax: {ast.dump(node)[:60]}")

    try:
        result = ev(tree)
    except ZeroDivisionError:
        raise ToolError("division by zero") from None
    if isinstance(result, str):
        raise ToolError("expression evaluated to a string")
    return result


def calculator(expression: str) -> dict:
    value = safe_eval(expression)
    if isinstance(value, float):
        value = round(value, 10)
    return {"expression": expression, "value": value}


# --------------------------------------------------------------------------- unit conversion

# dimension -> canonical unit -> factor to the dimension's base unit
_UNITS: dict[str, dict[str, float]] = {
    "length": {"m": 1.0, "km": 1000.0, "cm": 0.01, "mm": 0.001, "um": 1e-6, "in": 0.0254, "ft": 0.3048,
               "yd": 0.9144, "mi": 1609.344},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "min": 60.0, "h": 3600.0, "day": 86400.0},
    "speed": {"m/s": 1.0, "km/h": 1000.0 / 3600.0, "mph": 0.44704, "ft/s": 0.3048},
    "angle": {"rad": 1.0, "deg": math.pi / 180.0},
    "angular_rate": {"rad/s": 1.0, "deg/s": math.pi / 180.0},
    "frequency": {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "rpm": 1.0 / 60.0},
    "data": {"B": 1.0, "KB": 1e3, "MB": 1e6, "GB": 1e9, "KiB": 1024.0, "MiB": 1024.0**2, "GiB": 1024.0**3,
             "bit": 0.125},
    "mass": {"kg": 1.0, "g": 1e-3, "lb": 0.45359237},
}
_ALIASES = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m", "kilometer": "km", "kilometers": "km",
    "kilometre": "km", "kilometres": "km", "centimeter": "cm", "centimeters": "cm", "centimetre": "cm",
    "centimetres": "cm", "millimeter": "mm", "millimeters": "mm", "inch": "in", "inches": "in", "foot": "ft",
    "feet": "ft", "yard": "yd", "yards": "yd", "mile": "mi", "miles": "mi",
    "sec": "s", "secs": "s", "second": "s", "seconds": "s", "millisecond": "ms", "milliseconds": "ms",
    "microsecond": "us", "microseconds": "us", "nanosecond": "ns", "nanoseconds": "ns", "minute": "min",
    "minutes": "min", "hour": "h", "hours": "h", "hr": "h", "days": "day",
    "mps": "m/s", "kph": "km/h", "kmh": "km/h", "km/hr": "km/h", "miles/h": "mph",
    "radian": "rad", "radians": "rad", "degree": "deg", "degrees": "deg", "°": "deg",
    "rad/sec": "rad/s", "deg/sec": "deg/s", "°/s": "deg/s",
    "hz": "Hz", "hertz": "Hz", "khz": "kHz", "mhz": "MHz", "ghz": "GHz", "rev/min": "rpm",
    "byte": "B", "bytes": "B", "kb": "KB", "mb": "MB", "gb": "GB", "kib": "KiB", "mib": "MiB", "gib": "GiB",
    "bits": "bit", "kilogram": "kg", "kilograms": "kg", "gram": "g", "grams": "g", "pound": "lb", "pounds": "lb",
    "lbs": "lb",
}


def canonical_unit(unit: str) -> tuple[str, str]:
    """Return (dimension, canonical unit name) or raise ToolError."""
    u = unit.strip()
    u = _ALIASES.get(u, _ALIASES.get(u.lower(), u))
    for dim, table in _UNITS.items():
        if u in table:
            return dim, u
    raise ToolError(f"unknown unit '{unit}'. Supported: " + ", ".join(u for t in _UNITS.values() for u in t))


def convert_units(value: float, from_unit: str, to_unit: str) -> dict:
    d1, u1 = canonical_unit(from_unit)
    d2, u2 = canonical_unit(to_unit)
    if d1 != d2:
        raise ToolError(f"cannot convert {d1} ({u1}) to {d2} ({u2})")
    result = value * _UNITS[d1][u1] / _UNITS[d2][u2]
    return {"value": value, "from_unit": u1, "to_unit": u2, "result": round(result, 10)}


# --------------------------------------------------------------------------- distro table

@dataclass
class DistroTable:
    rows: list[dict]

    @staticmethod
    def load(path: Path) -> DistroTable:
        with open(path, newline="", encoding="utf-8") as fh:
            return DistroTable(list(csv.DictReader(fh)))

    def lookup(self, distro: str, field: str = "all") -> dict:
        key = re.sub(r"[\s_\-]+", " ", distro.strip().lower())
        key = re.sub(r"^ros ?2 ", "", key).strip()
        if key in ("all", "*", "list"):
            return {"distributions": self.rows}
        matches = [r for r in self.rows
                   if key and (key in r["distro"].lower().replace("-", " ") or r["distro"].lower().split()[0] == key.split()[0])]
        if not matches:
            names = ", ".join(r["distro"] for r in self.rows)
            raise ToolError(f"unknown distribution '{distro}'. Known: {names}, or 'all'")
        row = matches[0]
        if field == "all":
            return dict(row)
        return {"distro": row["distro"], field: row[field]}


def extract_distro_rows(section_texts: list[str]) -> list[dict]:
    """Parse the 'Distro | Release date | Logo | EOL date | ROS Boss' tables of the Releases page."""
    rows = []
    for text in section_texts:
        lines = text.split("\n")
        if not any(line.startswith("Distro | Release date") for line in lines):
            continue
        future = "TBD" in text
        for line in lines:
            cells = [c.strip() for c in line.split("|")]
            if len(cells) != 5 or cells[0] == "Distro":
                continue
            name = cells[0]
            if not re.fullmatch(r"[A-Z][a-z]+ [A-Z][\w-]+", name):
                continue  # skips alpha/beta pre-releases
            rows.append({"distro": name, "release_date": cells[1], "eol_date": cells[3],
                         "ros_boss": cells[4], "status": "planned" if future else "released"})
    return rows


def write_distro_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["distro", "release_date", "eol_date", "ros_boss", "status"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- registry factory

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 2, "description": "What to look for in the ROS 2 docs"},
        "k": {"type": "integer", "minimum": 1, "maximum": 8, "description": "Number of passages (default 4)"},
    },
    "required": ["query"],
    "additionalProperties": False,
}
CALC_SCHEMA = {
    "type": "object",
    "properties": {"expression": {"type": "string", "minLength": 1,
                                  "description": "Arithmetic expression, e.g. '3*60/0.02' or "
                                                 "\"days_between('2022-05-23', '2024-05-23')\""}},
    "required": ["expression"],
    "additionalProperties": False,
}
CONVERT_SCHEMA = {
    "type": "object",
    "properties": {
        "value": {"type": "number"},
        "from_unit": {"type": "string"},
        "to_unit": {"type": "string"},
    },
    "required": ["value", "from_unit", "to_unit"],
    "additionalProperties": False,
}
DISTRO_SCHEMA = {
    "type": "object",
    "properties": {
        "distro": {"type": "string", "description": "Distribution name, e.g. 'humble', or 'all' for the full table"},
        "field": {"type": "string", "enum": ["release_date", "eol_date", "ros_boss", "all"]},
    },
    "required": ["distro"],
    "additionalProperties": False,
}


def build_registry(search_fn: Callable[[str, int], list[dict]] | None, distro_table: DistroTable | None) -> ToolRegistry:
    reg = ToolRegistry()
    if search_fn is not None:
        reg.register(Tool("search_docs",
                          "Search the ROS 2 Jazzy documentation and return the most relevant passages with "
                          "their source ids. Use it for any question about ROS 2 concepts, commands or APIs.",
                          SEARCH_SCHEMA, lambda query, k=4: search_fn(query, k)))
    reg.register(Tool("calculator",
                      "Evaluate an arithmetic expression. Supports + - * / // % ** (or ^), parentheses, "
                      "sqrt, sin, cos, tan, log, exp, radians, degrees, round, min, max, pi, e and "
                      "days_between('YYYY-MM-DD', 'YYYY-MM-DD') for the number of days between two dates.",
                      CALC_SCHEMA, calculator))
    reg.register(Tool("convert_units",
                      "Convert a value between units of the same dimension: length (m, km, cm, mm, in, ft, "
                      "mi), time (s, ms, us, ns, min, h), speed (m/s, km/h, mph), angle (rad, deg), angular "
                      "rate (rad/s, deg/s), frequency (Hz, kHz, MHz, rpm), data size (B, KB, MB, GB, KiB, "
                      "MiB, GiB), mass (kg, g, lb).",
                      CONVERT_SCHEMA, convert_units))
    if distro_table is not None:
        reg.register(Tool("ros2_distro_info",
                          "Look up a ROS 2 distribution in the official distribution table: release date, "
                          "end-of-life (EOL) date and ROS Boss. Use distro='all' to get the whole table.",
                          DISTRO_SCHEMA, lambda distro, field="all": distro_table.lookup(distro, field)))
    return reg
