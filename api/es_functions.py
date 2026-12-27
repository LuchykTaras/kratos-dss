from __future__ import annotations

import ast
import inspect
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Перевірка типів CLIPS (у Python bool є підкласом int, тому виключаємо його!)
# ---------------------------------------------------------------------------


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_integer(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_float(v: Any) -> bool:
    return isinstance(v, float)


def _is_string(v: Any) -> bool:
    return isinstance(v, str)


def _is_symbol(v: Any) -> bool:
    return isinstance(v, str) and bool(v) and not any(ch.isspace() for ch in v)


def _is_boolean(v: Any) -> bool:
    return isinstance(v, bool)


def _is_multifield(v: Any) -> bool:
    return isinstance(v, list)


TYPE_CHECKERS: Dict[str, Callable[[Any], bool]] = {
    "ANY": lambda _v: True,
    "NUMBER": _is_number,
    "INTEGER": _is_integer,
    "FLOAT": _is_float,
    "STRING": _is_string,
    "SYMBOL": _is_symbol,
    "BOOLEAN": _is_boolean,
    "MULTIFIELD": _is_multifield,
}


# ---------------------------------------------------------------------------
# Бібліотека функцій ЕС (відповідники вбудованих функцій CLIPS)
# ---------------------------------------------------------------------------


def _num_check(args: Tuple[Any, ...], name: str, min_len: int = 1) -> None:
    if len(args) < min_len:
        raise ValueError(f"{name}: очікується щонайменше {min_len} аргумент(ів)")
    for a in args:
        if not _is_number(a):
            raise TypeError(f"{name}: аргумент {a!r} не є числом (NUMBER)")


def lib_add(*args: Any) -> float | int:
    _num_check(args, "+", 1)
    return sum(args)


def lib_sub(*args: Any) -> float | int:
    _num_check(args, "-", 1)
    if len(args) == 1:
        return -args[0]
    acc = args[0]
    for a in args[1:]:
        acc -= a
    return acc


def lib_mul(*args: Any) -> float | int:
    _num_check(args, "*", 1)
    acc: float | int = 1
    for a in args:
        acc *= a
    return acc


def lib_div_op(*args: Any) -> float:
    _num_check(args, "/", 2)
    acc = float(args[0])
    for a in args[1:]:
        if a == 0:
            raise ZeroDivisionError("Ділення на нуль")
        acc /= a
    return acc


def lib_int_div(a: Any, b: Any) -> int:
    _num_check((a, b), "div", 2)
    if b == 0:
        raise ZeroDivisionError("Ділення на нуль")
    return int(a // b)


def lib_mod(a: Any, b: Any) -> float | int:
    _num_check((a, b), "mod", 2)
    if b == 0:
        raise ZeroDivisionError("Ділення на нуль")
    return a % b


def lib_min(*args: Any) -> float | int:
    _num_check(args, "min", 1)
    return min(args)


def lib_max(*args: Any) -> float | int:
    _num_check(args, "max", 1)
    return max(args)


def lib_abs(x: Any) -> float | int:
    _num_check((x,), "abs", 1)
    return abs(x)


def lib_round(x: Any, ndigits: int = 0) -> int | float:
    _num_check((x,), "round", 1)
    if not _is_integer(ndigits):
        raise TypeError("round: кількість знаків має бути цілим числом")
    return round(x, ndigits) if ndigits > 0 else round(x)


def lib_sqrt(x: Any) -> float:
    _num_check((x,), "sqrt", 1)
    if x < 0:
        raise ValueError("sqrt: аргумент не може бути від'ємним")
    return math.sqrt(x)


def lib_str_cat(*args: Any) -> str:
    return "".join(str(a) for a in args)


def lib_upcase(s: Any) -> str:
    if not _is_string(s):
        raise TypeError("upcase: очікується STRING")
    return s.upper()


def lib_lowcase(s: Any) -> str:
    if not _is_string(s):
        raise TypeError("lowcase: очікується STRING")
    return s.lower()


def lib_str_length(s: Any) -> int:
    if not _is_string(s):
        raise TypeError("str-length: очікується STRING")
    return len(s)


def lib_sub_string(begin: Any, end: Any, s: Any) -> str:
    if not (_is_integer(begin) and _is_integer(end) and _is_string(s)):
        raise TypeError("sub-string: очікуються (INTEGER, INTEGER, STRING)")
    if begin < 1 or end < begin:
        return ""
    return s[begin - 1 : end]


def lib_length_m(seq: Any) -> int:
    if not _is_multifield(seq):
        raise TypeError("length$: очікується список (MULTIFIELD)")
    return len(seq)


def lib_nth_m(index: Any, seq: Any) -> Any:
    """У CLIPS індексація в nth$ починається з 1 (у Python — з 0)."""
    if not _is_integer(index):
        raise TypeError("nth$: індекс має бути цілим числом (1..length$)")
    if not _is_multifield(seq):
        raise TypeError("nth$: очікується список (MULTIFIELD)")
    if index < 1 or index > len(seq):
        raise IndexError(f"nth$: індекс {index} поза межами [1..{len(seq)}]")
    return seq[index - 1]


def lib_member_m(value: Any, seq: Any) -> int | bool:
    """Повертає 1-базовану позицію або False (аналог member$ у CLIPS)."""
    if not _is_multifield(seq):
        raise TypeError("member$: очікується список (MULTIFIELD)")
    for i, item in enumerate(seq, start=1):
        if isinstance(item, bool) != isinstance(value, bool):
            continue
        if item == value:
            return i
    return False


def lib_first_m(seq: Any) -> List[Any]:
    if not _is_multifield(seq):
        raise TypeError("first$: очікується список (MULTIFIELD)")
    return seq[:1]


def lib_rest_m(seq: Any) -> List[Any]:
    if not _is_multifield(seq):
        raise TypeError("rest$: очікується список (MULTIFIELD)")
    return seq[1:]


@dataclass
class LibraryFunction:
    name: str
    clips_name: str
    category: str
    signature: str
    description: str
    example_args: List[Any]
    func: Callable[..., Any]


LIBRARY_ENTRIES: List[LibraryFunction] = [
    LibraryFunction("add", "+", "math", "(+ ?a ?b ...)", "Сума чисел", [1.5, 2.5, 4], lib_add),
    LibraryFunction("sub", "-", "math", "(- ?a ?b ...)", "Різниця чисел (або унарний мінус)", [10, 3.5], lib_sub),
    LibraryFunction("mul", "*", "math", "(* ?a ?b ...)", "Добуток чисел", [2.5, 4], lib_mul),
    LibraryFunction("div_op", "/", "math", "(/ ?a ?b ...)", "Ділення чисел", [10, 4], lib_div_op),
    LibraryFunction("int_div", "div", "math", "(div ?a ?b)", "Цілочисельне ділення", [17, 5], lib_int_div),
    LibraryFunction("mod", "mod", "math", "(mod ?a ?b)", "Остача від ділення", [17, 5], lib_mod),
    LibraryFunction("min", "min", "math", "(min ?a ?b ...)", "Мінімум", [4.2, 1.5, 3.8], lib_min),
    LibraryFunction("max", "max", "math", "(max ?a ?b ...)", "Максимум", [4.2, 1.5, 3.8], lib_max),
    LibraryFunction("abs", "abs", "math", "(abs ?x)", "Абсолютне значення", [-12.5], lib_abs),
    LibraryFunction("round", "round", "math", "(round ?x [ndigits])", "Округлення числа", [2.666667, 2], lib_round),
    LibraryFunction("sqrt", "sqrt", "math", "(sqrt ?x)", "Квадратний корінь", [16], lib_sqrt),
    LibraryFunction("str_cat", "str-cat", "string", "(str-cat ?a ...)", "Конкатенація у рядок", ["ResNet-50", ": ", 4.2, " ms"], lib_str_cat),
    LibraryFunction("upcase", "upcase", "string", "(upcase ?s)", "Верхній регістр", ["kratos"], lib_upcase),
    LibraryFunction("lowcase", "lowcase", "string", "(lowcase ?s)", "Нижній регістр", ["ResNet-50"], lib_lowcase),
    LibraryFunction("str_length", "str-length", "string", "(str-length ?s)", "Довжина рядка", ["Transformer"], lib_str_length),
    LibraryFunction("sub_string", "sub-string", "string", "(sub-string ?begin ?end ?s)", "Підрядок (1-базовані індекси)", [1, 6, "ResNet-50"], lib_sub_string),
    LibraryFunction("length_m", "length$", "multifield", "(length$ ?list)", "Кількість елементів списку", [[1.5, 2.5, 4]], lib_length_m),
    LibraryFunction("nth_m", "nth$", "multifield", "(nth$ ?i ?list)", "i-й елемент (1-базований, як у CLIPS)", [1, [1.5, 2.5, 4]], lib_nth_m),
    LibraryFunction("member_m", "member$", "multifield", "(member$ ?val ?list)", "Позиція елемента (1-базована) або False", ["CNN", ["RNN", "CNN", "SNN"]], lib_member_m),
    LibraryFunction("first_m", "first$", "multifield", "(first$ ?list)", "Перший елемент як список", [["RNN", "CNN", "SNN"]], lib_first_m),
    LibraryFunction("rest_m", "rest$", "multifield", "(rest$ ?list)", "Хвіст списку без першого елемента", [["RNN", "CNN", "SNN"]], lib_rest_m),
    LibraryFunction("numberp", "numberp", "predicate", "(numberp ?x)", "Чи є значення числом (не bool)", [4.2], _is_number),
    LibraryFunction("integerp", "integerp", "predicate", "(integerp ?x)", "Чи є цілим числом (не bool)", [True], _is_integer),
    LibraryFunction("floatp", "floatp", "predicate", "(floatp ?x)", "Чи є дробовим числом", [1.5], _is_float),
    LibraryFunction("stringp", "stringp", "predicate", "(stringp ?x)", "Чи є рядком", ["CNN"], _is_string),
    LibraryFunction("symbolp", "symbolp", "predicate", "(symbolp ?x)", "Чи є символом (рядок без пробілів)", ["ResNet-50"], _is_symbol),
    LibraryFunction("multifieldp", "multifieldp", "predicate", "(multifieldp ?x)", "Чи є списком", [[1, 2]], _is_multifield),
]

LIBRARY_MAP: Dict[str, LibraryFunction] = {}
for _item in LIBRARY_ENTRIES:
    LIBRARY_MAP[_item.name] = _item
    LIBRARY_MAP[_item.clips_name] = _item


# ---------------------------------------------------------------------------
# Безпечний обчислювач виразів на AST (для динамічних deffunction/defmethod)
# ---------------------------------------------------------------------------

_SAFE_FUNCS: Dict[str, Callable[..., Any]] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
    "str": str,
    "sqrt": math.sqrt,
    "str_cat": lib_str_cat,
    "upcase": lib_upcase,
    "lowcase": lib_lowcase,
    "length_m": lib_length_m,
    "nth_m": lib_nth_m,
    "member_m": lib_member_m,
    "first_m": lib_first_m,
    "rest_m": lib_rest_m,
    "numberp": _is_number,
    "integerp": _is_integer,
    "floatp": _is_float,
    "stringp": _is_string,
    "symbolp": _is_symbol,
    "multifieldp": _is_multifield,
}

_SAFE_FORMAT_RE = re.compile(r"^[\.<>^+\- 0-9a-zA-Z]{0,16}$")


def safe_eval(expr: str, env: Dict[str, Any]) -> Any:
    """Безпечно обчислює вираз Python без доступу до атрибутів, імпортів і eval/exec."""
    if not expr or not expr.strip():
        raise ValueError("Порожній вираз")
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Невідома змінна: {node.id}")
        if isinstance(node, ast.List):
            return [_eval(e) for e in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_eval(e) for e in node.elts)
        if isinstance(node, ast.Subscript):
            target = _eval(node.value)
            slc = node.slice
            if isinstance(slc, ast.Slice):
                return target[
                    _eval(slc.lower) if slc.lower else None : _eval(slc.upper) if slc.upper else None : _eval(slc.step) if slc.step else None
                ]
            return target[_eval(slc)]
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            if isinstance(node.op, ast.Not):
                return not operand
            raise ValueError("Непідтримуваний унарний оператор")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.Pow):
                if _is_number(right) and abs(right) > 1000:
                    raise ValueError("Надто великий показник степеня")
                return left ** right
            raise ValueError("Непідтримуваний бінарний оператор")
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                val: Any = True
                for v in node.values:
                    val = _eval(v)
                    if not val:
                        return val
                return val
            if isinstance(node.op, ast.Or):
                val = False
                for v in node.values:
                    val = _eval(v)
                    if val:
                        return val
                return val
        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comp in zip(node.ops, node.comparators):
                right = _eval(comp)
                ok = False
                if isinstance(op, ast.Eq):
                    ok = left == right
                elif isinstance(op, ast.NotEq):
                    ok = left != right
                elif isinstance(op, ast.Lt):
                    ok = left < right
                elif isinstance(op, ast.LtE):
                    ok = left <= right
                elif isinstance(op, ast.Gt):
                    ok = left > right
                elif isinstance(op, ast.GtE):
                    ok = left >= right
                else:
                    raise ValueError("Непідтримуваний оператор порівняння")
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if _eval(node.test) else _eval(node.orelse)
        if isinstance(node, ast.JoinedStr):
            return "".join(str(_eval(v)) for v in node.values)
        if isinstance(node, ast.FormattedValue):
            val = _eval(node.value)
            spec = "" if node.format_spec is None else str(_eval(node.format_spec))
            if not _SAFE_FORMAT_RE.match(spec):
                raise ValueError(f"Небезпечний формат специфікатора: {spec!r}")
            for num in re.findall(r"\d+", spec):
                if int(num) > 50:
                    raise ValueError("Ширина формату перевищує 50")
            return format(val, spec)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                raise ValueError("Виклик цієї функції не дозволено")
            fn = _SAFE_FUNCS[node.func.id]
            call_args = [_eval(a) for a in node.args]
            return fn(*call_args)
        raise ValueError(f"Заборонена конструкція у виразі: {type(node).__name__}")

    return _eval(tree)


# ---------------------------------------------------------------------------
# Стартові користувацькі функції (deffunction) — домен KRATOS
# ---------------------------------------------------------------------------


def avg_latency(lat1: float, lat2: float) -> float:
    """Середня затримка двох моделей (аналог seredniyPeretin)."""
    return (lat1 + lat2) / 2


def avg_latency_flex(lat1: float, lat2: float, *extra: float) -> float:
    """Середня затримка для 2 або 3 значень (аналог seredniyPeretin3 з $?rest)."""
    if len(extra) > 0:
        return (lat1 + lat2 + extra[0]) / 3
    return (lat1 + lat2) / 2


def latency_spread(lat1: float, lat2: float, *extra: float) -> float:
    """Розмах затримок (max - min) для довільної кількості необов'язкових аргументів."""
    values = [lat1, lat2, *extra]
    return max(values) - min(values)


# ---------------------------------------------------------------------------
# Реєстр deffunction + ppdeffunction
# ---------------------------------------------------------------------------


@dataclass
class DeffunctionEntry:
    name: str
    params: List[str]
    rest_param: Optional[str] = None
    description: str = ""
    source: str = ""
    clips_source: str = ""
    callable_fn: Optional[Callable[..., Any]] = None
    expr: Optional[str] = None
    example_args: List[Any] = field(default_factory=list)
    is_builtin: bool = False

    def signature(self) -> str:
        parts = list(self.params)
        if self.rest_param:
            parts.append(f"*{self.rest_param}")
        return f"{self.name}({', '.join(parts)})"

    def clips_signature(self) -> str:
        parts = [f"?{p}" for p in self.params]
        if self.rest_param:
            parts.append(f"$?{self.rest_param}")
        return f"(deffunction {self.name} ({' '.join(parts)}) ...)"

    def pp(self) -> str:
        """Аналог ppdeffunction: inspect.getsource з безпечним fallback."""
        if self.callable_fn is not None:
            try:
                return inspect.getsource(self.callable_fn).rstrip()
            except (OSError, TypeError):
                pass
        if self.source:
            return self.source
        sig = self.signature()
        return f"def {sig}:\n    return {self.expr}"

    def call(self, args: List[Any]) -> Any:
        min_req = len(self.params)
        if len(args) < min_req:
            raise ValueError(f"{self.name}: потрібно мінімум {min_req} аргумент(ів), отримано {len(args)}")
        if self.rest_param is None and len(args) > min_req:
            raise ValueError(f"{self.name}: очікується рівно {min_req} аргумент(ів), отримано {len(args)}")
        if self.callable_fn is not None:
            return self.callable_fn(*args)
        env: Dict[str, Any] = {}
        for i, p in enumerate(self.params):
            env[p] = args[i]
        if self.rest_param:
            env[self.rest_param] = list(args[min_req:])
        return safe_eval(self.expr or "", env)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "params": self.params,
            "rest_param": self.rest_param,
            "signature": self.signature(),
            "clips_signature": self.clips_signature(),
            "description": self.description,
            "example_args": self.example_args,
            "is_builtin": self.is_builtin,
        }


# ---------------------------------------------------------------------------
# Родові функції (defgeneric / defmethod / undefmethod / undefgeneric)
# ---------------------------------------------------------------------------


@dataclass
class GenericMethod:
    index: int
    param_names: List[str]
    param_types: List[str]
    query_expr: Optional[str] = None
    query_fn: Optional[Callable[..., bool]] = None
    body_fn: Optional[Callable[..., Any]] = None
    body_expr: Optional[str] = None
    description: str = ""
    clips_source: str = ""

    def signature(self) -> str:
        items = [f"{n}: {t}" for n, t in zip(self.param_names, self.param_types)]
        q = f" | query: {self.query_expr}" if self.query_expr else ""
        return f"({', '.join(items)}){q}"

    def check(self, args: List[Any]) -> Tuple[bool, str]:
        if len(args) != len(self.param_types):
            return False, f"арність не збіглася (очікується {len(self.param_types)}, отримано {len(args)})"
        for i, (val, tname) in enumerate(zip(args, self.param_types)):
            checker = TYPE_CHECKERS.get(tname.upper())
            if checker is None:
                return False, f"невідомий тип {tname}"
            if not checker(val):
                return False, f"arg[{i}]={val!r} не відповідає типу {tname.upper()}"
        if self.query_fn is not None or self.query_expr:
            env = dict(zip(self.param_names, args))
            try:
                ok = bool(self.query_fn(**env)) if self.query_fn is not None else bool(safe_eval(self.query_expr or "True", env))
            except Exception as exc:
                return False, f"помилка query ({self.query_expr}): {exc}"
            if not ok:
                return False, f"query '{self.query_expr}' повернув False"
        return True, "збіглося (типи та query-обмеження виконані)"

    def invoke(self, args: List[Any]) -> Any:
        env = dict(zip(self.param_names, args))
        if self.body_fn is not None:
            return self.body_fn(**env)
        return safe_eval(self.body_expr or "", env)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "param_names": self.param_names,
            "param_types": self.param_types,
            "query_expr": self.query_expr,
            "body_expr": self.body_expr,
            "signature": self.signature(),
            "description": self.description,
            "clips_source": self.clips_source,
        }


@dataclass
class GenericFunction:
    name: str
    description: str = ""
    methods: List[GenericMethod] = field(default_factory=list)

    def _sort(self) -> None:
        self.methods.sort(key=lambda m: m.index)

    def add_method(self, method: GenericMethod, replace: bool = False) -> GenericMethod:
        existing_indices = {m.index for m in self.methods}
        if method.index in existing_indices:
            if replace:
                self.methods = [m for m in self.methods if m.index != method.index]
            else:
                for m in self.methods:
                    if m.index >= method.index:
                        m.index += 1
        self.methods.append(method)
        self._sort()
        return method

    def next_index(self) -> int:
        return max((m.index for m in self.methods), default=0) + 1

    def remove_method(self, index: int) -> bool:
        before = len(self.methods)
        self.methods = [m for m in self.methods if m.index != index]
        return len(self.methods) < before

    def call(self, args: List[Any]) -> Dict[str, Any]:
        self._sort()
        trace: List[Dict[str, Any]] = []
        for m in self.methods:
            matched, reason = m.check(args)
            trace.append(
                {
                    "index": m.index,
                    "signature": m.signature(),
                    "query": m.query_expr,
                    "matched": matched,
                    "reason": reason,
                }
            )
            if matched:
                result = m.invoke(args)
                return {
                    "ok": True,
                    "kind": "generic",
                    "name": self.name,
                    "args": args,
                    "result": result,
                    "matched_index": m.index,
                    "matched_signature": m.signature(),
                    "matched_query": m.query_expr,
                    "trace": trace,
                }
        return {
            "ok": False,
            "kind": "generic",
            "name": self.name,
            "args": args,
            "error": f"No applicable method for generic '{self.name}' with args {args!r}",
            "trace": trace,
        }

    def pp(self) -> str:
        lines = [f"(defgeneric {self.name} ; {self.description})"]
        for m in self.methods:
            clips = m.clips_source or f"(defmethod {self.name} {m.index} {m.signature()})"
            lines.append(f"  ; index {m.index}: {m.description}\n  {clips}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "method_count": len(self.methods),
            "methods": [m.to_dict() for m in self.methods],
        }


# ---------------------------------------------------------------------------
# Менеджер підсистеми ЛР № 6
# ---------------------------------------------------------------------------


class ESFunctionsStore:
    def __init__(self) -> None:
        self.deffunctions: Dict[str, DeffunctionEntry] = {}
        self.generics: Dict[str, GenericFunction] = {}
        self.reset()

    def reset(self) -> None:
        self.deffunctions = {
            "avg_latency": DeffunctionEntry(
                name="avg_latency",
                params=["lat1", "lat2"],
                description="Середня затримка двох моделей (аналог seredniyPeretin)",
                clips_source="(deffunction seredniyPeretin (?a ?b) (/ (+ ?a ?b) 2))",
                callable_fn=avg_latency,
                example_args=[1.5, 2.5],
                is_builtin=True,
            ),
            "avg_latency_flex": DeffunctionEntry(
                name="avg_latency_flex",
                params=["lat1", "lat2"],
                rest_param="extra",
                description="2 або 3 аргументи через *extra / len(extra) / extra[0] (аналог seredniyPeretin3)",
                clips_source="(deffunction seredniyPeretin3 (?a ?b $?c)\n  (if (> (length$ ?c) 0) then (/ (+ ?a ?b (nth$ 1 ?c)) 3) else (/ (+ ?a ?b) 2)))",
                callable_fn=avg_latency_flex,
                example_args=[1.5, 2.5, 4],
                is_builtin=True,
            ),
            "latency_spread": DeffunctionEntry(
                name="latency_spread",
                params=["lat1", "lat2"],
                rest_param="extra",
                description="Розмах затримок (max - min) для 2+ значень",
                clips_source="(deffunction latencySpread (?a ?b $?rest) (- (max ?a ?b (expand$ ?rest)) (min ?a ?b (expand$ ?rest))))",
                callable_fn=latency_spread,
                example_args=[1.5, 4.2, 2.0, 6.8],
                is_builtin=True,
            ),
        }

        show_range = GenericFunction(
            name="show_latency_range",
            description="Форматування діапазону затримок моделі (аналог 4 методів showPeretin; рівні значення ловить hi >= lo)",
        )
        show_range.add_method(
            GenericMethod(
                index=1,
                param_names=["model_name", "lo", "hi"],
                param_types=["STRING", "NUMBER", "NUMBER"],
                query_expr="hi > lo",
                query_fn=lambda model_name, lo, hi: hi > lo,
                body_fn=lambda model_name, lo, hi: f"{model_name}: {lo} to {hi} ms",
                description="Назва моделі + впорядкований діапазон (lo менше hi)",
                clips_source='(defmethod show_latency_range ((?model STRING) (?lo NUMBER) (?hi NUMBER (> ?hi ?lo)))\n  (str-cat ?model ": " ?lo " to " ?hi " ms"))',
            )
        )
        show_range.add_method(
            GenericMethod(
                index=2,
                param_names=["model_name", "hi", "lo"],
                param_types=["STRING", "NUMBER", "NUMBER"],
                query_expr="hi >= lo",
                query_fn=lambda model_name, hi, lo: hi >= lo,
                body_fn=lambda model_name, hi, lo: f"{model_name}: {lo} to {hi} ms",
                description="Назва моделі + зворотний порядок (або рівні межі)",
                clips_source='(defmethod show_latency_range ((?model STRING) (?hi NUMBER) (?lo NUMBER (>= ?hi ?lo)))\n  (str-cat ?model ": " ?lo " to " ?hi " ms"))',
            )
        )
        show_range.add_method(
            GenericMethod(
                index=3,
                param_names=["lo", "hi"],
                param_types=["NUMBER", "NUMBER"],
                query_expr="hi > lo",
                query_fn=lambda lo, hi: hi > lo,
                body_fn=lambda lo, hi: f"<UNKNOWN>: {lo} to {hi} ms",
                description="Без назви моделі + впорядкований діапазон",
                clips_source='(defmethod show_latency_range ((?lo NUMBER) (?hi NUMBER (> ?hi ?lo)))\n  (str-cat "<UNKNOWN>: " ?lo " to " ?hi " ms"))',
            )
        )
        show_range.add_method(
            GenericMethod(
                index=4,
                param_names=["hi", "lo"],
                param_types=["NUMBER", "NUMBER"],
                query_expr="hi >= lo",
                query_fn=lambda hi, lo: hi >= lo,
                body_fn=lambda hi, lo: f"<UNKNOWN>: {lo} to {hi} ms",
                description="Без назви моделі + зворотний порядок (або рівні межі)",
                clips_source='(defmethod show_latency_range ((?hi NUMBER) (?lo NUMBER (>= ?hi ?lo)))\n  (str-cat "<UNKNOWN>: " ?lo " to " ?hi " ms"))',
            )
        )

        self.generics = {"show_latency_range": show_range}


store = ESFunctionsStore()


# ---------------------------------------------------------------------------
# Pydantic-схеми та FastAPI Router
# ---------------------------------------------------------------------------


class DeffunctionCreate(BaseModel):
    name: str
    params: List[str] = Field(default_factory=list)
    rest_param: Optional[str] = None
    expr: str
    description: str = ""
    example_args: List[Any] = Field(default_factory=list)


class GenericCreate(BaseModel):
    name: str
    description: str = ""


class MethodCreate(BaseModel):
    generic_name: str
    index: Optional[int] = None
    replace: bool = False
    param_names: List[str]
    param_types: List[str]
    query_expr: Optional[str] = None
    body_expr: str
    description: str = ""


class CallRequest(BaseModel):
    kind: str  # "deffunction" | "generic" | "library"
    name: str
    args: List[Any] = Field(default_factory=list)


_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

router = APIRouter(prefix="/api/es-functions", tags=["ES Functions (Lab 6)"])


@router.get("")
def list_all() -> Dict[str, Any]:
    return {
        "deffunctions": [f.to_dict() for f in store.deffunctions.values()],
        "generics": [g.to_dict() for g in store.generics.values()],
        "library": [
            {
                "name": e.name,
                "clips_name": e.clips_name,
                "category": e.category,
                "signature": e.signature,
                "description": e.description,
                "example_args": e.example_args,
            }
            for e in LIBRARY_ENTRIES
        ],
        "types": list(TYPE_CHECKERS.keys()),
    }


@router.get("/pp/{kind}/{name}")
def pretty_print(kind: str, name: str) -> JSONResponse:
    if kind == "deffunction":
        fn = store.deffunctions.get(name)
        if not fn:
            return JSONResponse(status_code=404, content={"error": f"Функцію '{name}' не знайдено"})
        return JSONResponse(
            content={
                "kind": kind,
                "name": name,
                "python_source": fn.pp(),
                "clips_source": fn.clips_source or fn.clips_signature(),
            }
        )
    if kind == "generic":
        gf = store.generics.get(name)
        if not gf:
            return JSONResponse(status_code=404, content={"error": f"Родову функцію '{name}' не знайдено"})
        return JSONResponse(content={"kind": kind, "name": name, "clips_source": gf.pp(), "methods": [m.to_dict() for m in gf.methods]})
    return JSONResponse(status_code=400, content={"error": "kind має бути 'deffunction' або 'generic'"})


@router.post("/deffunction")
def upsert_deffunction(payload: DeffunctionCreate) -> JSONResponse:
    name = payload.name.strip()
    if not _IDENT_RE.match(name):
        return JSONResponse(status_code=400, content={"error": "Некоректна назва функції"})
    for p in payload.params:
        if not _IDENT_RE.match(p):
            return JSONResponse(status_code=400, content={"error": f"Некоректний параметр: {p}"})
    rest = payload.rest_param.strip() if payload.rest_param else None
    if rest and not _IDENT_RE.match(rest):
        return JSONResponse(status_code=400, content={"error": f"Некоректний rest-параметр: {rest}"})
    try:
        ast.parse(payload.expr.strip(), mode="eval")
    except SyntaxError as exc:
        return JSONResponse(status_code=400, content={"error": f"Синтаксична помилка у виразі: {exc.msg}"})

    params_sig = list(payload.params) + ([f"*{rest}"] if rest else [])
    src = f"def {name}({', '.join(params_sig)}):\n    return {payload.expr.strip()}"
    clips_params = [f"?{p}" for p in payload.params] + ([f"$?{rest}"] if rest else [])
    entry = DeffunctionEntry(
        name=name,
        params=payload.params,
        rest_param=rest or None,
        description=payload.description.strip() or "Користувацька функція",
        source=src,
        clips_source=f"(deffunction {name} ({' '.join(clips_params)}) ; {payload.expr.strip()})",
        expr=payload.expr.strip(),
        example_args=payload.example_args,
        is_builtin=False,
    )
    store.deffunctions[name] = entry
    return JSONResponse(status_code=201, content={"ok": True, "deffunction": entry.to_dict()})


@router.delete("/deffunction/{name}")
def delete_deffunction(name: str) -> JSONResponse:
    if name not in store.deffunctions:
        return JSONResponse(status_code=404, content={"error": f"Функцію '{name}' не знайдено"})
    del store.deffunctions[name]
    return JSONResponse(content={"ok": True, "deleted": name})


@router.post("/generic")
def create_generic(payload: GenericCreate) -> JSONResponse:
    name = payload.name.strip()
    if not _IDENT_RE.match(name):
        return JSONResponse(status_code=400, content={"error": "Некоректна назва родової функції"})
    if name in store.generics:
        return JSONResponse(status_code=409, content={"error": f"Родова функція '{name}' вже існує"})
    gf = GenericFunction(name=name, description=payload.description.strip())
    store.generics[name] = gf
    return JSONResponse(status_code=201, content={"ok": True, "generic": gf.to_dict()})


@router.delete("/generic/{name}")
def undefgeneric(name: str) -> JSONResponse:
    """Аналог undefgeneric: каскадно видаляє родову функцію і всі її методи."""
    gf = store.generics.pop(name, None)
    if gf is None:
        return JSONResponse(status_code=404, content={"error": f"Родову функцію '{name}' не знайдено"})
    return JSONResponse(content={"ok": True, "deleted_generic": name, "removed_methods": len(gf.methods)})


@router.post("/method")
def add_method(payload: MethodCreate) -> JSONResponse:
    gf = store.generics.get(payload.generic_name)
    if gf is None and not _IDENT_RE.match(payload.generic_name):
        return JSONResponse(status_code=400, content={"error": "Некоректна назва родової функції"})

    if len(payload.param_names) != len(payload.param_types):
        return JSONResponse(status_code=400, content={"error": "Кількість імен і типів параметрів не збігається"})
    for n in payload.param_names:
        if not _IDENT_RE.match(n):
            return JSONResponse(status_code=400, content={"error": f"Некоректне ім'я параметра: {n}"})
    types_upper = [t.upper() for t in payload.param_types]
    for t in types_upper:
        if t not in TYPE_CHECKERS:
            return JSONResponse(status_code=400, content={"error": f"Невідомий тип: {t}"})

    try:
        ast.parse(payload.body_expr.strip(), mode="eval")
        if payload.query_expr and payload.query_expr.strip():
            ast.parse(payload.query_expr.strip(), mode="eval")
    except SyntaxError as exc:
        return JSONResponse(status_code=400, content={"error": f"Синтаксична помилка: {exc.msg}"})

    if gf is None:
        gf = GenericFunction(name=payload.generic_name, description="Створено автоматично з defmethod")
        store.generics[payload.generic_name] = gf

    idx = payload.index if (payload.index is not None and payload.index >= 1) else gf.next_index()
    q_expr = payload.query_expr.strip() if (payload.query_expr and payload.query_expr.strip()) else None
    method = GenericMethod(
        index=idx,
        param_names=payload.param_names,
        param_types=types_upper,
        query_expr=q_expr,
        body_expr=payload.body_expr.strip(),
        description=payload.description.strip(),
    )
    gf.add_method(method, replace=payload.replace)
    return JSONResponse(status_code=201, content={"ok": True, "generic": gf.to_dict(), "added_index": idx})


@router.delete("/generic/{name}/method/{index}")
def undefmethod(name: str, index: int) -> JSONResponse:
    gf = store.generics.get(name)
    if gf is None:
        return JSONResponse(status_code=404, content={"error": f"Родову функцію '{name}' не знайдено"})
    if not gf.remove_method(index):
        return JSONResponse(status_code=404, content={"error": f"Метод #{index} у '{name}' не знайдено"})
    return JSONResponse(content={"ok": True, "generic": gf.to_dict(), "removed_index": index})


@router.post("/call")
def call_function(payload: CallRequest) -> JSONResponse:
    try:
        if payload.kind == "deffunction":
            fn = store.deffunctions.get(payload.name)
            if not fn:
                return JSONResponse(status_code=404, content={"ok": False, "error": f"deffunction '{payload.name}' не знайдено"})
            result = fn.call(payload.args)
            return JSONResponse(
                content={"ok": True, "kind": "deffunction", "name": payload.name, "args": payload.args, "result": result}
            )
        if payload.kind == "generic":
            gf = store.generics.get(payload.name)
            if not gf:
                return JSONResponse(status_code=404, content={"ok": False, "error": f"defgeneric '{payload.name}' не знайдено"})
            res = gf.call(payload.args)
            return JSONResponse(status_code=200 if res["ok"] else 400, content=res)
        if payload.kind == "library":
            entry = LIBRARY_MAP.get(payload.name)
            if not entry:
                return JSONResponse(status_code=404, content={"ok": False, "error": f"Функцію бібліотеки '{payload.name}' не знайдено"})
            result = entry.func(*payload.args)
            return JSONResponse(
                content={
                    "ok": True,
                    "kind": "library",
                    "name": entry.clips_name,
                    "args": payload.args,
                    "result": result,
                }
            )
        return JSONResponse(status_code=400, content={"ok": False, "error": "kind має бути 'deffunction', 'generic' або 'library'"})
    except Exception as exc:
        return JSONResponse(status_code=400, content={"ok": False, "error": str(exc)})


@router.get("/library")
def search_library(
    q: str = Query(default=""),
    category: str = Query(default=""),
) -> Dict[str, Any]:
    ql = q.strip().lower()
    cat = category.strip().lower()
    items = []
    for e in LIBRARY_ENTRIES:
        if cat and e.category != cat:
            continue
        if ql and ql not in e.name.lower() and ql not in e.clips_name.lower() and ql not in e.description.lower():
            continue
        items.append(
            {
                "name": e.name,
                "clips_name": e.clips_name,
                "category": e.category,
                "signature": e.signature,
                "description": e.description,
                "example_args": e.example_args,
            }
        )
    return {"items": items, "count": len(items)}


@router.post("/reset")
def reset_store() -> Dict[str, Any]:
    store.reset()
    return {"ok": True, "message": "Стартові функції та родові методи ЛР № 6 відновлено"}