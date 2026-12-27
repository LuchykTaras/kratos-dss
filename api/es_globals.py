"""
Ізольований модуль керування процесом висновку та пам'яттю станів KRATOS
на основі глобальних змінних Python (аналог defglobal ?*...* у CLIPS).
Не змінює і не перевизначає наявні маршрути, факти або правила KRATOS.
"""

import random
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/es-globals", tags=["ES Globals & State Memory"])

# ---------------------------------------------------------------------------
# 1. КОНСТАНТИ ОБМЕЖЕНЬ ТА ЗНАЧЕННЯ ЗА ЗАМОВЧУВАННЯМ (defglobal defaults)
# ---------------------------------------------------------------------------

ALLOWED_STRATEGIES = {
    "depth",
    "breadth",
    "simplicity",
    "complexity",
    "lex",
    "mea",
    "random",
}
ALLOWED_DIRECTIONS = {"forward", "backward", "cyclic"}
ALLOWED_EXPLANATION_MODES = {"expert", "user"}

_DEFAULTS: Dict[str, Any] = {
    "?*conflict_strategy*": "lex",
    "?*inference_direction*": "forward",
    "?*explanation_mode*": "user",
    "?*cf_threshold*": 0.60,
    "?*max_inference_cycles*": 50,
    "?*auto_trace_states*": True,
}

# ---------------------------------------------------------------------------
# 2. ГЛОБАЛЬНІ ЗМІННІ ОБОЛОНКИ ЕС (семантика CLIPS defglobal)
# ---------------------------------------------------------------------------

# Конфігураційні глобальні змінні (мета-знання керування пошуком розв'язку)
_ES_CONFLICT_STRATEGY: str = _DEFAULTS["?*conflict_strategy*"]
_ES_INFERENCE_DIRECTION: str = _DEFAULTS["?*inference_direction*"]
_ES_EXPLANATION_MODE: str = _DEFAULTS["?*explanation_mode*"]
_ES_CF_THRESHOLD: float = _DEFAULTS["?*cf_threshold*"]
_ES_MAX_INFERENCE_CYCLES: int = _DEFAULTS["?*max_inference_cycles*"]
_ES_AUTO_TRACE_STATES: bool = _DEFAULTS["?*auto_trace_states*"]

# Глобальні змінні «Пам'яті станів» інтерпретатора (не скидаються за замовчуванням)
_ES_INFERENCE_CYCLE_COUNT: int = 0
_ES_TOTAL_CONFLICTS_RESOLVED: int = 0
_ES_LAST_STRATEGY_USED: str = "lex"
_ES_STATE_MEMORY: List[Dict[str, Any]] = []

_GLOBAL_META: Dict[str, Dict[str, Any]] = {
    "?*conflict_strategy*": {
        "type": "symbol",
        "editable": True,
        "allowed": sorted(ALLOWED_STRATEGIES),
        "description": "Стратегія вирішення конфліктів правил (після salience)",
    },
    "?*inference_direction*": {
        "type": "symbol",
        "editable": True,
        "allowed": sorted(ALLOWED_DIRECTIONS),
        "description": "Стратегія напрямку висновку: прямий, зворотний, циклічний",
    },
    "?*explanation_mode*": {
        "type": "symbol",
        "editable": True,
        "allowed": sorted(ALLOWED_EXPLANATION_MODES),
        "description": "Словник пояснень: термінологія експерта або проста мова користувача",
    },
    "?*cf_threshold*": {
        "type": "float",
        "editable": True,
        "range": [0.0, 1.0],
        "description": "Мінімальний коефіцієнт впевненості (MYCIN-подібний CF-фільтр)",
    },
    "?*max_inference_cycles*": {
        "type": "integer",
        "editable": True,
        "range": [1, 1000],
        "description": "Ліміт циклів інтерпретатора у пам'яті станів (захист від зациклення)",
    },
    "?*auto_trace_states*": {
        "type": "boolean",
        "editable": True,
        "description": "Автоматично записувати знімки кроків у пам'ять станів",
    },
    "?*inference_cycle_count*": {
        "type": "integer",
        "editable": False,
        "description": "Лічильник виконаних циклів (Пам'ять станів, read-only)",
    },
    "?*total_conflicts_resolved*": {
        "type": "integer",
        "editable": False,
        "description": "Загальна кількість вирішених конфліктів правил (read-only)",
    },
    "?*last_strategy_used*": {
        "type": "symbol",
        "editable": False,
        "description": "Остання стратегія, за якою було обрано правило (read-only)",
    },
}

# Тестова конфліктна множина за замовчуванням для демонстрації кожної стратегії
DEFAULT_SAMPLE_AGENDA: List[Dict[str, Any]] = [
    {
        "rule_name": "LowLatencyPriority",
        "salience": 0,
        "specificity": 2,
        "fact_ids": [1, 12],
        "activation_order": 1,
        "cf": 0.92,
        "is_goal_rule": False,
        "description": "Пріоритет легкої моделі за SLA і новим кандидатом f-12",
    },
    {
        "rule_name": "ThermalSafetyFallback",
        "salience": 0,
        "specificity": 4,
        "fact_ids": [9, 5],
        "activation_order": 2,
        "cf": 0.85,
        "is_goal_rule": False,
        "description": "Складене правило захисту за температурою та пам'яттю",
    },
    {
        "rule_name": "QuantizationGoalCheck",
        "salience": 0,
        "specificity": 1,
        "fact_ids": [3],
        "activation_order": 3,
        "cf": 0.78,
        "is_goal_rule": True,
        "description": "Цільове правило перевірки INT8-сумісності",
    },
    {
        "rule_name": "ExperimentalViTFusion",
        "salience": 0,
        "specificity": 3,
        "fact_ids": [11, 2, 1],
        "activation_order": 4,
        "cf": 0.45,
        "is_goal_rule": False,
        "description": "Експериментальна гіпотеза з низьким коефіцієнтом впевненості",
    },
]


# ---------------------------------------------------------------------------
# 3. PYDANTIC-СХЕМИ ЗАПИТІВ
# ---------------------------------------------------------------------------


class SetGlobalRequest(BaseModel):
    name: str = Field(..., description="Ім'я глобальної змінної, наприклад ?*conflict_strategy*")
    value: Any = Field(..., description="Нове значення глобальної змінної")


class AgendaRule(BaseModel):
    rule_name: str
    salience: int = 0
    specificity: int = Field(default=1, ge=1)
    fact_ids: List[int] = Field(default_factory=list)
    activation_order: int = Field(default=1, ge=1)
    cf: float = Field(default=1.0, ge=0.0, le=1.0)
    is_goal_rule: bool = False
    description: str = ""


class ResolveConflictRequest(BaseModel):
    agenda: List[AgendaRule] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. ВНУТРІШНЯ ЛОГІКА (РОБОТА ЧЕРЕЗ КЛЮЧОВЕ СЛОВО global)
# ---------------------------------------------------------------------------


def _normalize_global_name(name: str) -> str:
    clean = name.strip()
    if not (clean.startswith("?*") and clean.endswith("*")):
        clean = f"?*{clean}*"
    return clean


def _snapshot_globals() -> Dict[str, Any]:
    return {
        "?*conflict_strategy*": _ES_CONFLICT_STRATEGY,
        "?*inference_direction*": _ES_INFERENCE_DIRECTION,
        "?*explanation_mode*": _ES_EXPLANATION_MODE,
        "?*cf_threshold*": _ES_CF_THRESHOLD,
        "?*max_inference_cycles*": _ES_MAX_INFERENCE_CYCLES,
        "?*auto_trace_states*": _ES_AUTO_TRACE_STATES,
        "?*inference_cycle_count*": _ES_INFERENCE_CYCLE_COUNT,
        "?*total_conflicts_resolved*": _ES_TOTAL_CONFLICTS_RESOLVED,
        "?*last_strategy_used*": _ES_LAST_STRATEGY_USED,
    }


def _set_global_value(name: str, value: Any) -> Dict[str, Any]:
    global _ES_CONFLICT_STRATEGY
    global _ES_INFERENCE_DIRECTION
    global _ES_EXPLANATION_MODE
    global _ES_CF_THRESHOLD
    global _ES_MAX_INFERENCE_CYCLES
    global _ES_AUTO_TRACE_STATES

    key = _normalize_global_name(name)
    if key not in _GLOBAL_META:
        raise ValueError(f"Невідома глобальна змінна: {key}")
    if not _GLOBAL_META[key]["editable"]:
        raise ValueError(f"Змінна {key} оновлюється автоматично (лише для читання)")

    if key == "?*conflict_strategy*":
        val = str(value).strip().lower()
        if val not in ALLOWED_STRATEGIES:
            raise ValueError(f"Допустимі стратегії: {sorted(ALLOWED_STRATEGIES)}")
        _ES_CONFLICT_STRATEGY = val
    elif key == "?*inference_direction*":
        val = str(value).strip().lower()
        if val not in ALLOWED_DIRECTIONS:
            raise ValueError(f"Допустимі напрямки: {sorted(ALLOWED_DIRECTIONS)}")
        _ES_INFERENCE_DIRECTION = val
    elif key == "?*explanation_mode*":
        val = str(value).strip().lower()
        if val not in ALLOWED_EXPLANATION_MODES:
            raise ValueError(f"Допустимі режими пояснень: {sorted(ALLOWED_EXPLANATION_MODES)}")
        _ES_EXPLANATION_MODE = val
    elif key == "?*cf_threshold*":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("?*cf_threshold* має бути числом від 0.0 до 1.0")
        fval = round(float(value), 4)
        if not (0.0 <= fval <= 1.0):
            raise ValueError("?*cf_threshold* має бути в діапазоні [0.0; 1.0]")
        _ES_CF_THRESHOLD = fval
    elif key == "?*max_inference_cycles*":
        if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 1000):
            raise ValueError("?*max_inference_cycles* має бути цілим числом [1; 1000]")
        _ES_MAX_INFERENCE_CYCLES = value
    elif key == "?*auto_trace_states*":
        if not isinstance(value, bool):
            raise ValueError("?*auto_trace_states* має бути логічним значенням (true/false)")
        _ES_AUTO_TRACE_STATES = value

    return _snapshot_globals()


def _format_explanation(
    winner: AgendaRule,
    effective_direction: str,
    rejected_count: int,
) -> str:
    if _ES_EXPLANATION_MODE == "expert":
        return (
            f"defglobal ?*conflict_strategy*={_ES_CONFLICT_STRATEGY}, "
            f"?*inference_direction*={_ES_INFERENCE_DIRECTION} (phase={effective_direction}), "
            f"?*cf_threshold*={_ES_CF_THRESHOLD:.2f} -> обрано '{winner.rule_name}' "
            f"(salience={winner.salience}, spec={winner.specificity}, "
            f"facts={winner.fact_ids}, order={winner.activation_order}, CF={winner.cf:.2f}; "
            f"відсіяно за CF: {rejected_count})."
        )
    return (
        f"Система обрала правило «{winner.rule_name}» "
        f"(рівень упевненості {round(winner.cf * 100)}%). "
        f"Пріоритет визначила активна стратегія «{_ES_CONFLICT_STRATEGY}» "
        f"у режимі «{effective_direction}». "
        f"Відсіяно менш упевнених варіантів: {rejected_count}."
    )


def _select_by_strategy(candidates: List[AgendaRule], strategy: str) -> AgendaRule:
    top_salience = max(r.salience for r in candidates)
    pool = [r for r in candidates if r.salience == top_salience]

    if strategy == "depth":
        return max(pool, key=lambda r: (r.activation_order, r.specificity))
    if strategy == "breadth":
        return min(pool, key=lambda r: (r.activation_order, -r.specificity))
    if strategy == "simplicity":
        return min(pool, key=lambda r: (r.specificity, r.activation_order))
    if strategy == "complexity":
        return max(pool, key=lambda r: (r.specificity, r.activation_order))
    if strategy == "lex":
        return max(
            pool,
            key=lambda r: (tuple(sorted(r.fact_ids, reverse=True)), r.specificity),
        )
    if strategy == "mea":
        return max(
            pool,
            key=lambda r: (
                r.fact_ids[0] if r.fact_ids else -1,
                tuple(sorted(r.fact_ids, reverse=True)),
                r.specificity,
            ),
        )
    if strategy == "random":
        return random.choice(pool)
    return pool[0]


# ---------------------------------------------------------------------------
# 5. API-МАРШРУТИ
# ---------------------------------------------------------------------------


@router.get("")
def get_es_globals() -> Dict[str, Any]:
    """Повертає всі глобальні змінні оболонки, їх опис і пам'ять станів."""
    return {
        "globals": _snapshot_globals(),
        "metadata": _GLOBAL_META,
        "state_memory": _ES_STATE_MEMORY,
        "default_sample_agenda": DEFAULT_SAMPLE_AGENDA,
    }


@router.post("/set")
def update_es_global(payload: SetGlobalRequest) -> Dict[str, Any]:
    """Оновлює одну глобальну змінну (аналог bind у CLIPS)."""
    try:
        updated = _set_global_value(payload.name, payload.value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "updated",
        "globals": updated,
        "state_memory_size": len(_ES_STATE_MEMORY),
    }


@router.post("/resolve")
def resolve_conflict_set(payload: ResolveConflictRequest) -> Dict[str, Any]:
    """
    Виконує один цикл керування конфліктною множиною згідно з глобальними
    змінними (стратегія, напрямок, поріг CF) та записує результат у пам'ять станів.
    """
    global _ES_INFERENCE_CYCLE_COUNT
    global _ES_TOTAL_CONFLICTS_RESOLVED
    global _ES_LAST_STRATEGY_USED
    global _ES_STATE_MEMORY

    if _ES_INFERENCE_CYCLE_COUNT >= _ES_MAX_INFERENCE_CYCLES:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Досягнуто глобальний ліміт циклів "
                f"?*max_inference_cycles* = {_ES_MAX_INFERENCE_CYCLES}. "
                f"Збільште ліміт або очистьте пам'ять станів."
            ),
        )

    agenda = payload.agenda or [AgendaRule(**item) for item in DEFAULT_SAMPLE_AGENDA]
    eligible = [r for r in agenda if r.cf >= _ES_CF_THRESHOLD]
    rejected = [r for r in agenda if r.cf < _ES_CF_THRESHOLD]

    if not eligible:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Жодне правило не пройшло глобальний поріг упевненості "
                f"?*cf_threshold* = {_ES_CF_THRESHOLD:.2f}."
            ),
        )

    if _ES_INFERENCE_DIRECTION == "cyclic":
        effective_direction = (
            "forward" if _ES_INFERENCE_CYCLE_COUNT % 2 == 0 else "backward"
        )
    else:
        effective_direction = _ES_INFERENCE_DIRECTION

    pool = eligible
    if effective_direction == "backward":
        goal_rules = [r for r in eligible if r.is_goal_rule]
        if goal_rules:
            pool = goal_rules

    winner = _select_by_strategy(pool, _ES_CONFLICT_STRATEGY)

    _ES_INFERENCE_CYCLE_COUNT += 1
    _ES_LAST_STRATEGY_USED = _ES_CONFLICT_STRATEGY
    if len(pool) > 1:
        _ES_TOTAL_CONFLICTS_RESOLVED += 1

    explanation = _format_explanation(winner, effective_direction, len(rejected))

    record = {
        "cycle": _ES_INFERENCE_CYCLE_COUNT,
        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
        "strategy": _ES_CONFLICT_STRATEGY,
        "direction": effective_direction,
        "cf_threshold": _ES_CF_THRESHOLD,
        "selected_rule": winner.rule_name,
        "rejected_by_cf": [r.rule_name for r in rejected],
        "candidates_considered": [r.rule_name for r in pool],
        "explanation": explanation,
    }

    if _ES_AUTO_TRACE_STATES:
        _ES_STATE_MEMORY.append(record)
        if len(_ES_STATE_MEMORY) > 100:
            _ES_STATE_MEMORY = _ES_STATE_MEMORY[-100:]

    return {
        "status": "resolved",
        "selected_rule": winner.model_dump(),
        "rejected_by_cf": [r.model_dump() for r in rejected],
        "explanation": explanation,
        "globals": _snapshot_globals(),
        "latest_state": record,
        "state_memory": _ES_STATE_MEMORY,
    }


@router.post("/reset")
def reset_es_globals(include_state_memory: bool = False) -> Dict[str, Any]:
    """
    Скидає конфігураційні глобальні змінні до значень за замовчуванням.
    Пам'ять станів очищається лише якщо include_state_memory=True.
    """
    global _ES_CONFLICT_STRATEGY
    global _ES_INFERENCE_DIRECTION
    global _ES_EXPLANATION_MODE
    global _ES_CF_THRESHOLD
    global _ES_MAX_INFERENCE_CYCLES
    global _ES_AUTO_TRACE_STATES
    global _ES_INFERENCE_CYCLE_COUNT
    global _ES_TOTAL_CONFLICTS_RESOLVED
    global _ES_LAST_STRATEGY_USED
    global _ES_STATE_MEMORY

    _ES_CONFLICT_STRATEGY = _DEFAULTS["?*conflict_strategy*"]
    _ES_INFERENCE_DIRECTION = _DEFAULTS["?*inference_direction*"]
    _ES_EXPLANATION_MODE = _DEFAULTS["?*explanation_mode*"]
    _ES_CF_THRESHOLD = _DEFAULTS["?*cf_threshold*"]
    _ES_MAX_INFERENCE_CYCLES = _DEFAULTS["?*max_inference_cycles*"]
    _ES_AUTO_TRACE_STATES = _DEFAULTS["?*auto_trace_states*"]

    if include_state_memory:
        _ES_INFERENCE_CYCLE_COUNT = 0
        _ES_TOTAL_CONFLICTS_RESOLVED = 0
        _ES_LAST_STRATEGY_USED = "lex"
        _ES_STATE_MEMORY = []

    return {
        "status": "reset",
        "state_memory_cleared": include_state_memory,
        "globals": _snapshot_globals(),
        "state_memory": _ES_STATE_MEMORY,
    }