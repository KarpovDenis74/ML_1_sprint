"""Проверка формата карточки. Смысл текста не оценивается — только структура витрины."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


def count_sentences(text: str) -> int:
    """Число предложений в тексте. Точка внутри числа концом предложения не считается."""
    return len([s for s in re.split(r"[.!?]+(?!\d)", text) if s.strip()])


@dataclass(frozen=True)
class Issue:
    code: str
    message: str


def extract_json(text: str) -> dict:
    """Достаёт JSON-объект из ответа модели.

    Снимает ограждение ```json и игнорирует текст вокруг первого объекта.
    """
    parsed = assess_answer(text, None)
    if parsed.card is None:
        raise ValueError(parsed.error or "в ответе нет JSON-объекта")
    return parsed.card


@dataclass(frozen=True)
class ParsedAnswer:
    """Результат разбора одного ответа модели.

    clean — json.loads прошёл по всему content, без поиска скобки и без reasoning.
    reasons — почему ответ восстановлен: reasoning, fence, prefix, tail.
    """

    card: dict | None
    error: str | None
    clean: bool
    reasons: tuple[str, ...]
    text: str


def assess_answer(content: str | None, reasoning: str | None) -> ParsedAnswer:
    """Отделяет чистый JSON в content от восстановленного ответа.

    Пустой content и JSON в reasoning — восстановление, даже если сам JSON идеальный.
    Приставка, хвост и ограждение ``` тоже восстановление: витрина объект получает,
    а метрика чистоты — нет.
    """
    content_text = (content or "").strip()
    reasoning_text = (reasoning or "").strip()
    if content_text:
        return _assess_text(content_text, from_reasoning=False)
    if reasoning_text:
        parsed = _assess_text(reasoning_text, from_reasoning=True)
        reasons = tuple(dict.fromkeys(("reasoning",) + parsed.reasons))
        return ParsedAnswer(parsed.card, parsed.error, False, reasons, parsed.text)
    return ParsedAnswer(None, "в ответе нет JSON-объекта", False, (), "")


def _strip_fence(raw: str) -> tuple[str, bool]:
    if not raw.startswith("```"):
        return raw, False
    stripped = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip(), True


def _assess_text(text: str, *, from_reasoning: bool) -> ParsedAnswer:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
    else:
        if isinstance(value, dict):
            reasons = ("reasoning",) if from_reasoning else ()
            return ParsedAnswer(value, None, not from_reasoning, reasons, text)
        return ParsedAnswer(
            None,
            "JSON должен быть объектом, а не списком или строкой",
            False,
            ("reasoning",) if from_reasoning else (),
            text,
        )

    reasons: list[str] = ["reasoning"] if from_reasoning else []
    raw, fenced = _strip_fence(text)
    if fenced:
        reasons.append("fence")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        if start < 0:
            return ParsedAnswer(None, "в ответе нет JSON-объекта", False, tuple(reasons), text)
        if start > 0:
            reasons.append("prefix")
        try:
            value, end = json.JSONDecoder().raw_decode(raw[start:])
        except json.JSONDecodeError as exc:
            return ParsedAnswer(None, f"JSON не разбирается: {exc.msg}", False, tuple(reasons), text)
        if raw[start + end :].strip():
            reasons.append("tail")
    if not isinstance(value, dict):
        return ParsedAnswer(
            None,
            "JSON должен быть объектом, а не списком или строкой",
            False,
            tuple(reasons),
            text,
        )
    return ParsedAnswer(value, None, False, tuple(dict.fromkeys(reasons)), text)


def _list_issue(code: str, value: object, low: int, high: int) -> Issue | None:
    if not isinstance(value, list):
        return Issue(code, f"{code} должен быть массивом строк, а пришло {type(value).__name__}.")
    empty = [item for item in value if not isinstance(item, str) or not item.strip()]
    count = len(value)
    if empty:
        filled = count - len(empty)
        return Issue(
            code,
            f"{code}: нужно от {low} до {high} непустых строк, сейчас элементов {count}, из них непустых строк {filled}.",
        )
    if not low <= count <= high:
        return Issue(code, f"{code}: нужно от {low} до {high} пунктов, сейчас {count}.")
    return None


def validate_card(card: object, product_id: str) -> list[Issue]:
    """Возвращает список нарушений. Пустой список — карточка валидна."""
    if not isinstance(card, dict):
        return [Issue("json", "нужен JSON-объект.")]

    issues: list[Issue] = []
    required = ("product_id", "description", "pros", "cons", "tags")
    missing = [key for key in required if key not in card]
    if missing:
        issues.append(Issue("поля", "нет полей: " + ", ".join(missing) + "."))

    if "product_id" in card and card["product_id"] != product_id:
        issues.append(
            Issue(
                "product_id",
                f'product_id должен быть ровно "{product_id}", сейчас {card["product_id"]!r}.',
            )
        )

    if "description" in card:
        description = card["description"]
        if not isinstance(description, str):
            issues.append(Issue("длина description", "description должен быть строкой."))
        else:
            length = len(description)
            if not 120 <= length <= 700:
                issues.append(
                    Issue(
                        "длина description",
                        f"длина description {length} символов, нужно от 120 до 700. "
                        "Напиши ровно 3 полных предложения, по объёму как образец.",
                    )
                )
            sentences = count_sentences(description)
            if not 2 <= sentences <= 5:
                issues.append(
                    Issue(
                        "предложений",
                        f"в description {sentences} предложений, нужно от 2 до 5. "
                        "Напиши ровно 3 предложения, каждое заканчивается точкой. "
                        "Не ставь вопросительный и восклицательный знаки.",
                    )
                )

    for code, low, high in (("pros", 2, 5), ("cons", 1, 3), ("tags", 3, 8)):
        if code in card:
            issue = _list_issue(code, card[code], low, high)
            if issue:
                issues.append(issue)
    return issues


def is_valid(card: object, product_id: str) -> bool:
    return not validate_card(card, product_id)
