"""Deterministic PII masking and restoration utilities (basic MVP regex layer for 152-FZ)."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)[ \t\-()]*(?:\d[ \t\-()]*){9}\d(?!\d)")
_PASSPORT_RE = re.compile(r"\b(?:паспорт|серия)\s*(?:№)?\s*\d{2}\s?\d{2}\s*(?:№|номер)?\s*\d{6}\b", re.IGNORECASE)
_INN_RE = re.compile(r"\bИНН[:\s№]*\d{10,12}\b", re.IGNORECASE)
_SNILS_RE = re.compile(r"\b\d{3}-\d{3}-\d{3}[\s-]\d{2}\b")

# Match full Russian Surname Name Patronymic (mixed case & ALL CAPS across grammatical cases)
# plus abbreviated Surname N. P. and N. P. Surname (without crossing line breaks)
_FIO_FULL_RE = re.compile(
    r"\b[А-ЯЁ][а-яё]{1,}(?:-[А-ЯЁ][а-яё]{1,})?[ \t]+"
    r"[А-ЯЁ][а-яё]{1,}[ \t]+"
    r"[А-ЯЁ][а-яё]{2,}(?:(?:ович|евич|ич)(?:а|у|ом|ем|е)?|(?:овн|евн|ичн|иничн)(?:а|ы|е|у|ой|ою|ей|ею)?)\b"
)
_FIO_UPPER_RE = re.compile(
    r"\b[А-ЯЁ]{2,}(?:-[А-ЯЁ]{2,})?[ \t]+"
    r"[А-ЯЁ]{2,}[ \t]+"
    r"[А-ЯЁ]{3,}(?:(?:ОВИЧ|ЕВИЧ|ИЧ)(?:А|У|ОМ|ЕМ|Е)?|(?:ОВН|ЕВН|ИЧН|ИНИЧН)(?:А|Ы|Е|У|ОЙ|ОЮ|ЕЙ|ЕЮ)?)\b"
)
_FIO_INIT_RE = re.compile(r"\b[А-ЯЁ][а-яё]{2,}(?:-[А-ЯЁ][а-яё]{2,})?[ \t]+[А-ЯЁ]\.[ \t]*[А-ЯЁ]\.")
_FIO_INIT_PREFIX_RE = re.compile(r"\b[А-ЯЁ]\.[ \t]*[А-ЯЁ]\.[ \t]*[А-ЯЁ][а-яё]{2,}(?:-[А-ЯЁ][а-яё]{2,})?\b")
_FIO_UPPER_INIT_RE = re.compile(r"\b[А-ЯЁ]{3,}(?:-[А-ЯЁ]{3,})?[ \t]+[А-ЯЁ]\.[ \t]*[А-ЯЁ]\.")
_FIO_UPPER_INIT_PREFIX_RE = re.compile(r"\b[А-ЯЁ]\.[ \t]*[А-ЯЁ]\.[ \t]*[А-ЯЁ]{3,}(?:-[А-ЯЁ]{3,})?\b")

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PASSPORT", _PASSPORT_RE),
    ("EMAIL", _EMAIL_RE),
    ("PHONE", _PHONE_RE),
    ("INN", _INN_RE),
    ("SNILS", _SNILS_RE),
    ("FIO", _FIO_FULL_RE),
    ("FIO", _FIO_UPPER_RE),
    ("FIO", _FIO_INIT_PREFIX_RE),
    ("FIO", _FIO_INIT_RE),
    ("FIO", _FIO_UPPER_INIT_PREFIX_RE),
    ("FIO", _FIO_UPPER_INIT_RE),
)


def mask_pii(text: str) -> tuple[str, dict[str, str]]:
    """Replace sensitive personal identifiers with deterministic placeholders.

    Returns the masked text and a reverse mapping ``{placeholder: original}``.
    """
    masked = text
    mapping: dict[str, str] = {}
    counters: dict[str, int] = {}

    for label, pattern in _PATTERNS:

        def _replace(match: re.Match[str], lbl: str = label) -> str:
            value = match.group(0)
            for token, orig in mapping.items():
                if orig == value and token.startswith(f"[{lbl}_"):
                    return token
            idx = counters.get(lbl, 0) + 1
            counters[lbl] = idx
            token = f"[{lbl}_{idx}]"
            mapping[token] = value
            return token

        masked = pattern.sub(_replace, masked)

    return masked, mapping


def unmask_pii(text: str, mapping: dict[str, str]) -> str:
    """Restore masked placeholders back to original values."""
    restored = text
    for token, original in mapping.items():
        restored = restored.replace(token, original)
    return restored
