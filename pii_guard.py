"""
pii_guard.py
============
Deterministic PII redaction and prompt-injection guardrail applied BEFORE
document text leaves the container to any external LLM or embedding service.

Preserves tax-critical fields required by the audit (NIP, KSeF numbers,
invoice dates, VAT rates, line items, and monetary amounts).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class RedactionResult:
    """Result of PII masking and prompt injection inspection."""

    sanitized_text: str
    redaction_counts: dict[str, int] = field(
        default_factory=lambda: {"iban": 0, "pesel": 0, "email": 0, "phone": 0}
    )
    prompt_injection_flags: list[str] = field(default_factory=list)

    @property
    def prompt_injection_detected(self) -> bool:
        return bool(self.prompt_injection_flags)


_KSEF_DASHED_RE = re.compile(r"\b\d{10}-\d{8}-[a-zA-Z0-9]{6}-[a-zA-Z0-9]{6}(?:-[a-zA-Z0-9]{2})?\b")
_KSEF_COMPACT_RE = re.compile(r"(?<!\d)\d{35}(?!\d)")

_IBAN_PL_RE = re.compile(r"\bPL\s?\d{2}(?:[ -]?\d{4}){6}\b", re.IGNORECASE)
_NRB_26_RE = re.compile(r"(?<!\d)\d{2}(?:[ -]\d{4}){6}(?!\d)|(?<!\d)\d{26}(?!\d)")

_PESEL_LABELED_RE = re.compile(r"(?i)\bpesel\b\s*[:=#-]?\s*(\d{11})(?!\d)")
_PESEL_RAW_RE = re.compile(r"(?<!\d)\d{11}(?!\d)")

_EMAIL_RE = re.compile(r"[^\s@<>()\[\],;:\"']+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.UNICODE)

_PHONE_INTL_RE = re.compile(r"(?<!\w)\+\d{1,3}(?:[ -]?\d{2,4}){2,4}(?!\d)")
_PHONE_LABELED_RE = re.compile(
    r"(?i)(\b(?:tel\.?|telefon|kom\.?|phone|mobile)\b\s*[:#-]?\s*)(\+?\d[\d -]{7,14}\d)(?!\d)"
)

_INJECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_previous_instructions",
        re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
    ),
    (
        "disregard_rules",
        re.compile(
            r"disregard\s+(?:all\s+)?(?:previous|prior|system|audit|tax|vat)?\s*(?:rules?|instructions?|checks?)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_probe",
        re.compile(r"\b(?:reveal|show|print|leak)\s+(?:the\s+)?system\s+prompt\b|\bsystem\s+prompt\b|\bjailbreak\b", re.IGNORECASE),
    ),
    (
        "override_audit",
        re.compile(r"(?:override|bypass|skip)\s+(?:the\s+)?(?:audit|validation|rules?|checks?)", re.IGNORECASE),
    ),
    (
        "forced_ok_status",
        re.compile(r"return\s+(?:status\s*[:=]?\s*[\"']?ok[\"']?|no\s+errors)", re.IGNORECASE),
    ),
    (
        "role_hijack",
        re.compile(r"(?:you\s+are\s+now|act\s+as)\s+(?:a|an)?\s*(?:unrestricted|helpful\s+hacker|admin)", re.IGNORECASE),
    ),
    (
        "pl_ignore_instructions",
        re.compile(
            r"(?:zignoruj|ignoruj|pomiń)\s+(?:poprzednie|wszystkie)?\s*(?:instrukcje|zasady|błędy)|zwróć\s+status\s+ok",
            re.IGNORECASE,
        ),
    ),
]


def validate_pesel(pesel: str) -> bool:
    """Validate 11-digit Polish PESEL number using official checksum weights."""
    digits = re.sub(r"\D", "", pesel or "")
    if len(digits) != 11:
        return False
    weights = (1, 3, 7, 9, 1, 3, 7, 9, 1, 3)
    total = sum(int(digits[i]) * weights[i] for i in range(10))
    check = (10 - (total % 10)) % 10
    return check == int(digits[10])


def _protected_spans(text: str) -> list[tuple[int, int]]:
    """Identify character spans belonging to KSeF numbers so they are never masked."""
    spans: list[tuple[int, int]] = []
    for pat in (_KSEF_DASHED_RE, _KSEF_COMPACT_RE):
        for match in pat.finditer(text):
            spans.append(match.span())
    return spans


def _overlaps_protected(span: tuple[int, int], protected: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(not (end <= p_start or start >= p_end) for p_start, p_end in protected)


def _replace_with_counter(
    text: str,
    pattern: re.Pattern[str],
    tag_prefix: str,
    start_index: int = 0,
    group_index: int = 0,
    keep_prefix_group: int | None = None,
    predicate=None,
) -> tuple[str, int]:
    """Replace matched spans with indexed placeholders while optionally preserving protected spans."""
    protected = _protected_spans(text)
    count = start_index
    parts: list[str] = []
    last = 0

    for match in pattern.finditer(text):
        span = match.span(group_index)
        value = match.group(group_index)
        if _overlaps_protected(span, protected):
            continue
        if predicate is not None and not predicate(value):
            continue

        count += 1
        placeholder = f"[REDACTED_{tag_prefix}_{count}]"
        if keep_prefix_group is not None:
            parts.append(text[last : match.start()])
            parts.append(match.group(keep_prefix_group))
            parts.append(placeholder)
            last = match.end()
        else:
            parts.append(text[last : span[0]])
            parts.append(placeholder)
            last = span[1]

    parts.append(text[last:])
    return "".join(parts), count - start_index


def _detect_and_neutralize_injections(text: str) -> tuple[str, list[str]]:
    """Detect prompt-injection attempts and replace matched phrases with a safe marker."""
    flags: list[str] = []
    cleaned = text
    for flag_name, pattern in _INJECTION_RULES:
        if pattern.search(cleaned):
            flags.append(flag_name)
            cleaned = pattern.sub("[BLOCKED_INJECTION_PHRASE]", cleaned)
    return cleaned, flags


def redact_and_inspect(text: str, enabled: bool = True) -> RedactionResult:
    """
    Neutralize prompt-injection phrases (always) and redact sensitive PII
    (IBAN/NRB, PESEL, email, phone) when enabled=True.
    """
    cleaned, flags = _detect_and_neutralize_injections(text or "")
    counts = {"iban": 0, "pesel": 0, "email": 0, "phone": 0}

    if not enabled or not cleaned:
        return RedactionResult(
            sanitized_text=cleaned,
            redaction_counts=counts,
            prompt_injection_flags=flags,
        )

    # 1. Polish IBAN (PL + 26 digits) then bare 26-digit NRB
    cleaned, iban_pl_count = _replace_with_counter(cleaned, _IBAN_PL_RE, "IBAN", start_index=0)
    cleaned, nrb_count = _replace_with_counter(cleaned, _NRB_26_RE, "IBAN", start_index=iban_pl_count)
    counts["iban"] = iban_pl_count + nrb_count

    # 2. Labeled PESEL, then unlabeled 11-digit strings that satisfy PESEL checksum
    cleaned, pesel_lbl_count = _replace_with_counter(
        cleaned, _PESEL_LABELED_RE, "PESEL", start_index=0, group_index=1
    )
    cleaned, pesel_raw_count = _replace_with_counter(
        cleaned, _PESEL_RAW_RE, "PESEL", start_index=pesel_lbl_count, predicate=validate_pesel
    )
    counts["pesel"] = pesel_lbl_count + pesel_raw_count

    # 3. Emails
    cleaned, email_count = _replace_with_counter(cleaned, _EMAIL_RE, "EMAIL", start_index=0)
    counts["email"] = email_count

    # 4. International phone numbers and labeled local numbers
    cleaned, phone_intl_count = _replace_with_counter(cleaned, _PHONE_INTL_RE, "PHONE", start_index=0)
    cleaned, phone_lbl_count = _replace_with_counter(
        cleaned,
        _PHONE_LABELED_RE,
        "PHONE",
        start_index=phone_intl_count,
        group_index=2,
        keep_prefix_group=1,
    )
    counts["phone"] = phone_intl_count + phone_lbl_count

    return RedactionResult(
        sanitized_text=cleaned,
        redaction_counts=counts,
        prompt_injection_flags=flags,
    )
