"""
vat_validator.py
================
Pure Python VAT invoice validation logic.
Ported from Synapsa app_ksiegowosc.py — zero Streamlit, zero GPU dependencies.

Functions:
- validate_nip()         — NIP checksum validation
- validate_ksef_number() — KSeF 35-char format validation
- detect_year()          — Year detection from invoice text
- run_audit()            — Full rule-based invoice audit (returns dict)
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import date
from typing import Optional


# ---------------------------------------------------------------------------
# Load VAT norms knowledge base (bundled with this package)
# ---------------------------------------------------------------------------

def _load_vat_norms() -> dict:
    """Load vat_norms.json from knowledge/ directory."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "knowledge", "vat_norms.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


_VAT_NORMS: dict = _load_vat_norms()


# ---------------------------------------------------------------------------
# NIP validation
# ---------------------------------------------------------------------------

def validate_nip(nip: str) -> bool:
    """
    Validates Polish NIP (tax ID).
    Algorithm: weighted sum of first 9 digits mod 11 == 10th digit.
    """
    digits = re.sub(r"[^\d]", "", nip)
    if len(digits) != 10:
        return False
    weights = [6, 5, 7, 2, 3, 4, 5, 6, 7]
    checksum = sum(int(digits[i]) * weights[i] for i in range(9)) % 11
    return checksum == int(digits[9])


# ---------------------------------------------------------------------------
# KSeF number validation
# ---------------------------------------------------------------------------

def validate_ksef_number(
    ksef_str: str,
    seller_nip: Optional[str] = None,
    invoice_year: Optional[int] = None,
) -> dict:
    """
    Validates Polish KSeF invoice identifier.
    Supports:
    - Official dashed format: NIP(10)-YYYYMMDD(8)-XXXXXX(6)-XXXXXX(6)-XX(2) (32 alnum chars)
    - Short dashed format:    NIP(10)-YYYYMMDD(8)-XXXXXX(6)-XXXXXX(6) (30 alnum chars)
    - Compact format:         NIP(10)+YYYYMMDD(8)+Identifier(17) (35 alnum chars)
    """
    from datetime import datetime

    cleaned = re.sub(r"[^a-zA-Z0-9]", "", ksef_str)
    if len(cleaned) not in (30, 32, 35):
        return {
            "valid": False,
            "error": (
                f"Invalid KSeF length: {len(cleaned)} chars "
                f"(required 30 or 32 alnum chars dashed, or 35 compact)."
            ),
        }

    nip_part = cleaned[:10]
    date_part = cleaned[10:18]
    errors = []

    if not validate_nip(nip_part):
        errors.append(f"Invalid NIP in KSeF: {nip_part} (bad checksum)")

    if seller_nip:
        clean_seller = re.sub(r"[^\d]", "", seller_nip)
        if clean_seller != nip_part:
            errors.append(
                f"KSeF NIP ({nip_part}) doesn't match seller NIP ({clean_seller})"
            )

    try:
        ksef_date = datetime.strptime(date_part, "%Y%m%d")
        if invoice_year and ksef_date.year != invoice_year:
            errors.append(
                f"KSeF year ({ksef_date.year}) differs from invoice year ({invoice_year})"
            )
    except ValueError:
        errors.append(f"Invalid date in KSeF: {date_part} (required YYYYMMDD)")

    if errors:
        return {"valid": False, "error": " | ".join(errors), "nip": nip_part, "date": date_part}

    return {
        "valid": True,
        "nip": nip_part,
        "date": f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}",
    }


# ---------------------------------------------------------------------------
# Year detection
# ---------------------------------------------------------------------------

def detect_year(text: str) -> int:
    """
    Detect invoice year from text using date patterns.
    Prioritises dates near issue/sale keywords.
    Falls back to most common year, then current year.
    """
    date_patterns = [
        r"\b(201[5-9]|202[0-9]|2030)[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12][0-9]|3[01])\b",
        r"\b(0[1-9]|[12][0-9]|3[01])[.](0[1-9]|1[0-2])[.](201[5-9]|202[0-9]|2030)\b",
    ]
    issue_keywords = ["wystawienia", "wystawiono", "sprzedaży", "sprzedazy", "operacji", "dostawy"]

    # Priority: lines containing issue/sale keywords
    for line in text.split("\n"):
        line_lower = line.lower()
        if any(kw in line_lower for kw in issue_keywords):
            for pat in date_patterns:
                m = re.search(pat, line)
                if m:
                    year_str = m.group(1) if ("-" in m.group(0) or "/" in m.group(0)) else m.group(3)
                    return int(year_str)

    # Fallback: most common year across all dates
    all_years = []
    for pat in date_patterns:
        for m in re.finditer(pat, text):
            year_str = m.group(1) if ("-" in m.group(0) or "/" in m.group(0)) else m.group(3)
            all_years.append(int(year_str))

    if all_years:
        return Counter(all_years).most_common(1)[0][0]

    # Last resort: plain 4-digit year
    matches = re.findall(r"\b(201[5-9]|202[0-9]|2030)\b", text)
    if matches:
        return min(int(m) for m in matches)

    return date.today().year


# ---------------------------------------------------------------------------
# Invoice item extraction
# ---------------------------------------------------------------------------

def _extract_invoice_items(text: str) -> list[dict]:
    """Extract line items (name, netto, vat_rate, vat_val, brutto) from text."""
    items = []
    lines = text.split("\n")
    percent_pat = re.compile(r"\b(\d+|zw|np|0)\s*%")
    decimal_pat = re.compile(r"\b\d+(?:[\s]*\d+)*[,.]\d{2}\b")
    lp_counter = 1

    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        vat_m = percent_pat.search(line_clean.lower())
        if not vat_m:
            continue
        vat_rate_str = vat_m.group(1)
        decimals = decimal_pat.findall(line_clean)
        if len(decimals) < 2:
            continue

        vals = []
        for d in decimals:
            try:
                vals.append(float(re.sub(r"\s", "", d).replace(",", ".")))
            except ValueError:
                pass
        if len(vals) < 2:
            continue

        vals = sorted(vals)
        netto, vat_val, brutto = 0.0, 0.0, 0.0
        if len(vals) >= 3:
            if abs(vals[0] + vals[1] - vals[2]) < 2.0:
                netto, vat_val, brutto = vals[1], vals[0], vals[2]
            elif abs(vals[0] + vals[2] - vals[1]) < 2.0:
                netto, vat_val, brutto = vals[0], vals[2], vals[1]
            else:
                brutto, netto, vat_val = vals[-1], vals[-2], vals[0]
        else:
            netto, brutto = vals[0], vals[1]
            vat_val = brutto - netto

        first_dec_idx = line_clean.find(decimals[0])
        name_part = line_clean[:first_dec_idx].strip() if first_dec_idx > 5 else line_clean.strip()
        name_part = re.sub(r"^\s*\d+[.\s]+", "", name_part)[:60].strip()
        if not name_part:
            name_part = f"Item {lp_counter}"

        items.append({
            "lp": lp_counter,
            "name": name_part,
            "netto": netto,
            "vat_rate": f"{vat_rate_str}%",
            "vat_val": round(vat_val, 2),
            "brutto": brutto,
        })
        lp_counter += 1

    return items


# ---------------------------------------------------------------------------
# Main audit function
# ---------------------------------------------------------------------------

def run_audit(
    text: str,
    mpp_threshold: int = 15_000,
    ksef_required_override: Optional[bool] = None,
) -> dict:
    """
    Full rule-based VAT invoice audit.

    Args:
        text:                    Extracted invoice text
        mpp_threshold:           Split-payment threshold in PLN (default 15 000)
        ksef_required_override:  Force KSeF check regardless of year norms

    Returns:
        dict with keys:
            invoice_year, legal_basis, status (OK/WARNINGS/ERRORS),
            formal_errors, calculation_errors, warnings, recommendations,
            summary, detected_nips, detected_ksef, line_items
    """
    t = text.lower()
    year = detect_year(text)

    yn = _VAT_NORMS.get("years", {}).get(str(year)) or _VAT_NORMS.get("years", {}).get("2026", {})
    valid_vat_rates = yn.get("vat_rates", [23, 8, 5, 0])
    year_mpp_thr = yn.get("split_payment_threshold_pln", 15_000)
    if "split_payment_threshold_pln" in yn and year_mpp_thr is None:
        split_thr = None
    else:
        split_thr = mpp_threshold if mpp_threshold is not None else year_mpp_thr
    ksef_required = (
        ksef_required_override
        if ksef_required_override is not None
        else yn.get("ksef_required", False)
    )
    legal_basis = yn.get("description", f"Polish VAT regulations {year}")

    formal_errors: list[str] = []
    calc_errors: list[str] = []
    warnings: list[str] = []
    recommendations: list[str] = []

    # ── Header check ────────────────────────────────────────────────────────
    if not re.search(r"faktura\s*vat", t):
        formal_errors.append('Missing "FAKTURA VAT" header')

    # ── Date check ──────────────────────────────────────────────────────────
    if not re.search(r"\d{1,2}[./]\d{1,2}[./]\d{4}", text):
        formal_errors.append("Missing invoice issue date")

    # ── NIP validation ───────────────────────────────────────────────────────
    # Pattern 1: NIP directly followed by number (NIP: 1234567890)
    nips = re.findall(r"nip\s*:?\s*([\d\-\s]{10,15})", t)
    # Pattern 2: NIP with label (NIP sprzedawcy: 1234567890, NIP nabywcy: ...)
    if not nips:
        nips = re.findall(r"nip\s+\w+\s*:?\s*([\d\-\s]{10,15})", t)
    # Pattern 3: fallback — any 10-digit number that passes checksum
    if not nips:
        candidates = re.findall(r"\b\d{10}\b", text)
        nips = [c for c in candidates if validate_nip(c)]

    detected_nips: list[str] = []
    if not nips:
        formal_errors.append("Missing NIP (seller/buyer tax ID)")
    else:
        for nip in nips:
            digits = re.sub(r"[^\d]", "", nip)
            if len(digits) != 10:
                formal_errors.append(f"Invalid NIP format: {nip.strip()} (must be 10 digits)")
            elif not validate_nip(digits):
                formal_errors.append(f"Invalid NIP checksum: {nip.strip()}")
            elif digits not in detected_nips:
                detected_nips.append(digits)

    seller_nip = detected_nips[0] if detected_nips else None

    # ── Payment terms ────────────────────────────────────────────────────────
    if not re.search(r"termin|płatno|zap[łl]at", t):
        warnings.append("Missing payment due date")
    if not re.search(r"konto|iban|pl[\d]{2}|\d{20,}", t):
        warnings.append("Missing bank account number")

    # ── VAT rate validation ───────────────────────────────────────────────────
    vat_found = re.findall(r"vat\s*(\d+)\s*%", t)
    bad_vat = [int(v) for v in vat_found if int(v) not in valid_vat_rates]
    if bad_vat:
        formal_errors.append(
            f"Invalid VAT rate: {bad_vat}% "
            f"(allowed in {year}: {valid_vat_rates}%)"
        )

    # ── Split payment (MPP) ────────────────────────────────────────────────
    amounts = re.findall(r"(?:brutto|do\s+zap[łl]aty|razem)[^\d]{0,25}([\d\s]{3,}[,.]\d{2})", t)
    max_amt = 0.0
    for a in amounts:
        try:
            max_amt = max(max_amt, float(re.sub(r"\s", "", a).replace(",", ".")))
        except ValueError:
            pass

    has_mpp = bool(re.search(r"podzielonej\s+p[łl]atno|mechanizm\s+podziel", t))
    if split_thr and max_amt > split_thr and not has_mpp:
        formal_errors.append(
            f'Missing "Mechanizm Podzielonej Platnosci" — '
            f"amount {max_amt:,.2f} PLN > {split_thr:,} PLN threshold"
        )
    elif split_thr and max_amt > split_thr and has_mpp:
        recommendations.append("Split payment note (MPP) present ✓")

    # ── KSeF ─────────────────────────────────────────────────────────────────
    ksef_matches = re.findall(
        r"\b\d{10}-\d{8}-[a-zA-Z0-9]{6}-[a-zA-Z0-9]{6}(?:-[a-zA-Z0-9]{2})?\b|\b\d{18}[a-zA-Z0-9]{17}\b|\b\d{35}\b",
        text,
    )
    detected_ksef = ksef_matches[0] if ksef_matches else None
    ksef_validation = None

    if detected_ksef:
        ksef_validation = validate_ksef_number(detected_ksef, seller_nip, year)
        if not ksef_validation["valid"]:
            formal_errors.append(f"KSeF error: {ksef_validation['error']}")
        else:
            recommendations.append("Valid KSeF number detected ✓")
    else:
        if ksef_required:
            formal_errors.append("Missing mandatory KSeF number (required from 01.04.2026)")
        elif year >= 2024:
            warnings.append("No KSeF number — mandatory from 01.04.2026, recommended to implement")

    # ── Line item extraction ─────────────────────────────────────────────────
    line_items = _extract_invoice_items(text)
    if line_items:
        total_netto = sum(p["netto"] for p in line_items)
        total_brutto = sum(p["brutto"] for p in line_items)

        n_vals = re.findall(r"netto[^\d]{0,25}([\d\s]+[,.]\d{2})", t)
        b_vals = re.findall(r"(?:brutto|do\s+zap[łl]aty)[^\d]{0,25}([\d\s]+[,.]\d{2})", t)

        if n_vals:
            try:
                main_n = float(re.sub(r"\s", "", n_vals[0]).replace(",", "."))
                if abs(total_netto - main_n) > 5.0:
                    calc_errors.append(
                        f"Line items netto sum ({total_netto:,.2f} PLN) "
                        f"differs from invoice netto ({main_n:,.2f} PLN)"
                    )
            except Exception:
                pass

        if b_vals:
            try:
                main_b = float(re.sub(r"\s", "", b_vals[0]).replace(",", "."))
                if abs(total_brutto - main_b) > 5.0:
                    calc_errors.append(
                        f"Line items brutto sum ({total_brutto:,.2f} PLN) "
                        f"differs from invoice brutto ({main_b:,.2f} PLN)"
                    )
            except Exception:
                pass

    # ── Arithmetic check ────────────────────────────────────────────────────
    n_vals = re.findall(r"netto[^\d]{0,25}([\d\s]+[,.]\d{2})", t)
    b_vals = re.findall(r"(?:brutto|do\s+zap[łl]aty)[^\d]{0,25}([\d\s]+[,.]\d{2})", t)
    if n_vals and b_vals and vat_found:
        try:
            n = float(re.sub(r"\s", "", n_vals[0]).replace(",", "."))
            b = float(re.sub(r"\s", "", b_vals[0]).replace(",", "."))
            vr = float(vat_found[0])
            expected = round(n * (1 + vr / 100), 2)
            if abs(expected - b) > 1.0:
                calc_errors.append(
                    f"Arithmetic error: {n:,.2f} × (1 + {vr}%) = {expected:,.2f} PLN, "
                    f"invoice states {b:,.2f} PLN"
                )
            else:
                recommendations.append("Arithmetic check passed ✓")
        except (ValueError, IndexError):
            pass

    # ── Status & summary ─────────────────────────────────────────────────────
    total_errors = len(formal_errors) + len(calc_errors)

    if total_errors == 0 and not warnings:
        status = "OK"
        summary = "Invoice is valid — no errors found."
    elif total_errors == 0:
        status = "WARNINGS"
        summary = f"No errors found, but {len(warnings)} item(s) require attention."
    else:
        status = "ERRORS"
        summary = f"Found {total_errors} error(s) in the invoice."

    if not recommendations:
        recommendations.append("Please verify the result against the original invoice before VAT filing.")

    return {
        "invoice_year": year,
        "legal_basis": legal_basis,
        "status": status,
        "formal_errors": formal_errors,
        "calculation_errors": calc_errors,
        "warnings": warnings,
        "recommendations": recommendations,
        "summary": summary,
        "detected_nips": detected_nips,
        "detected_ksef": detected_ksef,
        "ksef_validation": ksef_validation,
        "line_items": line_items,
        "invoice_amount": max_amt,
    }
