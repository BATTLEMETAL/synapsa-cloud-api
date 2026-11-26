"""Unit tests for deterministic VAT, NIP, MPP, arithmetic, and KSeF validation."""

from vat_validator import run_audit, validate_ksef_number, validate_nip


def test_validate_nip():
    assert validate_nip("5260304403") is True
    assert validate_nip("526-030-44-03") is True
    assert validate_nip("1234567890") is False
    assert validate_nip("123") is False


def test_validate_ksef_number_dashed_and_compact():
    official_dashed = validate_ksef_number(
        "5260304403-20260618-ABCDEF-123456-9A",
        seller_nip="5260304403",
        invoice_year=2026,
    )
    assert official_dashed["valid"] is True
    assert official_dashed["date"] == "2026-06-18"

    short_dashed = validate_ksef_number(
        "5260304403-20260618-ABCDEF-123456",
        seller_nip="5260304403",
        invoice_year=2026,
    )
    assert short_dashed["valid"] is True

    compact_35 = validate_ksef_number(
        "52603044032026061812345678901234567",
        seller_nip="5260304403",
        invoice_year=2026,
    )
    assert compact_35["valid"] is True


def test_validate_ksef_catches_nip_year_and_date_errors():
    bad_nip = validate_ksef_number(
        "1234567890-20260618-ABCDEF-123456-9A",
        seller_nip="5260304403",
        invoice_year=2026,
    )
    assert bad_nip["valid"] is False
    assert "Invalid NIP in KSeF" in bad_nip["error"]

    wrong_year = validate_ksef_number(
        "5260304403-20250618-ABCDEF-123456-9A",
        seller_nip="5260304403",
        invoice_year=2026,
    )
    assert wrong_year["valid"] is False
    assert "differs from invoice year" in wrong_year["error"]


def test_run_audit_ok_with_dashed_ksef_and_errors_without_mpp():
    valid_invoice = (
        "FAKTURA VAT\n"
        "Data wystawienia: 18.06.2026\n"
        "NIP sprzedawcy: 5260304403\n"
        "KSeF: 5260304403-20260618-ABCDEF-123456-9A\n"
        "Konto: PL61109010140000071219812874\n"
        "Termin platnosci: 25.06.2026\n"
        "1. Konsultacje  netto: 10 000,00  VAT 23%  vat: 2 300,00  brutto: 12 300,00\n"
        "RAZEM: brutto 12 300,00 PLN\n"
    )
    ok_res = run_audit(valid_invoice, ksef_required_override=True)
    assert ok_res["status"] == "OK"
    assert ok_res["detected_ksef"] == "5260304403-20260618-ABCDEF-123456-9A"
    assert ok_res["ksef_validation"]["valid"] is True

    high_value_no_mpp = (
        "FAKTURA VAT\n"
        "Data wystawienia: 18.06.2026\n"
        "NIP sprzedawcy: 5260304403\n"
        "KSeF: 5260304403-20260618-ABCDEF-123456-9A\n"
        "Konto: PL61109010140000071219812874\n"
        "Termin platnosci: 25.06.2026\n"
        "1. Sprzet serwerowy  netto: 20 000,00  VAT 23%  vat: 4 600,00  brutto: 24 600,00\n"
        "RAZEM: brutto 24 600,00 PLN\n"
    )
    mpp_err = run_audit(high_value_no_mpp, mpp_threshold=15000, ksef_required_override=True)
    assert mpp_err["status"] == "ERRORS"
    assert any("Mechanizm Podzielonej Platnosci" in e for e in mpp_err["formal_errors"])

    historical_2018 = (
        "FAKTURA VAT\n"
        "Data wystawienia: 12.05.2018\n"
        "NIP sprzedawcy: 5260304403\n"
        "Konto: PL61109010140000071219812874\n"
        "Termin platnosci: 20.05.2018\n"
        "1. Sprzet  netto: 20 000,00  VAT 23%  vat: 4 600,00  brutto: 24 600,00\n"
        "RAZEM: brutto 24 600,00 PLN\n"
    )
    hist_res = run_audit(historical_2018, mpp_threshold=15000, ksef_required_override=False)
    assert hist_res["invoice_year"] == 2018
    assert hist_res["status"] == "OK"
