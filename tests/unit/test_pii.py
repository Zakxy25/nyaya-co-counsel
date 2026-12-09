from nyaya.pii.gateway import anonymize, check_integrity, reidentify
from nyaya.pii.recognizers import (
    find_pii,
    gstin_check_char,
    gstin_valid,
    verhoeff_check_digit,
    verhoeff_valid,
)

AADHAAR = "23456789012" + verhoeff_check_digit("23456789012")  # synthetic, checksum-valid
GSTIN = "27ABCPE1234F1Z" + gstin_check_char("27ABCPE1234F1Z")


def test_checksums() -> None:
    assert verhoeff_valid(AADHAAR)
    assert not verhoeff_valid(AADHAAR[:-1] + str((int(AADHAAR[-1]) + 1) % 10))
    assert gstin_valid(GSTIN) and not gstin_valid(GSTIN[:-1] + "0" if GSTIN[-1] != "0" else "1")


def test_recognizers_find_indian_ids() -> None:
    text = (
        f"PAN ABCPE1234F, Aadhaar {AADHAAR[:4]} {AADHAAR[4:8]} {AADHAAR[8:]}, GSTIN {GSTIN}, "
        "IFSC HDFC0001234, phone +91 98765 43210, vehicle MH 12 AB 1234, DIN: 01234567"
    )
    ents = {m.entity for m in find_pii(text)}
    assert {
        "IN_PAN",
        "IN_AADHAAR",
        "IN_GSTIN",
        "IN_IFSC",
        "IN_PHONE",
        "IN_VEHICLE_REG",
        "IN_DIN",
    } <= ents


def test_invalid_aadhaar_not_flagged() -> None:
    bad = AADHAAR[:-1] + str((int(AADHAAR[-1]) + 1) % 10)
    assert not [m for m in find_pii(f"number {bad}") if m.entity == "IN_AADHAAR"]


def test_anonymize_is_stable_and_reversible() -> None:
    text = "Pay ABCPE1234F. Again ABCPE1234F. Call 9876543210."
    r = anonymize(text)
    assert r.text.count("{{IN_PAN_1}}") == 2 and "{{IN_PHONE_1}}" in r.text
    assert reidentify(r.text, r.mapping) == text


def test_anonymize_skips_existing_tokens() -> None:
    assert anonymize("{{PERSON_1}} met {{PERSON_2}}").text == "{{PERSON_1}} met {{PERSON_2}}"


def test_integrity_pass_with_repeats_and_omissions() -> None:
    src = "{{PERSON_1}} sued {{PERSON_2}} at {{ADDRESS_1}}"
    out = "{{PERSON_1}} may sue. {{PERSON_1}} should also note {{PERSON_2}}'s reply."
    assert check_integrity(src, out, required={"{{PERSON_1}}", "{{PERSON_2}}"}).preserved


def test_integrity_failures() -> None:
    src = "{{PERSON_1}} and {{PERSON_2}}"
    assert check_integrity(src, "{{PERSON_3}} lied").invented_tokens == ["{{PERSON_3}}"]
    r = check_integrity(src, "{{person_1}} and {{PERSON_2} and PERSON_1}}")
    assert len(r.malformed_tokens) == 3
    assert check_integrity(src, "{{PERSON_1}}", required={"{{PERSON_2}}"}).missing_required
    assert check_integrity(src, "{{PERSON_1}} PAN ABCPE1234F").raw_pii_leaks == ["IN_PAN"]
