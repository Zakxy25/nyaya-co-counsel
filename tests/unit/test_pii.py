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


BRIEF = (
    "My client Ramesh Kumar S/o Late Shri Mohan Lal, R/o House No. 12, Sector 5, Gurugram, "
    "Haryana - 122001, booked a flat with M/s Sunrise Developers Pvt. Ltd. in 2019. Ramesh "
    "paid Rs 45 lakh. Email rahul.k@gmail.com."
)


def test_names_addresses_orgs_and_email_are_masked() -> None:
    r = anonymize(BRIEF)
    assert r.mapping["{{PERSON_1}}"] == "Ramesh Kumar"
    assert "Mohan Lal" in r.mapping.values() and "Late" not in r.mapping.values()
    assert r.mapping["{{ADDRESS_1}}"].endswith("122001")
    assert r.mapping["{{ORGANIZATION_1}}"] == "Sunrise Developers Pvt. Ltd."
    assert r.mapping["{{EMAIL_1}}"] == "rahul.k@gmail.com"  # not cut short as a UPI id
    # a later first-name mention is the same person, same token
    assert "{{PERSON_1}} paid" in r.text
    for raw in ("Ramesh", "Mohan", "Gurugram", "Sunrise", "gmail"):
        assert raw not in r.text
    assert reidentify(r.text, r.mapping).startswith(
        "My client Ramesh Kumar S/o Late Shri Mohan Lal"
    )


def test_role_cues_and_shared_surnames() -> None:
    r = anonymize(
        "The accused Suresh Yadav cheated the complainant, Smt. Anita Sharma W/o Vikas Sharma. "
        "Suresh had promised a job to Anita."
    )
    names = set(r.mapping.values())
    assert names == {"Suresh Yadav", "Anita Sharma", "Vikas Sharma"}
    assert "Sharma" not in r.text  # both full names masked; the shared surname is not aliased
    assert r.text.endswith("{{PERSON_1}} had promised a job to {{PERSON_2}}.")


def test_legal_words_and_judges_are_not_names() -> None:
    text = (
        "As held by Mr. Justice Sanjiv Khanna, the accused was arrested in July under Section "
        "420 IPC. The State of Haryana appealed. The petitioner Company filed a reply."
    )
    assert anonymize(text).mapping == {}


def test_leak_check_uses_masked_values_not_name_finder() -> None:
    r = anonymize("The complainant Anita Sharma paid the money.")
    ok = check_integrity(
        r.text, "As Mr. Justice Khanna held, {{PERSON_1}} may sue.", vault=r.mapping
    )
    assert ok.preserved
    leak = check_integrity(r.text, "Anita Sharma may sue {{PERSON_1}}.", vault=r.mapping)
    assert leak.raw_pii_leaks == ["PERSON"]
