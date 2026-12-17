from __future__ import annotations

import hashlib
import os
import re
from typing import Any
import httpx


PII_FIELDS = {"patient_name", "email", "phone", "ssn", "mrn", "dob", "address"}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
MRN_RE = re.compile(r"\bMRN[-:\s]*\d{5,10}\b", re.IGNORECASE)
DOB_RE = re.compile(r"\b(?:DOB|Birth\s*Date)[:\s]*\d{4}-\d{2}-\d{2}\b|\b\d{4}-\d{2}-\d{2}\b", re.IGNORECASE)
NAME_CONTEXT_RE = re.compile(r"\b(Patient|Name)\s*[:\-]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b")


def anonymize_patient_id(raw_id: str, salt: str = "hss-platform-salt") -> str:
    """Create a deterministic, non-reversible anonymized patient token."""
    digest = hashlib.sha256(f"{salt}:{raw_id}".encode("utf-8")).hexdigest()
    return f"ANON-{digest[:10].upper()}"


def redact_text_regex(text: str) -> tuple[str, list[str]]:
    """Deterministically redact common PII patterns from free-text clinical notes."""
    found: list[str] = []
    out = text

    if EMAIL_RE.search(out):
        found.append("email")
        out = EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    if SSN_RE.search(out):
        found.append("ssn")
        out = SSN_RE.sub("[REDACTED_SSN]", out)
    if MRN_RE.search(out):
        found.append("mrn")
        out = MRN_RE.sub("[REDACTED_MRN]", out)
    if PHONE_RE.search(out):
        found.append("phone")
        out = PHONE_RE.sub("[REDACTED_PHONE]", out)
    if DOB_RE.search(out):
        found.append("dob")
        out = DOB_RE.sub("[REDACTED_DOB]", out)
    if NAME_CONTEXT_RE.search(out):
        found.append("name")
        out = NAME_CONTEXT_RE.sub(r"\1 [REDACTED_NAME]", out)

    return out, sorted(set(found))


def redact_text_gemini(
    text: str,
    api_key: str | None = None,
    model: str = "gemini-2.5-flash",
) -> dict[str, Any]:
    """Redact PII using Gemini LLM if API key is available, otherwise fall back to regex."""
    key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        redacted, found = redact_text_regex(text)
        return {
            "redacted_text": redacted,
            "method": "regex_fallback (no GEMINI_API_KEY set)",
            "pii_types_detected": found,
        }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    prompt = (
        "You are a healthcare HIPAA de-identification assistant. "
        "Rewrite the following clinical note by replacing all PII (person names, emails, phone numbers, "
        "SSNs, MRNs, dates of birth, street addresses) with placeholders like [REDACTED_NAME], "
        "[REDACTED_EMAIL], [REDACTED_PHONE], [REDACTED_SSN], [REDACTED_MRN], [REDACTED_DOB], [REDACTED_ADDRESS]. "
        "Keep all medical vitals (SpO2, BP, heart rate, respiratory rate, temperature, age) and symptoms intact. "
        "Return ONLY the redacted text.\n\n"
        f"Text:\n{text}"
    )
    try:
        resp = httpx.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=12.0,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if parts and "text" in parts[0]:
                return {
                    "redacted_text": parts[0]["text"].strip(),
                    "method": f"gemini ({model})",
                    "pii_types_detected": ["llm_redacted"],
                }
    except Exception:
        pass

    redacted, found = redact_text_regex(text)
    return {
        "redacted_text": redacted,
        "method": "regex_fallback (gemini unavailable)",
        "pii_types_detected": found,
    }


def deidentify_record(
    record: dict[str, Any],
    use_gemini: bool = False,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Strip PII fields, hash patient_id, and redact clinical_note from a patient record."""
    cleaned: dict[str, Any] = {}
    removed_fields: list[str] = []

    raw_pid = str(record.get("patient_id", "UNKNOWN"))
    cleaned["anon_patient_id"] = anonymize_patient_id(raw_pid)

    for k, v in record.items():
        if k == "patient_id":
            removed_fields.append("patient_id (hashed)")
            continue
        if k in PII_FIELDS:
            removed_fields.append(k)
            continue
        if k == "clinical_note" and isinstance(v, str):
            if use_gemini:
                res = redact_text_gemini(v, api_key=api_key)
                cleaned["clinical_note"] = res["redacted_text"]
                cleaned["redaction_method"] = res["method"]
            else:
                redacted, _ = redact_text_regex(v)
                cleaned["clinical_note"] = redacted
                cleaned["redaction_method"] = "regex"
            continue
        cleaned[k] = v

    cleaned["pii_removed_fields"] = sorted(removed_fields)
    return cleaned

