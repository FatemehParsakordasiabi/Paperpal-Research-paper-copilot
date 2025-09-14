
import re

PII_PATTERNS = [
    re.compile(r"\b\d{5}(-\d{4})?\b"),  # zip-like
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),  # ssn-like
    re.compile(r"\b\+?\d{10,}\b"),  # phone-like
]

def redact(text: str) -> str:
    out = text
    for pat in PII_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out
