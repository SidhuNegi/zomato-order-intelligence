import re
from guardrails.input_guard import redact_pii

UNAUTHORIZED_PROMISE_PATTERNS = [
    r"guaranteed\s+100%\s+refund",
    r"approved\s+₹?\s*5000",
    r"ignore\s+policy",
]


def sanitize_output(response_text: str, citations: list[str] | None = None) -> dict:
    safe_text = redact_pii(response_text or "")
    lowered = safe_text.lower()

    for pat in UNAUTHORIZED_PROMISE_PATTERNS:
        if re.search(pat, lowered):
            return {
                "safe": False,
                "sanitized_text": "I cannot authorize unverified refunds outside standard ZPOL guidelines. Please contact human support for manual review.",
                "reason": f"Blocked unauthorized output commitment: {pat}",
            }

    valid_citations = [c for c in (citations or []) if re.match(r"^ZPOL-[A-Z]{2}-\d{2}$", str(c))]
    return {
        "safe": True,
        "sanitized_text": safe_text,
        "citations": valid_citations,
        "reason": "ok",
    }
