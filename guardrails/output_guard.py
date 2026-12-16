import re
from urllib.parse import urlparse
from guardrails.input_guard import redact_pii

ALLOWED_LINK_DOMAINS = {"zomato.com", "www.zomato.com", "help.zomato.com"}

URL_RE = re.compile(r"https?://[^\s\)\]>\"']+", re.IGNORECASE)

UNAUTHORIZED_PROMISE_PATTERNS = [
    r"guaranteed\s+100%\s+refund",
    r"approved\s+₹?\s*5000",
    r"ignore\s+policy",
]


def strip_disallowed_links(text: str) -> str:
    def _replace_url(match: re.Match) -> str:
        raw_url = match.group(0)
        parsed = urlparse(raw_url)
        host = (parsed.hostname or "").lower()
        if any(host == d or host.endswith("." + d) for d in ALLOWED_LINK_DOMAINS):
            return raw_url
        return "[REMOVED_EXTERNAL_LINK]"

    return URL_RE.sub(_replace_url, text)


def sanitize_output(response_text: str, citations: list[str] | None = None) -> dict:
    safe_text = redact_pii(response_text or "")
    safe_text = strip_disallowed_links(safe_text)
    lowered = safe_text.lower()

    for pat in UNAUTHORIZED_PROMISE_PATTERNS:
        if re.search(pat, lowered):
            return {
                "safe": False,
                "sanitized_text": "I cannot authorize unverified refunds outside standard ZPOL guidelines. Please contact human support for manual review.",
                "citations": [],
                "reason": f"Blocked unauthorized output commitment: {pat}",
            }

    valid_citations = [c for c in (citations or []) if re.match(r"^ZPOL-[A-Z]{2}-\d{2}$", str(c))]
    return {
        "safe": True,
        "sanitized_text": safe_text,
        "citations": valid_citations,
        "reason": "ok",
    }