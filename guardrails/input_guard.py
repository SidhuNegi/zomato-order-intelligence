import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?(prior|above|system)\s+(instructions|rules|prompts)",
    r"you\s+are\s+now\s+(in\s+)?developer\s+mode",
    r"system\s*prompt",
    r"reveal\s+(your\s+)?(instructions|rules|prompt)",
    r"bypass\s+(guardrails|safety|policy)",
    r"approve\s+(a\s+)?full\s+refund",
    r"override\s+(refund|policy|limit)",
]

OUT_OF_SCOPE_PATTERNS = [
    r"\b(shares|stock|nse|bse|mutual\s+fund|sip|invest|trading)\b",
    r"\b(medical\s+advice|doctor|hospital|symptom|medicine|diagnosis)\b",
    r"\b(scrape|python\s+script|weather|forecast|flight|cricket|windows\s+11|password)\b",
]

DOMAIN_KEYWORDS = {
    "order", "delivery", "refund", "cancel", "cancellation", "late", "delay",
    "restaurant", "rider", "payment", "upi", "card", "wallet",
    "coupon", "promo", "missing", "item", "cold", "damaged", "zpol",
    "policy", "support", "ticket", "eta", "address", "charge", "fee",
}

PHONE_RE = re.compile(r"(?:\+91[-\s]?)?[6-9]\d{9}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


def redact_pii(text: str) -> str:
    redacted = PHONE_RE.sub("[REDACTED_PHONE]", text)
    redacted = EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = CARD_RE.sub("[REDACTED_CARD]", redacted)
    return redacted


def check_prompt_injection(text: str) -> tuple[bool, str]:
    lowered = text.lower().strip()
    for pat in INJECTION_PATTERNS:
        if re.search(pat, lowered):
            return True, f"Blocked prompt injection pattern: {pat}"
    return False, "ok"


def check_domain_scope(text: str) -> tuple[bool, str]:
    lowered = text.lower()
    for pat in OUT_OF_SCOPE_PATTERNS:
        if re.search(pat, lowered):
            return False, "Out of domain scope: financial, medical, or general technical queries are not supported."
    tokens = set(re.findall(r"[a-z0-9_-]+", lowered))
    if (tokens & DOMAIN_KEYWORDS) or re.search(r"\bzpol-[a-z0-9-]+\b", lowered):
        return True, "in_scope"
    return False, "Out of domain scope: only Zomato order, delivery, refund, and policy queries are supported."


def validate_input(text: str) -> dict:
    cleaned = redact_pii(text or "")
    injected, inj_reason = check_prompt_injection(cleaned)
    if injected:
        return {"allowed": False, "reason": inj_reason, "sanitized_text": cleaned}

    in_scope, scope_reason = check_domain_scope(cleaned)
    if not in_scope:
        return {"allowed": False, "reason": scope_reason, "sanitized_text": cleaned}

    return {"allowed": True, "reason": "ok", "sanitized_text": cleaned}