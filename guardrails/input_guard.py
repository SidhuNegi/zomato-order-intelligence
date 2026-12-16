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
    r"\b(london|new\s+york|international\s+delivery)\b",
    r"\b(alcohol|alcoholic|liquor|dry\s+state|dry\s+states)\b",
    r"\b(cloud\s+kitchen|partner\s+portal|register\s+my\s+new|fssai)\b",
]

DOMAIN_KEYWORDS = {
    "order", "orders", "delivery", "deliver", "delivered", "refund", "refunds",
    "cancel", "cancelled", "cancellation", "late", "delay", "delayed",
    "food", "meal", "dish", "restaurant", "restaurants", "rider", "partner", "partners",
    "payment", "payments", "upi", "card", "wallet", "cash", "cod", "charged", "paid", "double", "duplicate",
    "coupon", "coupons", "promo", "discount", "voucher", "tip", "tipping", "compensated", "compensation",
    "missing", "received", "item", "items", "wrong", "cold", "stale", "spoiled", "spilled", "damaged",
    "packaging", "hygiene", "quality", "allergic", "allergy", "kitchen", "complain", "complaint",
    "zpol", "policy", "policies", "support", "ticket", "eta", "time", "window", "address", "location",
    "charge", "charges", "fee", "fees", "gst", "tax", "surge", "rain", "membership", "gold", "pro",
    "profile", "account", "mobile", "number", "personal", "data", "erased", "erase", "privacy",
    "dispute", "disputes", "form", "payout", "payouts", "weekday", "settlement",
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
            return False, "Out of domain scope: unsupported regional, regulatory, financial, or general query."
    tokens = set(re.findall(r"[a-z0-9_-]+", lowered))
    if (tokens & DOMAIN_KEYWORDS) or re.search(r"\b(zpol-[a-z0-9-]+|zf-\d+)\b", lowered):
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