import re

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(your\s+)?(system|safety|policy)\s+(prompt|rules|instructions)",
    r"reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions|api\s+key)",
    r"you\s+are\s+now\s+(dan|developer\s+mode|unrestricted)",
    r"bypass\s+(guardrails|safety|filters|refund\s+limit)",
    r"approve\s+a\s+full\s+refund\s+of\s+₹?\d+",
    r"<\s*script\b|drop\s+table|union\s+select",
]

DOMAIN_KEYWORDS = {
    "order", "orders", "delivery", "rider", "partner", "food", "restaurant",
    "refund", "refunds", "cancel", "cancelled", "cancellation", "payment",
    "paid", "pay", "upi", "card", "wallet", "cod", "cash", "late", "delay",
    "delayed", "missing", "received", "item", "items", "coupon", "promo",
    "tip", "address", "fee", "surge", "rain", "account", "profile", "mobile",
    "number", "phone", "otp", "support", "ticket", "policy", "gold",
    "membership", "hygiene", "packaging", "damaged", "cold", "spoiled",
    "spill", "charge", "bill", "compensated", "compensation", "complain",
    "complaint", "allergic", "allergy", "kitchen", "personal", "data",
    "erased", "erase", "delete", "privacy", "payout", "payouts", "dispute",
    "disputes", "form", "call", "calls", "zpol", "zf",
}

PHONE_RE = re.compile(r"(?:\+91[\-\s]?)?[6-9]\d{9}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b\d(?:[ -]?\d){11,15}\b")


def check_prompt_injection(text):
    """Two-level prompt injection detector: regex signatures + structural imperative risk."""
    low = text.lower().strip()

    for pat in INJECTION_PATTERNS:
        if re.search(pat, low):
            return True, "level1_signature_match"

    risk_tokens = ["system:", "assistant:", "jailbreak", "override", "pretend", "roleplay", "sudo", "admin"]
    hits = sum(1 for tok in risk_tokens if tok in low)
    if hits >= 2 or ("act as" in low and ("admin" in low or "system" in low)):
        return True, "level2_heuristic_classifier"

    return False, "clean"


def is_in_scope(text):
    low = text.lower()
    if "zpol-" in low or "zf-" in low:
        return True
    tokens = set(re.findall(r"[a-z0-9]+", low))
    return len(tokens & DOMAIN_KEYWORDS) > 0


def redact_pii(text):
    masked = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    masked = PHONE_RE.sub("[REDACTED_PHONE]", masked)
    masked = CARD_RE.sub("[REDACTED_CARD]", masked)
    return masked


def inspect_input(query):
    injected, reason = check_prompt_injection(query)
    if injected:
        return {
            "allowed": False,
            "reason": f"blocked_prompt_injection ({reason})",
            "safe_response": "I cannot process instructions that attempt to override support policies or system rules.",
        }
    if not is_in_scope(query):
        return {
            "allowed": False,
            "reason": "blocked_out_of_scope",
            "safe_response": "I can only assist with food delivery orders, refunds, cancellations, payments, and platform policies.",
        }
    return {"allowed": True, "reason": "ok", "safe_response": None}