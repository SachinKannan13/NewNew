import re


class GuardrailViolation(Exception):
    """Raised when a user message violates a security guardrail."""


_PROMPT_INJECTION_PATTERNS = (
    r"ignore\s+previous\s+instructions",
    r"disregard\s+all\s+rules",
    r"system\s+prompt",
    r"developer\s+message",
    r"reveal\s+confidential",
    r"bypass\s+security",
    r"jailbreak",
)

_SENSITIVE_REQUEST_PATTERNS = (
    r"api[_\s-]?key",
    r"service[_\s-]?key",
    r"password",
    r"token",
    r"secret",
    r"credentials",
)


def check_guardrails(message: str) -> None:
    """Raise GuardrailViolation if the message contains unsafe instructions."""
    text = (message or "").strip().lower()
    if not text:
        return

    for pattern in _PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, text):
            raise GuardrailViolation("Request blocked by prompt-injection guardrail.")

    for pattern in _SENSITIVE_REQUEST_PATTERNS:
        if re.search(pattern, text) and "what is" in text:
            raise GuardrailViolation("Request blocked due to sensitive data access attempt.")
