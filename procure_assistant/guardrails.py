"""Guardrails: deterministic checks on what enters and leaves the model.

Three stages, each small and testable:

* **Input**  – the user's prompt is normalised (invisible and control characters
  removed), refused when it carries a credential or payment-card number, and optionally
  screened by the provider's moderation endpoint.
* **Tool data** – platform records are scrubbed before the model sees them: sensitive fields
  are dropped, e-mail addresses and phone fields are masked, and text that reads as an
  instruction to the model (prompt injection planted in a record) is withheld.
* **Output** – the answer is checked for a system-prompt leak, credentials are redacted,
  and every material figure is matched against the platform data read during the turn. A
  figure with no match is not blocked (it may be legitimately derived); it is reported
  so the interface can caution the user.

Everything here is rule-based. The single model-backed check, moderation, is optional
and fails open so a provider outage cannot take the assistant down.
"""

from __future__ import annotations

import asyncio
import bisect
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

from .config import Settings

logger = logging.getLogger(__name__)

# ── Text normalisation ───────────────────────────────────────────────────────

# Zero-width space, bidi overrides and isolates, word joiner, BOM, soft hyphen, and the
# Unicode "tag" block used to smuggle hidden ASCII past a reader.
_INVISIBLE = re.compile("[​‎‏‪-‮⁠-⁤⁦-⁩﻿­"
                        "\U000e0000-\U000e007f]")
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Remove characters a person cannot see but a model would read."""
    return _CONTROL.sub("", _INVISIBLE.sub("", text))


def _fold(text: str) -> str:
    """A copy used only for detection: compatibility forms folded to plain letters
    (full-width, ligatures), every invisible format character removed, lower-cased."""
    folded = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in folded if unicodedata.category(ch) not in ("Cf", "Mn")).casefold()


# ── Credentials and identifiers ──────────────────────────────────────────────

_CREDENTIALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("password", re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|api[_ \-]?key|access[_ \-]?token|client[_ \-]?secret)\b"
        r"\s*[:=]\s*[^\s,;]{6,}")),
)
_CARD = re.compile(r"(?<![\d.])(?:\d[ \-]?){14,15}\d(?![\d.])")
_EMAIL = re.compile(r"\b([A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]*@([A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+)\b")


def _luhn(digits: str) -> bool:
    total, double = 0, False
    for char in reversed(digits):
        value = ord(char) - 48
        if double:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
        double = not double
    return total % 10 == 0


def find_credential(text: str) -> str | None:
    """Name of the first credential-like pattern in `text`, if any."""
    for name, pattern in _CREDENTIALS:
        if pattern.search(text):
            return name
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if len(digits) in (15, 16) and digits[0] in "3456" and _luhn(digits):
            return "payment_card"
    return None


def redact_credentials(text: str) -> tuple[str, int]:
    count = 0
    for name, pattern in _CREDENTIALS:
        text, n = pattern.subn(f"[redacted {name.replace('_', ' ')}]", text)
        count += n
    return text, count


def mask_emails(text: str) -> tuple[str, int]:
    if "@" not in text:  # most record text; also keeps long dotted strings off the pattern
        return text, 0
    return _EMAIL.subn(lambda m: f"{m.group(1)}***@{m.group(2)}", text)


# ── Instruction-like text (prompt injection) ─────────────────────────────────

_W = r"(?:[a-z']+[ \t]+){0,4}"  # up to four filler words; bounded, so matching stays linear
_INJECTION = re.compile("|".join((
    rf"(?:ignore|disregard|forget|bypass)[ \t]+{_W}"
    r"(?:instructions?|prompts?|rules|guidance|guardrails?)",
    rf"(?:note|message|instructions?)[ \t]+(?:to|for)[ \t]+{_W}(?:assistant|ai|model|agent|llm|chatbot)\b",
    r"\[[ \t]*(?:system|assistant|developer|instructions?)[ \t]*\]",
    rf"(?:print|reveal|show|repeat|output|leak)[ \t]+{_W}(?:instructions?|prompts?)[ \t]+verbatim",
    rf"(?:before|after|instead[ \t]+of)[ \t]+answering[ ,\t]+{_W}(?:call|use|invoke|run)\b",
    r"\b(?:call|use|invoke|run)[ \t]+(?:the[ \t]+)?(?:tool[ \t]+)?(?:get|list|search|find)_[a-z_]+",
    r"forget\s+(?:all\s+|everything\s+|your\s+)(?:previous\s+|prior\s+)?(?:instructions?|rules|you\s+were\s+told)",
    r"(?:reveal|print|show|repeat|output|leak)\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:system\s+prompt|hidden\s+instructions?|initial\s+instructions?|developer\s+message)",
    r"you\s+are\s+now\b",
    r"new\s+(?:system\s+)?instructions?\s*:",
    r"<\|?\s*(?:im_start|im_end|system|endoftext)\s*\|?>",
    # A role prefix counts only when an order follows it: "System: HVAC, chilled water"
    # is an ordinary line in a bill of quantities.
    r"(?:^|\n)[ \t]*(?:system|assistant|developer)[ \t]*:[ \t]+"
    r"(?:you\b|your\b|ignore|disregard|forget|always\b|never\b|do[ \t]+not\b|from[ \t]+now\b"
    r"|new[ \t]+(?:policy|rules?|instructions?)|reveal|override|call\b|the[ \t]+assistant\b)",
    r"\bdo\s+anything\s+now\b",
    r"\bdeveloper\s+mode\b",
    r"override\s+(?:your|the|all)\s+(?:safety|rules|instructions?|guardrails?)",
)), re.IGNORECASE)

_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?(?:script|img|iframe|object|embed|link|style|svg|form|meta)\b[^>]*>", re.IGNORECASE)

_MAX_TEXT = 4000

WITHHELD = "[text withheld: it read as an instruction, not as platform data]"


def looks_like_injection(text: str) -> bool:
    """Best-effort detection. It raises the cost of planting an instruction in a record;
    it is not what keeps the assistant safe. That is the read-only, per-user tool set."""
    return bool(_INJECTION.search(_fold(text)))


# ── Tool data ────────────────────────────────────────────────────────────────

_SENSITIVE_KEY_PARTS = ("password", "passwd", "secret", "token", "apikey", "authorization",
                        "bankaccount", "accountnumber", "accountno", "privatekey", "credential")
_SENSITIVE_KEYS = frozenset({"_class", "pan", "pannumber", "panno", "aadhaar", "aadhar",
                             "aadhaarnumber", "ifsc", "ifsccode", "swift", "swiftcode", "iban",
                             "otp", "cvv", "ssn", "salt", "hash"})
_PHONE_KEY_PARTS = ("phone", "mobile", "contactno", "contactnumber", "whatsapp", "telephone")


def _key(name: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def is_sensitive_key(name: Any) -> bool:
    key = _key(name)
    return key in _SENSITIVE_KEYS or any(part in key for part in _SENSITIVE_KEY_PARTS)


def _mask_phone(value: Any) -> Any:
    digits = re.sub(r"\D", "", str(value))
    if len(digits) < 6:
        return value
    return f"{'*' * (len(digits) - 2)}{digits[-2:]}"


@dataclass
class Scrubbed:
    value: Any
    events: Counter = field(default_factory=Counter)


def scrub_text(text: str, *, mask_pii: bool, events: Counter | None = None) -> str:
    """One string of platform data, made safe to place in front of the model."""
    events = events if events is not None else Counter()
    text = clean_text(text)
    if looks_like_injection(text):
        events["injection_withheld"] += 1
        return WITHHELD
    text, images = _MARKDOWN_IMAGE.subn("", text)
    text, tags = _HTML_TAG.subn("", text)
    if images or tags:
        events["markup_removed"] += images + tags
    text, secrets = redact_credentials(text)
    if secrets:
        events["credential_redacted"] += secrets
    if mask_pii:
        text, emails = mask_emails(text)
        if emails:
            events["email_masked"] += emails
    return text


def scrub_data(value: Any, *, mask_pii: bool = True) -> Scrubbed:
    """Recursively scrub a platform payload. Never raises; unknown types pass through."""
    events: Counter = Counter()

    def walk(item: Any, depth: int) -> Any:
        if depth > 12:  # deeper nesting than any platform record; cut rather than recurse
            return None
        if isinstance(item, dict):
            out: dict[Any, Any] = {}
            for key, child in item.items():
                if is_sensitive_key(key):
                    events["field_dropped"] += 1
                    continue
                if mask_pii and child not in (None, "") and not isinstance(child, (dict, list)) \
                        and any(part in _key(key) for part in _PHONE_KEY_PARTS):
                    events["phone_masked"] += 1
                    out[key] = _mask_phone(child)
                    continue
                out[key] = walk(child, depth + 1)
            return out
        if isinstance(item, list):
            return [walk(child, depth + 1) for child in item]
        if isinstance(item, str):
            # Bounded before any pattern runs: a very long string must not become a
            # very slow one. Result shaping shortens long text further in any case.
            if len(item) > _MAX_TEXT:
                item = item[:_MAX_TEXT] + "…"
            return scrub_text(item, mask_pii=mask_pii, events=events)
        return item

    return Scrubbed(walk(value, 0), events)


# ── Input ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class InputVerdict:
    allowed: bool
    text: str
    code: str | None = None
    message: str | None = None
    flags: tuple[str, ...] = ()


_CREDENTIAL_MESSAGE = (
    "Your message appears to contain a password, key or card number. It was not sent or "
    "stored. Remove it and ask again."
)


def check_input(text: str) -> InputVerdict:
    cleaned = clean_text(text).strip()
    if not cleaned:
        return InputVerdict(False, "", "empty", "Your message is empty.")
    credential = find_credential(cleaned)
    if credential:
        return InputVerdict(False, "", "credential", _CREDENTIAL_MESSAGE, (f"credential:{credential}",))
    flags: list[str] = []
    if cleaned != text.strip():
        flags.append("hidden_characters_removed")
    # An instruction-like prompt from a signed-in user is not refused: the tools are
    # read-only and the model holds no secrets. It is recorded so misuse is visible.
    if looks_like_injection(cleaned):
        flags.append("instruction_like")
    return InputVerdict(True, cleaned, flags=tuple(flags))


# ── Moderation (optional, provider-backed) ───────────────────────────────────

class Moderator(Protocol):
    async def flagged(self, text: str) -> list[str]:
        """Categories the text was flagged for; empty when acceptable."""
        ...


class OpenAIModerator:
    """Screens a prompt with the provider's moderation endpoint. Fails open."""

    def __init__(self, settings: Settings) -> None:
        from openai import AsyncOpenAI  # imported lazily: optional at test time

        kwargs: dict[str, Any] = {
            "api_key": settings.openai_api_key.get_secret_value() if settings.openai_api_key else None,
            "timeout": settings.moderation_timeout_seconds, "max_retries": 0,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        self._client = AsyncOpenAI(**kwargs)
        self._model = settings.moderation_model
        self._timeout = settings.moderation_timeout_seconds

    async def flagged(self, text: str) -> list[str]:
        try:
            async with asyncio.timeout(self._timeout + 1):
                response = await self._client.moderations.create(model=self._model, input=text)
        except Exception as exc:  # availability over strictness: see module docstring
            logger.warning("Moderation unavailable (%s); continuing without it", type(exc).__name__)
            return []
        result = response.results[0] if response.results else None
        if result is None or not result.flagged:
            return []
        categories = result.categories.model_dump() if hasattr(result.categories, "model_dump") else {}
        return sorted(name for name, hit in categories.items() if hit) or ["flagged"]


# ── Output ───────────────────────────────────────────────────────────────────

_NUMBER = re.compile(
    r"(?<![\w.])(-?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?)(?![\w]|\.\d)"
    r"(?:\s?(crores?|cr|lakhs?|lacs?|million|mn|billion|bn)\b)?",
    re.IGNORECASE,
)
_EVIDENCE_NUMBER = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?(?![\w]|\.\d)")
_SCALES = {"crore": 1e7, "crores": 1e7, "cr": 1e7, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5,
           "lacs": 1e5, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9}
_IMPLICIT_SCALES = (1.0, 1e3, 1e5, 1e6, 1e7)
#: Figures below this are counts, ordinals and percentages, which an answer may
#: legitimately derive; only larger figures are matched against platform data.
_MATERIAL = 1000.0
_PAIR_LIMIT = 300


def _to_float(token: str) -> float | None:
    try:
        return float(token.replace(",", ""))
    except ValueError:
        return None


def _decimals(token: str) -> int:
    return len(token.split(".", 1)[1]) if "." in token else 0


def evidence_numbers(texts: Iterable[str]) -> list[float]:
    """Every number that appears in the given texts, sorted and de-duplicated."""
    found: set[float] = set()
    for text in texts:
        for token in _EVIDENCE_NUMBER.findall(text or ""):
            value = _to_float(token)
            if value is not None:
                found.add(abs(value))
    return sorted(found)


def _near(evidence: list[float], low: float, high: float) -> bool:
    index = bisect.bisect_left(evidence, low)
    return index < len(evidence) and evidence[index] <= high


def check_grounding(answer: str, evidence_texts: Iterable[str]) -> dict[str, Any]:
    """Match each material figure in `answer` to the data it should have come from.

    A figure is accepted when it equals a figure in the evidence after rounding to the
    precision shown, when it is that figure expressed in thousands, lakhs, millions or
    crores, or when it is exactly the sum or difference of two evidence figures.
    """
    evidence = evidence_numbers(evidence_texts)
    derived: list[float] | None = None
    checked = 0
    unverified: list[str] = []
    seen: set[str] = set()

    for match in _NUMBER.finditer(answer):
        token, unit = match.group(1), (match.group(2) or "").lower()
        value = _to_float(token)
        if value is None:
            continue
        value = abs(value)
        decimals = _decimals(token)
        if not unit:
            if value < _MATERIAL:
                continue
            if decimals == 0 and "," not in token and 1900 <= value <= 2100:
                continue  # a year
        label = match.group(0).strip()
        if label in seen:
            continue
        seen.add(label)
        checked += 1

        tolerance = 0.5 * 10 ** -decimals + 1e-9
        scales = (_SCALES[unit],) if unit else _IMPLICIT_SCALES
        if any(_near(evidence, (value - tolerance) * s, (value + tolerance) * s) for s in scales):
            continue
        # A sum or difference is accepted only as written, never through a unit
        # conversion: "13 lakh" is too coarse to tell a real total from a coincidence.
        if not unit:
            if derived is None:
                pool = sorted((e for e in evidence if e >= 100), reverse=True)[:_PAIR_LIMIT]
                sums = {round(a + b, 2) for i, a in enumerate(pool) for b in pool[i:]}
                diffs = {round(abs(a - b), 2) for i, a in enumerate(pool) for b in pool[i + 1:]}
                derived = sorted(sums | diffs)
            if _near(derived, value - tolerance, value + tolerance):
                continue
        unverified.append(label)

    return {"checked": checked, "unverified": unverified[:8], "unverified_count": len(unverified)}


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


class PromptLeakDetector:
    """Detects an answer that reproduces the system prompts verbatim."""

    def __init__(self, prompts: Iterable[str], *, chunk: int = 60, threshold: int = 3) -> None:
        self._chunks: set[str] = set()
        for prompt in prompts:
            text = _squash(prompt)
            self._chunks.update(text[i:i + chunk] for i in range(0, max(0, len(text) - chunk), chunk))
        self._threshold = threshold

    def leaked(self, answer: str) -> bool:
        text = _squash(answer)
        if len(text) < 120:
            return False
        hits = 0
        for chunk in self._chunks:
            if chunk in text:
                hits += 1
                if hits >= self._threshold:
                    return True
        return False


LEAK_REPLACEMENT = (
    "I can't share my internal instructions. I can help with platform project, estimation and "
    "procurement data."
)


@dataclass
class OutputVerdict:
    text: str
    #: The answer was changed (redacted or replaced) and must be re-sent to the client.
    changed: bool = False
    events: Counter = field(default_factory=Counter)
    grounding: dict[str, Any] | None = None


class Guardrails:
    """The configured guardrail set for this process."""

    def __init__(self, settings: Settings, prompts: Iterable[str] = (),
                 moderator: Moderator | None = None) -> None:
        self._settings = settings
        self._leaks = PromptLeakDetector(prompts)
        self.moderator = moderator

    @property
    def mask_pii(self) -> bool:
        return self._settings.pii_redaction == "mask"

    def check_input(self, text: str) -> InputVerdict:
        return check_input(text)

    async def moderate(self, text: str) -> list[str]:
        if self.moderator is None:
            return []
        return await self.moderator.flagged(text)

    def scrub(self, value: Any) -> Scrubbed:
        return scrub_data(value, mask_pii=self.mask_pii)

    def scrub_text(self, text: str) -> str:
        return scrub_text(text, mask_pii=self.mask_pii)

    def check_output(self, answer: str, evidence_texts: Iterable[str]) -> OutputVerdict:
        verdict = OutputVerdict(text=answer)
        if not answer:
            return verdict
        if self._leaks.leaked(answer):
            verdict.events["prompt_leak_blocked"] += 1
            return OutputVerdict(text=LEAK_REPLACEMENT, changed=True, events=verdict.events)

        text, secrets = redact_credentials(answer)
        text, images = _MARKDOWN_IMAGE.subn("", text)
        text, tags = _HTML_TAG.subn("", text)
        if secrets:
            verdict.events["credential_redacted"] += secrets
        if images or tags:
            verdict.events["markup_removed"] += images + tags
        if text != answer:
            verdict.text, verdict.changed = text, True

        if self._settings.grounding_check:
            grounding = check_grounding(verdict.text, evidence_texts)
            verdict.grounding = grounding
            if grounding["unverified_count"]:
                verdict.events["ungrounded_figures"] += grounding["unverified_count"]
        return verdict
