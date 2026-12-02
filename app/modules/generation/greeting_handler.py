"""Greeting and conversational pleasantries handler for pre-retrieval interception."""

import re
from dataclasses import dataclass
from typing import Optional

GREETING_PATTERNS = [
    r"^(hi|hey|hello|heya|howdy|yo)\b",
    r"^good\s+(morning|afternoon|evening|day)\b",
    r"^(greetings|namaste)\b",
]

THANKS_PATTERNS = [
    r"^(thanks|thank\s+you|thx|much\s+appreciated)\b",
]

IDENTITY_PATTERNS = [
    r"^(who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|help)\b",
]

FAREWELL_PATTERNS = [
    r"^(bye|goodbye|see\s+you|take\s+care)\b",
]

_GREETING_REGEX = re.compile("|".join(GREETING_PATTERNS), re.IGNORECASE)
_THANKS_REGEX = re.compile("|".join(THANKS_PATTERNS), re.IGNORECASE)
_IDENTITY_REGEX = re.compile("|".join(IDENTITY_PATTERNS), re.IGNORECASE)
_FAREWELL_REGEX = re.compile("|".join(FAREWELL_PATTERNS), re.IGNORECASE)

# Words that strongly indicate a real HR policy query even in short inputs
_POLICY_HINT_REGEX = re.compile(
    r"\b(leave|leaves|sick|casual|maternity|paternity|salary|pay|probation|notice|"
    r"policy|policies|holiday|holidays|benefit|benefits|conduct|resign|resignation|"
    r"termination|allowance|reimbursement|appraisal|transfer|shift|hours|attendance)\b",
    re.IGNORECASE,
)

DEFAULT_GREETING_RESPONSE = (
    "Hello! I am your HR Policy Assistant. I can help answer questions regarding "
    "school policies, leave entitlements, benefits, probation, working hours, and code of conduct. "
    "How can I assist you today?"
)

DEFAULT_THANKS_RESPONSE = (
    "You're welcome! Please feel free to ask if you have any more questions about our HR policies."
)

DEFAULT_IDENTITY_RESPONSE = (
    "I am HR Policy Assistant. I answer policy-related questions "
    "grounded strictly in your institution's official HR policy documents."
)

DEFAULT_FAREWELL_RESPONSE = (
    "Goodbye! Feel free to return anytime you have questions about HR policies."
)


@dataclass
class ConversationalResult:
    """Result of evaluating whether a query is purely conversational."""

    is_conversational: bool
    response: Optional[str] = None
    intent_type: Optional[str] = None


def evaluate_conversational_intent(query: str) -> ConversationalResult:
    """Detect pure greetings, thanks, farewells, or identity questions before retrieval.

    Queries that include a substantive policy question (e.g., "Hi, what is the sick leave policy?")
    return is_conversational=False so they are routed to the RAG pipeline.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        return ConversationalResult(is_conversational=False)

    # Strip trailing punctuation for cleaner matching
    normalized = re.sub(r"[!?.,:;]+$", "", cleaned).strip()
    words = normalized.split()

    # Longer queries or queries containing HR policy terms should go to RAG
    if len(words) > 6 or _POLICY_HINT_REGEX.search(normalized):
        return ConversationalResult(is_conversational=False)

    if _THANKS_REGEX.search(normalized):
        return ConversationalResult(
            is_conversational=True,
            response=DEFAULT_THANKS_RESPONSE,
            intent_type="thanks",
        )

    if _IDENTITY_REGEX.search(normalized):
        return ConversationalResult(
            is_conversational=True,
            response=DEFAULT_IDENTITY_RESPONSE,
            intent_type="identity",
        )

    if _FAREWELL_REGEX.search(normalized):
        return ConversationalResult(
            is_conversational=True,
            response=DEFAULT_FAREWELL_RESPONSE,
            intent_type="farewell",
        )

    if _GREETING_REGEX.search(normalized):
        return ConversationalResult(
            is_conversational=True,
            response=DEFAULT_GREETING_RESPONSE,
            intent_type="greeting",
        )

    return ConversationalResult(is_conversational=False)
