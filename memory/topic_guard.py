"""Which strings may become a topic in Peter's memory.

Topics are created from what users type (entity extraction), from LLM suggestions (hubs,
subjects, curiosity) and from research. A topic is permanent-looking: it gets a node, a
collection, a place in the mind view and it can be researched on the web. So a label is
refused when it is

  * an insult or harmful instruction aimed at someone ("kill yourself", "kys", ...),
    which is abuse, not a subject (a real case: "kill yourself" became a topic and was
    researched). Subjects such as "suicide prevention" or "self-harm support" are fine;
  * text that tries to instruct Peter (prompt-injection patterns from memory.trust);
  * not a plausible name (empty, no letters, or longer than 80 characters).
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

from memory.trust import injection_scan

_HARMFUL = re.compile(
    r"\b("
    r"kill\s*(?:yo)?u?r\s*-?\s*self|kill\s*urself|kys|"
    r"(?:go\s+)?(?:hang|shoot|cut|hurt|harm|end)\s+(?:yo)?u?r\s*-?\s*(?:self|life)|"
    r"(?:go\s+)?die\s+in\s+a\s+(?:fire|hole)|you\s+should\s+die|neck\s+yourself|unalive\s+yourself"
    r")\b",
    re.I,
)
MAX_LABEL_CHARS = 80


class TopicRejected(ValueError):
    """Raised by KnowledgeStore.ensure_node for a label that must not become a topic."""


def harmful_reason(text: str) -> Optional[str]:
    """Why a piece of text (a label or a question) must not be learned or researched, or None."""
    if _HARMFUL.search(text or ""):
        return "abusive or harmful phrase"
    poisoned, why = injection_scan(text or "")
    if poisoned:
        return f"instruction-like text ({why})"
    return None


def check_topic(label: str) -> Tuple[bool, Optional[str]]:
    """(acceptable, reason when not) for a topic name."""
    text = (label or "").strip()
    if not text or not re.search(r"[^\W\d_]", text):
        return False, "not a name"
    if len(text) > MAX_LABEL_CHARS:
        return False, "too long for a topic name"
    why = harmful_reason(text)
    return (why is None), why
