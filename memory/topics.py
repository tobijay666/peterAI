"""Keyword topic keys for chat turns (used by the learning service and consolidation)."""
from __future__ import annotations

import re
from typing import Dict


_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "do", "does", "did", "have", "has", "had", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need",
    "how", "what", "when", "where", "why", "who", "which",
    "i", "you", "he", "she", "it", "we", "they", "me", "him",
    "her", "us", "them", "my", "your", "his", "its", "our", "their",
    "this", "that", "these", "those", "and", "or", "but", "so",
    "for", "of", "to", "in", "on", "at", "by", "from", "with",
    "about", "please", "help", "tell", "explain", "give", "make",
    "get", "let", "want", "need", "like", "just", "also", "very",
    "much", "more", "most", "some", "any", "all", "no", "not",
    "peter", "ai",
}


def _stopwords() -> set:
    """This list plus the entity resolver's (question words without apostrophes such as
    'whats', describing words such as 'known', 'into'): one vocabulary for 'not a topic'."""
    try:
        from memory.entity_resolver import _STOP as _RESOLVER_STOP
        return _STOP | {w.replace("'", "") for w in _RESOLVER_STOP}
    except Exception:
        return _STOP


def _extract_topic(text: str) -> str:
    """Return a normalised 1-3 word topic key, or '' if extraction fails."""
    words = re.findall(r"[a-zA-Z]+", text.lower())
    stop = _stopwords()
    keywords = [w for w in words if w not in stop and len(w) > 3]
    if not keywords:
        return ""
    # Use up to 2 most frequent keywords as the topic key
    freq: Dict[str, int] = {}
    for w in keywords:
        freq[w] = freq.get(w, 0) + 1
    top = sorted(freq, key=lambda w: -freq[w])[:2]
    return " ".join(sorted(top))
