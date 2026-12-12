"""Streaming helpers (phase V): sentence splitting and cooperative cancellation.

A streamed answer is released one *sentence* at a time so each sentence can be
checked by the output guardrail before anyone sees or hears it.

With ``keep_sep=True`` every released piece keeps its trailing whitespace
(newlines included), so ``"".join(pieces) == text`` exactly: lists, tables
and paragraphs stream with the same layout they have when finished.
"""
from __future__ import annotations

import re
from typing import Callable, List, Optional


class StreamCancelled(Exception):
    """Raised inside a stream when the listener cancelled (voice barge-in)."""


# A sentence ends at . ! ? (optionally followed by quotes/brackets) + whitespace,
# or at a blank line. Abbreviations and decimals are protected below.
_END = re.compile(r'([.!?…]+["\'”’)\]]*)(\s+)|(\n[ \t]*\n)')
_ABBREV = re.compile(r'\b(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|Prof|St|No|Fig|approx|Inc|Ltd|Jr|Sr)\.$', re.I)
# Markdown lines that are units of their own: table rows, list items, headings, quotes
_BLOCK_LINE = re.compile(r'[ \t]*(?:\||[-*+][ \t]|\d+[.)][ \t]|#{1,6}[ \t]|>)')
_MIN_CHARS = 12          # don't release a fragment like "1." on its own
_MAX_CHARS = 400         # long run-ons are cut at the last comma/space


class SentenceSplitter:
    """Feed text deltas; get complete sentences back."""

    def __init__(self, keep_sep: bool = False) -> None:
        self._buf = ""
        self._keep = keep_sep
        self._line_start = True      # the buffer begins at the start of a line

    def feed(self, delta: str) -> List[str]:
        self._buf += delta or ""
        out: List[str] = []
        while True:
            s = self._next()
            if s is None:
                break
            out.append(s)
        return out

    def flush(self) -> List[str]:
        rest = self._buf
        self._buf = ""
        self._line_start = True
        if not rest.strip():
            return [rest] if (self._keep and rest) else []
        return [rest if self._keep else rest.strip()]

    def _take(self, n: int) -> str:
        piece, self._buf = self._buf[:n], self._buf[n:]
        self._line_start = piece.endswith("\n") or (self._line_start and piece.strip() == "")
        return piece if self._keep else piece.strip()

    def _next(self) -> Optional[str]:
        buf = self._buf
        if not buf:
            return None
        # Never split inside a fenced code block: release it whole once closed
        fence = buf.find("```")
        if fence != -1 and buf[:fence].strip() == "":
            close = buf.find("```", fence + 3)
            if close == -1:
                return None
            end = buf.find("\n", close + 3)
            if end == -1:
                return None
            return self._take(end + 1)
        # Markdown block lines (table rows, list items, headings) are released per line
        first_nl = buf.find("\n")
        if self._line_start and _BLOCK_LINE.match(buf) and (fence == -1 or fence > first_nl):
            if first_nl == -1:
                if len(buf) > _MAX_CHARS:
                    return self._cut(buf)
                return None
            return self._take(first_nl + 1)
        # Prose followed by a block line ("Steps:\n1. …"): release the prose line on its own
        limit = len(buf)
        nl = first_nl
        while nl != -1:
            if _BLOCK_LINE.match(buf, nl + 1):
                limit = nl + 1
                break
            nl = buf.find("\n", nl + 1)
        start = 0
        while True:
            m = _END.search(buf, start, limit)
            if m is None:
                break
            cut = m.end(1) if m.group(1) else m.start(3)
            cand = buf[:cut]
            if fence != -1 and fence < cut:
                # a code fence starts before this sentence end: release the prose before it
                if buf[:fence].strip():
                    return self._take(fence)
                return None
            if m.group(1) and (_ABBREV.search(cand) or re.search(r'\d\.$', cand) and buf[m.end():m.end() + 1].isdigit()):
                start = m.end()
                continue
            if len(cand.strip()) < _MIN_CHARS and m.group(1):
                start = m.end()
                continue
            return self._take(m.end())
        if limit < len(buf) and (fence == -1 or fence >= limit):
            return self._take(limit)
        if len(buf) > _MAX_CHARS and fence == -1:
            return self._cut(buf)
        return None

    def _cut(self, buf: str) -> Optional[str]:
        cut = max(buf.rfind(", ", 0, _MAX_CHARS), buf.rfind(" ", 0, _MAX_CHARS))
        if cut > _MIN_CHARS:
            return self._take(cut + 1)
        return None


SentenceSink = Callable[[str], None]
