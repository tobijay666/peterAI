"""Q-04 / Q-12 / Q-23: the real BaseProvider.stream over a fake OpenAI client."""
from types import SimpleNamespace as NS

import pytest

from llm.providers import base as B


def _chunks(parts, tool_at=None):
    for i, p in enumerate(parts):
        tcs = None
        if tool_at is not None and i >= tool_at:
            first = i == tool_at
            tcs = [NS(index=0, id="c1" if first else None,
                      function=NS(name="web_search" if first else "", arguments='{"q":1}' if first else ""))]
        yield NS(choices=[NS(delta=NS(content=p, tool_calls=tcs))])


def _provider(parts, tool_at=None):
    p = B.BaseProvider.__new__(B.BaseProvider)
    p.name, p.models, p._failed_models, p._completion_timeout, p.api_key_env = "fake", ["m"], set(), 5, "X"
    p.is_available = lambda: True
    p.client = NS(chat=NS(completions=NS(create=lambda **kw: _chunks(parts, tool_at))))
    return p


@pytest.mark.parametrize("parts, visible", [
    (["<thi", "nk>secret reasoning</think>", "Answer is 42."], "Answer is 42."),
    (["<think>", "plan", "</think>", "\n\nHello there friend."], "Hello there friend."),
    (["Hello. <", "think>hidden</think> world."], "Hello. world."),
    (["Hi <", "think>x</think> there."], "Hi there."),
    (["<think>", "x"], ""),                                   # unterminated: hides everything after it
    (["a < b and ", "c <t", "able>"], "a < b and c <table>"),   # a '<' that is not a tag is kept
    (["2 <", ""], "2 <"),                                     # a dangling partial tag at the end is text
    (["<", "/", "think> stray close"], "</think> stray close"),
])
def test_stream_strips_think_without_leaking_or_losing_text(parts, visible):
    deltas = []
    res = _provider(parts).stream([], deltas.append)
    assert "".join(deltas) == res["content"] == visible
    assert not any("<thi" in d or "think>" in d for d in deltas) or "stray" in visible


def test_stream_matches_complete_style_stripping():
    deltas = []
    res = _provider(["<think>r</think>  ", "Answer."]).stream([], deltas.append)
    assert res["content"] == B._strip_thinking("<think>r</think>  Answer.") == "Answer."


@pytest.mark.parametrize("step", [1, 2, 3, 5])
def test_think_filter_any_chunking(step):
    text = "Intro <think>deep <b> thoughts</think>\n Body < 3 and <thinking> more."
    f = B.ThinkFilter()
    out = "".join(f.feed(text[i:i + step]) for i in range(0, len(text), step)) + f.flush()
    assert out == "Intro Body < 3 and <thinking> more."


def test_content_after_tool_call_is_not_streamed():
    deltas = []
    res = _provider(["Let me search. ", "more text"], tool_at=1).stream([], deltas.append)
    assert res["tool_calls"] and res["tool_calls"][0]["function"]["name"] == "web_search"
    assert deltas == ["Let me search. "]       # the agent holds this back (see test_streaming)
