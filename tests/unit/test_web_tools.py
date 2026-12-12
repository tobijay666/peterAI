"""Unit tests for web search, URL fetching, and scholarly search tools."""

import os
from unittest.mock import MagicMock, patch
import pytest
from tools.web_tools import (
    _query_arxiv,
    _query_pubmed,
    _query_semantic_scholar,
    fetch_text,
    fetch_url,
    scholarly_search,
    web_search,
    web_search_results,
)


def _mock_ddgs(results):
    instance = MagicMock()
    instance.text.return_value = results
    cm = MagicMock()
    cm.__enter__.return_value = instance
    cm.__exit__.return_value = False
    return cm


def test_web_search_success_and_empty():
    rows = [
        {"title": "Python Docs", "href": "https://docs.python.org", "body": "Official documentation"},
        {"link": "https://example.com", "snippet": "Fallback keys"},
    ]
    with patch("ddgs.DDGS", return_value=_mock_ddgs(rows)):
        res = web_search("python", max_results=2)
    assert res.success is True
    assert "Title: Python Docs" in res.output
    assert "URL: https://docs.python.org" in res.output
    assert "Title: Untitled" in res.output
    assert "URL: https://example.com" in res.output

    with patch("ddgs.DDGS", return_value=_mock_ddgs([])):
        empty_res = web_search("nothing_here")
    assert empty_res.success is True
    assert "No web results found" in empty_res.output


def test_web_search_fallback_and_errors():
    """The DDG API failing falls back to DuckDuckGo's HTML page, parsed into real results.
    When both fail the tool says so plainly (success, no results) so the agent stops retrying."""
    ddg_html = (
        '<div><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpage">'
        'Example <b>Page</b></a><a class="result__snippet" href="#">A &amp; B snippet</a></div>'
    )
    with patch("ddgs.DDGS", side_effect=RuntimeError("ddgs blocked")):
        with patch("tools.web_tools.requests.get", return_value=MagicMock(status_code=200, text=ddg_html)):
            res = web_search("fallback query")
        assert res.success is True
        assert "Title: Example Page" in res.output
        assert "URL: https://example.org/page" in res.output
        assert "Snippet: A & B snippet" in res.output

        with patch("tools.web_tools.requests.get", return_value=MagicMock(status_code=503, text="")):
            res_http_err = web_search("fallback 503")
        assert res_http_err.success is True
        assert "No web results found" in res_http_err.output

        with patch("tools.web_tools.requests.get", side_effect=ConnectionError("offline")):
            res_net_err = web_search("fallback offline")
        assert res_net_err.success is True
        assert "No web results found" in res_net_err.output


def test_web_search_results_structured():
    rows = [
        {"title": "A", "href": "https://a.example", "body": "Body A"},
        {"title": "NoURL", "href": "", "body": "Skipped"},
        {"link": "https://b.example", "snippet": "Snippet B"},
    ]
    with patch("ddgs.DDGS", return_value=_mock_ddgs(rows)):
        out = web_search_results("test", max_results=3)
    assert out == [
        {"title": "A", "url": "https://a.example", "snippet": "Body A"},
        {"title": "Untitled", "url": "https://b.example", "snippet": "Snippet B"},
    ]

    with patch("ddgs.DDGS", side_effect=RuntimeError("boom")):
        assert web_search_results("test") == []


class _FakeResponse:
    """Stand-in for a streamed requests.Response used as a context manager."""

    def __init__(self, status=200, body=b"", ctype="text/html; charset=utf-8"):
        self.status_code = status
        self.headers = {"Content-Type": ctype}
        self.encoding = "utf-8"
        self.apparent_encoding = "utf-8"
        self._body = body

    def iter_content(self, size):
        for i in range(0, len(self._body), size):
            yield self._body[i:i + size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_url_and_fetch_text():
    """fetch_url returns extracted article text only - never raw HTML - and says why it failed."""
    article = "Main article. " * 30          # > 200 chars after extraction
    page = b"<html><head><title>News</title></head><body><p>x</p></body></html>"
    with patch("tools.web_tools.requests.get", return_value=_FakeResponse(body=page)):
        with patch("trafilatura.extract", return_value=article):
            res = fetch_url("https://example.com/article")
            assert fetch_text("https://example.com/article") == article.strip()
    assert res.success is True
    assert res.output == article.strip()

    # Too little extractable text: refused, and the raw HTML is not handed back instead
    with patch("tools.web_tools.requests.get", return_value=_FakeResponse(body=b"<html>" + b"X" * 6000 + b"</html>")):
        with patch("trafilatura.extract", return_value=None):
            res_empty = fetch_url("https://example.com/raw")
    assert res_empty.success is False
    assert "no article text" in res_empty.error
    assert res_empty.output == ""

    with patch("tools.web_tools.requests.get", return_value=_FakeResponse(status=403)):
        res_blocked = fetch_url("https://example.com/blocked")
    assert res_blocked.success is False
    assert "blocked" in res_blocked.error

    with patch("tools.web_tools.requests.get", side_effect=RuntimeError("timeout")):
        res_err = fetch_url("https://example.com/err")
        assert res_err.success is False
        assert "Failed to fetch URL" in res_err.error
        assert fetch_text("https://example.com/err") == ""

def test_scholarly_subqueries_and_aggregation():
    arxiv_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2401.00001</id>
        <published>2024-01-15T00:00:00Z</published>
        <title>Attention\nCheck</title>
        <summary>Summary text\nhere.</summary>
        <author><name>Alice Smith</name></author>
      </entry>
    </feed>"""

    s2_json = {
        "data": [
            {
                "title": "Semantic Paper",
                "authors": [{"name": "Bob Lee"}],
                "year": 2025,
                "url": "https://semanticscholar.org/paper/1",
                "abstract": None,
            }
        ]
    }
    pubmed_json = {"esearchresult": {"idlist": ["12345678"]}}

    with patch("tools.web_tools.requests.get", return_value=MagicMock(status_code=200, text=arxiv_xml)):
        arxiv_res = _query_arxiv("attention", 1)
    assert len(arxiv_res) == 1
    assert "[arXiv] Title: Attention Check" in arxiv_res[0]
    assert "Authors: Alice Smith" in arxiv_res[0]
    assert "Year: 2024" in arxiv_res[0]

    with patch("tools.web_tools.requests.get", return_value=MagicMock(status_code=200, json=lambda: s2_json)):
        s2_res = _query_semantic_scholar("attention", 1)
    assert len(s2_res) == 1
    assert "[SemanticScholar] Title: Semantic Paper" in s2_res[0]
    assert "Authors: Bob Lee" in s2_res[0]

    with patch("tools.web_tools.requests.get", return_value=MagicMock(status_code=200, json=lambda: pubmed_json)):
        pm_res = _query_pubmed("attention", 1)
    assert pm_res == ["[PubMed] PMID: 12345678\nURL: https://pubmed.ncbi.nlm.nih.gov/12345678/\n"]

    # Error resilience returns []
    with patch("tools.web_tools.requests.get", side_effect=ConnectionError("offline")):
        assert _query_arxiv("q", 1) == []
        assert _query_semantic_scholar("q", 1) == []
        assert _query_pubmed("q", 1) == []

    # Aggregation
    with patch("tools.web_tools._query_arxiv", return_value=["[arXiv] Paper 1"]), \
         patch("tools.web_tools._query_semantic_scholar", return_value=["[SemanticScholar] Paper 2"]), \
         patch("tools.web_tools._query_pubmed", return_value=["[PubMed] Paper 3"]):
        agg = scholarly_search("transformers", max_results=2)
    assert agg.success is True
    assert "[arXiv] Paper 1" in agg.output
    assert "[SemanticScholar] Paper 2" in agg.output
    assert "[PubMed] Paper 3" in agg.output

    with patch("tools.web_tools._query_arxiv", return_value=[]), \
         patch("tools.web_tools._query_semantic_scholar", return_value=[]), \
         patch("tools.web_tools._query_pubmed", return_value=[]):
        agg_empty = scholarly_search("zzzz_no_match")
    assert agg_empty.success is True
    assert "No scholarly articles found" in agg_empty.output


@pytest.mark.live
def test_live_web_tools_smoke():
    """Live web tools check (runs only when RUN_LIVE_TESTS=1)."""
    if os.getenv("RUN_LIVE_TESTS") != "1":
        pytest.skip("Set RUN_LIVE_TESTS=1 to run live network web tool tests")

    s_res = web_search("Python programming language", max_results=2)
    assert s_res.success is True
    assert s_res.output

    f_res = fetch_url("https://example.com")
    assert f_res.success is True
    assert "documentation examples" in f_res.output

    sch_res = scholarly_search("transformer attention", max_results=1)
    assert sch_res.success is True
    assert sch_res.output
