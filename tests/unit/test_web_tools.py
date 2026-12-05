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
    with patch("ddgs.DDGS", side_effect=RuntimeError("ddgs blocked")):
        with patch("tools.web_tools.requests.get", return_value=MagicMock(status_code=200, text="<html>ok</html>")):
            res = web_search("fallback query")
        assert res.success is True
        assert "HTML response length: 15" in res.output

        with patch("tools.web_tools.requests.get", return_value=MagicMock(status_code=503, text="")):
            res_http_err = web_search("fallback 503")
        assert res_http_err.success is False
        assert "ddgs blocked" in res_http_err.error

        with patch("tools.web_tools.requests.get", side_effect=ConnectionError("offline")):
            res_net_err = web_search("fallback offline")
        assert res_net_err.success is False
        assert "Web search failed" in res_net_err.error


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


def test_fetch_url_and_fetch_text():
    with patch("trafilatura.fetch_url", return_value="<html><body><p>Main article</p></body></html>"):
        with patch("trafilatura.extract", return_value="Main article"):
            res = fetch_url("https://example.com/article")
    assert res.success is True
    assert res.output == "Main article"

    # When trafilatura.fetch_url returns None, falls back to requests.get;
    # when trafilatura.extract returns None, falls back to downloaded[:5000].
    long_html = "X" * 6000
    with patch("trafilatura.fetch_url", return_value=None):
        with patch("tools.web_tools.requests.get", return_value=MagicMock(text=long_html)):
            with patch("trafilatura.extract", return_value=None):
                res_fb = fetch_url("https://example.com/raw")
                assert res_fb.success is True
                assert len(res_fb.output) == 5000

    with patch("trafilatura.fetch_url", return_value=""):
        with patch("tools.web_tools.requests.get", return_value=MagicMock(text="")):
            with patch("trafilatura.extract", return_value=""):
                res_empty = fetch_url("https://example.com/empty")
                assert res_empty.success is True
                assert res_empty.output == "No content extracted."

    with patch("trafilatura.fetch_url", side_effect=RuntimeError("timeout")):
        res_err = fetch_url("https://example.com/err")
        assert res_err.success is False
        assert "Failed to fetch URL" in res_err.error
        assert fetch_text("https://example.com/err") == ""

    with patch("trafilatura.fetch_url", return_value="<p>hi</p>"):
        with patch("trafilatura.extract", return_value="hi"):
            assert fetch_text("https://example.com/ok") == "hi"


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
