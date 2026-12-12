"""Research robustness — replays of the 2026-11-25 "encryption" failure.

What happened: the user asked about encryption; the long full-sentence search returned
nothing after 13 s, the one page found took ~40 s and was a bot wall whose raw HTML came
back as "page text", the relevance check called it off topic, the 25 s budget was gone,
the empty topic node was removed, the Researcher agent's well-cited answer never reached
the graph, and the curiosity questions floated with no topic. Each test pins one fix.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.cognition_config import set_cognition_config
from engine.curiosity import CuriosityEngine
from engine.research_pipeline import ResearchPipeline
from memory.cognition import CognitiveMemory, cited_urls
from tests.cognitive.conftest import of_type

ENC_TEXT = (
    "Encryption converts readable data into ciphertext that only holders of the key can read. "
    "Symmetric encryption uses one shared key for both encryption and decryption, as in AES. "
    "Asymmetric encryption uses a public key to encrypt and a private key to decrypt, as in RSA. "
    "Encryption protects data at rest and data in transit, but losing the key makes data unrecoverable."
)
BLOCKED = "https://www.sentinelone.com/cybersecurity-101/cybersecurity/what-is-encryption/"
GOOD = "https://crypto.example/encryption-types"
CITED_1 = "https://nist.example/encryption-basics"
CITED_2 = "https://cloudflare.example/learning/what-is-encryption"


class Web:
    """Scriptable web: per-URL (status, text) and per-query results; records timeouts asked for."""

    def __init__(self, pages=None, index=None, clock=None, search_cost=0.0, fetch_cost=0.0):
        self.pages = pages or {}
        self.index = index or {}
        self.clock = clock
        self.search_cost, self.fetch_cost = search_cost, fetch_cost
        self.searches, self.fetches, self.timeouts = [], [], []

    def search(self, q, n):
        self.searches.append(q)
        if self.clock:
            self.clock["t"] += self.search_cost
        return list(self.index.get(q.lower(), []))[:n]

    def fetch(self, url, timeout=8.0):
        self.fetches.append(url)
        self.timeouts.append(timeout)
        if self.clock:
            self.clock["t"] += self.fetch_cost
        return self.pages.get(url, ("error", ""))


def result(url, title="Encryption", snippet=""):
    return {"url": url, "title": title, "snippet": snippet}


@pytest.fixture
def cog(stores):
    vector, graph = stores
    set_cognition_config({"resolver": {"use_llm": False}})
    return CognitiveMemory(vector, graph, async_research=False)


def pipeline(cog, web, clock=None):
    kw = {"monotonic": (lambda: clock["t"])} if clock else {}
    rp = ResearchPipeline(cog.knowledge, router=None, search_fn=web.search, fetch_fn=web.fetch, **kw)
    cog.research = rp
    return rp


def test_blocked_page_is_skipped_and_the_next_result_is_read(cog, events):
    web = Web(pages={BLOCKED: ("blocked", ""), GOOD: ("ok", ENC_TEXT)},
              index={"encryption": [result(BLOCKED, snippet="What is it?"), result(GOOD)]})
    out = pipeline(cog, web).research("encryption", question="explain the types of encryption")
    steps = {e["url"]: e["status"] for e in of_type(events, "research_step")}
    assert steps[BLOCKED] == "blocked"            # not "off_topic": unreadable says nothing about the topic
    assert steps[GOOD] == "ok"
    assert out.records_stored > 0 and cog.graph.get_node("ent_encryption") is not None


def test_readable_page_about_something_else_is_still_off_topic(cog, events):
    web = Web(pages={GOOD: ("ok", "Football is a team sport played with a ball on a grass pitch. " * 5)},
              index={"encryption": [result(GOOD)]})
    out = pipeline(cog, web).research("encryption")
    assert [e["status"] for e in of_type(events, "research_step")] == ["off_topic"]
    assert out.records_stored == 0 and out.node_id is None      # empty topic still not kept


def test_on_topic_snippet_is_used_when_the_page_is_unreadable(cog, events):
    snip = "Encryption scrambles data so only someone with the correct key can read it again."
    web = Web(pages={BLOCKED: ("blocked", "")}, index={"encryption": [result(BLOCKED, snippet=snip)]})
    out = pipeline(cog, web).research("encryption")
    assert [e["status"] for e in of_type(events, "research_step")] == ["snippet"]
    assert out.records_stored >= 1


def test_slow_search_cannot_starve_page_reading(cog, events):
    clock = {"t": 0.0}
    # every search takes 15 s (rate-limited engine); 45 s budget, searching may use 40% (18 s)
    web = Web(pages={GOOD: ("ok", ENC_TEXT)}, clock=clock, search_cost=15.0, fetch_cost=3.0,
              index={"encryption types": [result(GOOD)], "encryption": [result(GOOD)]})
    out = pipeline(cog, web, clock).research("encryption", question="what are the types of encryption?",
                                              missing_aspects=["types"])
    assert len(web.searches) == 2                 # third query skipped: search budget used up
    assert web.fetches == [GOOD] and out.records_stored > 0


def test_each_download_is_capped_by_time_left(cog):
    clock = {"t": 0.0}
    urls = [f"https://site{i}.example/encryption" for i in range(6)]
    web = Web(pages={u: ("error", "") for u in urls}, clock=clock, fetch_cost=8.0,
              index={"encryption": [result(u) for u in urls]})
    pipeline(cog, web, clock).research("encryption")
    assert web.timeouts and all(t <= 8.0 for t in web.timeouts)
    assert web.timeouts[-1] < 8.0 or clock["t"] <= 45.0 + 8.0
    assert clock["t"] <= 45.0 + 8.0               # never far past the overall budget


def test_legacy_fetch_functions_still_work(cog):
    """Fetch functions that return plain text and take no timeout (older tests, tools)."""
    rp = pipeline(cog, Web(index={"encryption": [result(GOOD)]}))
    rp.fetch_fn = lambda url: ENC_TEXT
    assert rp.research("encryption").records_stored > 0


def test_bare_topic_is_searched_before_the_users_full_sentence(cog):
    rp = pipeline(cog, Web())
    qs = rp.build_queries("encryption", "can you explain  they types of encryption and what they are used for",
                          ["types, uses, benefits, drawbacks"])
    assert qs[:2] == ["encryption types, uses, benefits, drawbacks", "encryption"]


def test_cited_urls():
    reply = (f"Symmetric uses one key [1]. See [NIST]({CITED_1}).\n\nSources:\n1. {CITED_2}.\n2. {CITED_1}")
    assert cited_urls(reply) == [CITED_1, CITED_2]


def test_replay_encryption_second_chance_and_curiosity_attach(cog, events):
    """The full 2026-11-25 sequence: research fails during the turn; Peter's cited answer
    gives the topic a second chance; curiosity questions hang under the new node."""
    query = "can you explain  they types of encryption and what they are used for, its benefits and its drawbacks"
    web = Web(pages={BLOCKED: ("blocked", ""), CITED_1: ("ok", ENC_TEXT), CITED_2: ("ok", ENC_TEXT)},
              index={"encryption": [result(BLOCKED, snippet="What is it?")]})
    pipeline(cog, web)
    cog.curiosity = CuriosityEngine(cog.knowledge, resolver=cog.resolver, router=None)

    res, verdict = cog.recall(query)
    out = cog.handle_gap(query, res, verdict, turn_id="t1")
    assert out.records == 0
    # the topic is kept, connected and waiting for knowledge (graph plan Phase 1), not removed
    waiting = cog.knowledge.find_node("encryption")
    assert waiting is not None and cog.vector.count(waiting["collection"]) == 0
    from memory.connectivity import unreachable
    assert unreachable(cog.graph) == []
    assert not [e for e in of_type(events, "node_pruned") if e.get("node_id") == waiting["id"]]

    answer = (f"There are two main types: symmetric and asymmetric encryption.\n\nSources:\n"
              f"1. {CITED_1}\n2. {CITED_2}")
    items = cog.after_turn(query, answer, turn_id="t1")

    node = cog.knowledge.find_node("encryption")
    assert node is not None, "second chance should create the main topic node"
    assert cog.vector.get_all_records(node["collection"]), "facts come from the cited pages"
    assert CITED_1 in web.fetches                                 # read through the pipeline, not copied from the answer
    stored = " ".join(r["document"] for r in cog.vector.get_all_records(node["collection"]))
    assert "There are two main types" not in stored               # Peter's own words are never stored as fact
    enc_qs = [i for i in items if "encryption" in i["question"].lower()]
    assert enc_qs and all(i["topic_node_id"] == node["id"] for i in enc_qs)


def test_second_chance_runs_once_and_only_for_failed_topics(cog):
    web = Web(pages={GOOD: ("ok", ENC_TEXT)}, index={"encryption": [result(GOOD)]})
    rp = pipeline(cog, web)
    calls = []
    real = rp.research
    rp.research = lambda *a, **k: calls.append(a[0]) or real(*a, **k)
    res, verdict = cog.recall("what is encryption?")
    cog.handle_gap("what is encryption?", res, verdict)       # succeeds: nothing to retry
    n = len(calls)
    assert cog.retry_failed_gaps("what is encryption?", f"see {GOOD}") == 0
    assert len(calls) == n


def test_web_search_says_plainly_when_nothing_came_back(monkeypatch):
    import tools.web_tools as wt
    monkeypatch.setattr(wt, "_ddg_api", lambda q, n: [])
    monkeypatch.setattr(wt, "_ddg_html", lambda q, n: [])
    out = wt.web_search("encryption types")
    assert out.success and "No web results found" in out.output and "Do not repeat" in out.output


def test_ddg_html_fallback_returns_real_results(monkeypatch):
    import tools.web_tools as wt
    html = ('<div class="result"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg='
            'https%3A%2F%2Fexample.org%2Fencryption&amp;rut=x">What is <b>Encryption</b>?</a>'
            '<a class="result__snippet" href="#">Encryption turns data into <b>ciphertext</b>.</a></div>')
    monkeypatch.setattr(wt.requests, "get", lambda *a, **k: SimpleNamespace(status_code=200, text=html))
    assert wt._ddg_html("encryption", 5) == [{"title": "What is Encryption?", "url": "https://example.org/encryption",
                                             "snippet": "Encryption turns data into ciphertext."}]


class _Resp:
    def __init__(self, status=200, body=b"", ctype="text/html; charset=utf-8"):
        self.status_code, self._body = status, body
        self.headers = {"Content-Type": ctype}
        self.encoding, self.apparent_encoding = "utf-8", "utf-8"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_content(self, n):
        for i in range(0, len(self._body), n):
            yield self._body[i:i + n]


ARTICLE = ("<html><head><title>What is encryption</title></head><body><article><h1>What is encryption</h1>"
           + "".join(f"<p>{s}</p>" for s in ENC_TEXT.split(". ")) + "</article></body></html>").encode()


@pytest.mark.parametrize("resp,expected", [
    (_Resp(403, b"Forbidden"), "blocked"),
    (_Resp(200, b"<html><head><title>Just a moment...</title></head><body>checking</body></html>"), "blocked"),
    (_Resp(200, b"%PDF-1.7", ctype="application/pdf"), "blocked"),
    (_Resp(200, b"<html><head><script>var a=1;</script></head><body><div id=app></div></body></html>"), "empty"),
    (_Resp(200, ARTICLE), "ok"),
])
def test_fetch_page_never_returns_raw_html(monkeypatch, resp, expected):
    import tools.web_tools as wt
    seen = {}
    monkeypatch.setattr(wt.requests, "get", lambda url, **k: seen.update(k) or resp)
    status, text = wt.fetch_page("https://x.example/page", timeout=5)
    assert status == expected
    assert "<" not in text and "var a" not in text
    if expected == "ok":
        assert "Symmetric encryption" in text
    assert seen["timeout"][1] <= 5 and "Mozilla" in seen["headers"]["User-Agent"]


def test_fetch_page_reports_network_errors(monkeypatch):
    import tools.web_tools as wt

    def boom(*a, **k):
        raise wt.requests.exceptions.ConnectTimeout("slow")
    monkeypatch.setattr(wt.requests, "get", boom)
    assert wt.fetch_page("https://x.example") == ("error", "")
    r = wt.fetch_url("https://x.example")
    assert not r.success and "could not be downloaded" in r.error
