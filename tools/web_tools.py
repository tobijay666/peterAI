"""Web search, URL fetching, and scholarly query tools."""

import urllib.parse
import xml.etree.ElementTree as ET
import html as _html
import re
from typing import Dict, List, Tuple
import requests
from core.interfaces import ToolResult
from core.logger import logger


def _ddg_api(query: str, max_results: int) -> List[Dict[str, str]]:
    try:
        from ddgs import DDGS  # maintained successor of duckduckgo_search
    except ImportError:
        from duckduckgo_search import DDGS
    with DDGS(timeout=8) as ddgs:
        raw = list(ddgs.text(query, max_results=max_results))
    out = []
    for r in raw:
        url = r.get("href", r.get("link", ""))
        if url:
            out.append({"title": r.get("title", "Untitled"), "url": url,
                        "snippet": r.get("body", r.get("snippet", ""))})
    return out


_DDG_RESULT = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>'
    r'(?:.*?<a[^>]+class="result__snippet"[^>]*>(?P<snippet>.*?)</a>)?', re.S)


def _ddg_html(query: str, max_results: int) -> List[Dict[str, str]]:
    """DuckDuckGo's plain HTML endpoint, parsed into real results (the API's fallback)."""
    res = requests.get("https://html.duckduckgo.com/html/", params={"q": query}, headers=_HEADERS, timeout=10)
    if res.status_code != 200:
        return []
    out: List[Dict[str, str]] = []
    for m in _DDG_RESULT.finditer(res.text):
        href = _html.unescape(m.group("href"))
        if "uddg=" in href:   # redirect link: //duckduckgo.com/l/?uddg=<real url>
            href = urllib.parse.unquote(urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [""])[0])
        if not href.startswith("http"):
            continue
        strip = lambda x: _html.unescape(re.sub(r"<[^>]+>", "", x or "")).strip()
        out.append({"title": strip(m.group("title")) or "Untitled", "url": href, "snippet": strip(m.group("snippet"))})
        if len(out) >= max_results:
            break
    return out


def _wikipedia(query: str, max_results: int) -> List[Dict[str, str]]:
    """Wikipedia's own search API: keyless and dependable, the last resort when the general
    search engines fail or rate-limit (research must not come back empty because of that)."""
    res = requests.get("https://en.wikipedia.org/w/api.php",
                       params={"action": "query", "list": "search", "srsearch": query, "format": "json",
                               "srlimit": max(1, min(int(max_results), 10)), "utf8": 1},
                       headers=_HEADERS, timeout=8)
    if res.status_code != 200:
        return []
    out: List[Dict[str, str]] = []
    for hit in (res.json().get("query", {}) or {}).get("search", []) or []:
        title = str(hit.get("title") or "").strip()
        if not title:
            continue
        snippet = _html.unescape(re.sub(r"<[^>]+>", "", hit.get("snippet") or "")).strip()
        out.append({"title": f"{title} - Wikipedia",
                    "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                    "snippet": snippet})
    return out


def search_results(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Structured results: the DuckDuckGo API, then its HTML page, then Wikipedia's search.
    Never raises; returns [] only when all three fail."""
    try:
        res = _ddg_api(query, max_results)
        if res:
            return res
        logger.info(f"DuckDuckGo API returned nothing for '{query}'; trying the HTML endpoint.")
    except Exception as e:
        logger.warning(f"DuckDuckGo API search failed ({e}); trying the HTML endpoint.")
    try:
        res = _ddg_html(query, max_results)
        if res:
            return res
        logger.info(f"DuckDuckGo HTML returned nothing for '{query}'; trying Wikipedia.")
    except Exception as e:
        logger.warning(f"DuckDuckGo HTML search failed for '{query}': {e}; trying Wikipedia.")
    try:
        return _wikipedia(query, max_results)
    except Exception as e:
        logger.warning(f"Wikipedia search failed for '{query}': {e}")
        return []


def web_search(query: str, max_results: int = 5) -> ToolResult:
    """Performs a DuckDuckGo web search (API first, HTML endpoint as fallback)."""
    results = search_results(query, max_results)
    if not results:
        # Say plainly that nothing came back, so the agent stops re-searching the same thing
        return ToolResult(success=True, output=(
            f"No web results found for '{query}' (the search service may be rate-limiting). "
            "Do not repeat near-identical searches; answer from what you already have or try one clearly different query."))
    formatted = [f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}\n" for r in results]
    return ToolResult(success=True, output="\n---\n".join(formatted))


# A browser-like User-Agent: many sites refuse the default python-requests one outright.
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
_HEADERS = {"User-Agent": _UA, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-GB,en;q=0.9"}
FETCH_TIMEOUT_S = 8.0          # hard cap per page; trafilatura's own download waited up to 30 s
MAX_PAGE_BYTES = 3_000_000
# Bot walls and error pages that come back as HTTP 200 but contain no article
_BLOCK_MARKERS = ("just a moment...", "attention required! | cloudflare", "enable javascript and cookies",
                  "verify you are human", "access denied", "are you a robot", "captcha",
                  "request unsuccessful. incapsula", "please turn javascript on")


def fetch_page(url: str, timeout: float = FETCH_TIMEOUT_S) -> Tuple[str, str]:
    """Download and extract a page's main text.

    Returns ``(status, text)``: ``ok`` with the article text, or ``blocked`` (HTTP
    error, bot wall, not HTML), ``empty`` (no article text could be extracted) or
    ``error`` (network failure) with ``""``. Raw HTML is never returned as text.
    The whole download is bounded by ``timeout`` seconds.
    """
    import time as _time
    timeout = max(1.0, float(timeout))
    try:
        start = _time.monotonic()
        with requests.get(url, headers=_HEADERS, timeout=(min(4.0, timeout), timeout),
                          stream=True, allow_redirects=True) as res:
            if res.status_code >= 400:
                return "blocked", ""
            ctype = (res.headers.get("Content-Type") or "").lower()
            if ctype and "html" not in ctype and "text/plain" not in ctype:
                return "blocked", ""
            chunks, size = [], 0
            for chunk in res.iter_content(65536):
                chunks.append(chunk)
                size += len(chunk)
                if size > MAX_PAGE_BYTES or _time.monotonic() - start > timeout:
                    break
            raw = b"".join(chunks)
            html = raw.decode(res.encoding or res.apparent_encoding or "utf-8", errors="replace")
    except Exception as e:
        logger.info(f"fetch_page failed for {url}: {e}")
        return "error", ""
    # A bot wall: the marker is in the page title, or the page is tiny and mostly the marker.
    # (Checked narrowly so an article that merely mentions "access denied" is not refused.)
    tm = re.search(r"<title[^>]*>(.*?)</title>", html[:20000], re.I | re.S)
    title = (tm.group(1) if tm else "").strip().lower()
    if any(m in title for m in _BLOCK_MARKERS) or (len(html) < 30_000 and any(m in html.lower() for m in _BLOCK_MARKERS)):
        return "blocked", ""
    try:
        import trafilatura
        text = trafilatura.extract(html, url=url, include_comments=False) or ""
    except Exception as e:
        logger.info(f"extract failed for {url}: {e}")
        text = ""
    text = text.strip()
    if len(text) < 200:
        return "empty", ""
    return "ok", text


def fetch_url(url: str) -> ToolResult:
    """Fetches main article content from a web page (agent tool)."""
    status, text = fetch_page(url)
    if status == "ok":
        return ToolResult(success=True, output=text)
    reason = {"blocked": "the site blocked automated access or returned an error",
              "empty": "no article text could be extracted",
              "error": "the page could not be downloaded"}.get(status, status)
    return ToolResult(success=False, output="", error=f"Failed to fetch URL '{url}': {reason}.")


def _query_arxiv(query: str, max_results: int) -> List[str]:
    papers = []
    try:
        encoded_query = urllib.parse.quote(query)
        url = f"http://export.arxiv.org/api/query?search_query=all:{encoded_query}&start=0&max_results={max_results}"
        res = requests.get(url, timeout=8)
        if res.status_code == 200:
            root = ET.fromstring(res.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns):
                title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
                summary = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
                published = entry.find("atom:published", ns).text[:4]
                paper_id = entry.find("atom:id", ns).text.strip()
                authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]
                papers.append(
                    f"[arXiv] Title: {title}\nAuthors: {', '.join(authors)}\nYear: {published}\nURL: {paper_id}\nAbstract: {summary[:250]}...\n"
                )
    except Exception as e:
        logger.warning(f"arXiv search error: {e}")
    return papers


def _query_semantic_scholar(query: str, max_results: int) -> List[str]:
    papers = []
    try:
        url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={urllib.parse.quote(query)}&limit={max_results}&fields=title,authors,year,url,abstract"
        res = requests.get(url, timeout=8)
        if res.status_code == 200:
            data = res.json()
            for p in data.get("data", []):
                title = p.get("title", "Untitled")
                authors = [a.get("name", "") for a in p.get("authors", [])]
                year = p.get("year", "N/A")
                p_url = p.get("url", "")
                abstract = (p.get("abstract") or "")[:250]
                papers.append(
                    f"[SemanticScholar] Title: {title}\nAuthors: {', '.join(authors)}\nYear: {year}\nURL: {p_url}\nAbstract: {abstract}...\n"
                )
    except Exception as e:
        logger.warning(f"Semantic Scholar search error: {e}")
    return papers


def _query_pubmed(query: str, max_results: int) -> List[str]:
    papers = []
    try:
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={urllib.parse.quote(query)}&retmode=json&retmax={max_results}"
        res = requests.get(url, timeout=8)
        if res.status_code == 200:
            id_list = res.json().get("esearchresult", {}).get("idlist", [])
            for pmid in id_list:
                papers.append(f"[PubMed] PMID: {pmid}\nURL: https://pubmed.ncbi.nlm.nih.gov/{pmid}/\n")
    except Exception as e:
        logger.warning(f"PubMed search error: {e}")
    return papers


def scholarly_search(query: str, max_results: int = 5) -> ToolResult:
    """Queries scholarly sources (arXiv, Semantic Scholar, PubMed) via public APIs."""
    results = []
    results.extend(_query_arxiv(query, max_results))
    results.extend(_query_semantic_scholar(query, max_results))
    results.extend(_query_pubmed(query, max_results))

    if not results:
        return ToolResult(success=True, output=f"No scholarly articles found across arXiv, Semantic Scholar, or PubMed for '{query}'.")

    return ToolResult(success=True, output="\n---\n".join(results))


def web_search_results(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Structured web search for the research pipeline: [{"title", "url", "snippet"}].
    Never raises; returns [] on failure."""
    return search_results(query, max_results)


def fetch_text(url: str, timeout: float = FETCH_TIMEOUT_S) -> str:
    """Plain-text page content for the research pipeline ('' on failure)."""
    return fetch_page(url, timeout=timeout)[1]
