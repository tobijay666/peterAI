"""Headless UI smoke test for the 3-D mind view (Stage 8, S8.5).

Starts the real server on a free port with a seeded throw-away user, opens the
built web app in headless Chromium, and checks:

  1. the knowledge web renders (nodes from /api/mind/snapshot, no page errors)
  2. high-usage topics are drawn bigger than low-usage ones
  3. clicking a node opens the inspector with usage, records and sources
  4. double-clicking a node opens its vector cloud
  5. "Sleep now" runs a cycle live: the state chip goes sleeping -> awake and the
     stale topic is pruned from the scene
  6. QA regressions (review 2): sign-out/sign-in leaves no dead mind or leaked
     listeners (Q-07); the voice dock never covers the composer (Q-08); Space
     push-to-talk leaves links/<summary> alone (Q-10); the digest shows on any
     view (Q-09); streaming appends without re-rendering (Q-13/Q-19); a turn
     replay never changes the live scene (Q-25); 390 px layout keeps every
     control on screen and Sign out reachable (Q-20); Pause mic resets on End
     (Q-31); the in-app Reduce motion stops CSS animations (Q-32)

Screenshots go to validation/runs/cognitive/ui/. Exit code 0 = pass.

Needs:  pip install playwright && python -m playwright install chromium
        cd web && npm install && npm run build
Run:    python scripts/ui_smoke.py
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
USER = "ui-smoke"
OUT = ROOT / "validation" / "runs" / "cognitive" / "ui"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def seed() -> None:
    from core.user_context import web_context
    from memory.cognition import CognitiveMemory
    from memory.graph_store import GraphMemory
    from memory.vector_store import VectorMemory

    shutil.rmtree(ROOT / "data" / "users" / USER, ignore_errors=True)
    ctx = web_context(USER, "UI Smoke")
    vector = VectorMemory(str(ctx.chroma_dir), user_id=USER)
    graph = GraphMemory(str(ctx.graph_db_path), user_id=USER)
    cog = CognitiveMemory(vector, graph)
    topics = {
        "Henna": ["Henna dye comes from the leaves of Lawsonia inermis.",
                  "Bridal henna is applied the night before South Asian weddings."],
        "Saree": ["The Kandyan saree is the traditional Sri Lankan bridal dress."],
        "Invoices": ["Invoices are due within thirty days."],
        "Stale trivia": ["A fact nobody has asked about for months."],
    }
    for label, recs in topics.items():
        node, _ = cog.knowledge.ensure_node(label)
        for i, text in enumerate(recs):
            cog.knowledge.add_record(node, text, {"source_url": f"https://{label.split()[0].lower()}.example/{i}",
                                                  "source_title": f"{label} source"})
        cog.knowledge.refresh_stats(node)
    for _ in range(12):
        cog.usage.touch("ent_henna", emit_event=False)
    for _ in range(4):
        cog.usage.touch("ent_saree", emit_event=False)
    graph.set_node_fields("ent_invoices", last_accessed=1.0)
    graph.set_node_fields("ent_stale_trivia", status="fading", fading_since=1.0, last_accessed=1.0)
    graph.close()


def _login(page, base: str, token: str, hash_: str, query: str = "") -> None:
    page.goto(base + "/#/login")
    page.evaluate(f"sessionStorage.setItem('peter_access_token', {json.dumps(token)})")
    page.goto(base + "/" + query + hash_)


def _voice_config(route) -> None:
    """The smoke server has no speech model: tell the client STT is ready so the voice UI mounts."""
    resp = route.fetch()
    body = resp.json()
    body["voice_mode"] = "on"
    body["voice"] = {**body.get("voice", {}), "stt": True, "tts": True}
    route.fulfill(response=resp, json=body)


def _window_listeners(page) -> int:
    cdp = page.context.new_cdp_session(page)
    obj = cdp.send("Runtime.evaluate", {"expression": "window"})["result"]["objectId"]
    ls = cdp.send("DOMDebugger.getEventListeners", {"objectId": obj})["listeners"]
    cdp.detach()
    if os.environ.get("SMOKE_DEBUG"):
        print(sorted((l["type"], l.get("lineNumber"), l.get("scriptId")) for l in ls))
    return len(ls)


def _palette_show(page, q: str) -> None:
    page.keyboard.press("Control+k")
    page.wait_for_selector("dialog.palette[open]", timeout=5000)
    page.keyboard.type(q)
    items = page.evaluate("[...document.querySelectorAll('.palette-item')].map(e => e.textContent)")
    i = [k for k, t in enumerate(items) if t.startswith("Show")][0]
    for _ in range(i):
        page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")


def qa_checks(browser, base: str, token: str, check, page_errors: list) -> None:
    """Regression checks for the QA review of phases W/M/P/V."""
    import time as _t
    hit = "([sel, x, y]) => { const e = document.elementFromPoint(x, y); return !!e && !!e.closest(sel); }"

    # ── Q-07: sign out → sign in in the same tab ── #
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: page_errors.append(str(e)))
    _login(pg, base, token, "#/app/chat", "?mindDebug=1")
    pg.wait_for_function("window.__peterMind && window.__peterMind.layer.size() > 0", timeout=30000)
    pg.wait_for_timeout(1500)
    before = _window_listeners(pg)
    pg.click(".rail-signout")
    pg.wait_for_selector(".auth-form", timeout=10000)
    check("sign-out removes the mind canvas and debug hook",
          pg.evaluate("document.querySelectorAll('canvas.mind-canvas').length === 0 && !window.__peterMind"))
    pg.evaluate(f"sessionStorage.setItem('peter_access_token', {json.dumps(token)})")
    pg.evaluate("location.hash = '#/app/chat'")
    pg.wait_for_function("window.__peterMind && window.__peterMind.layer.size() > 0", timeout=30000)
    pg.wait_for_timeout(1500)
    after = _window_listeners(pg)
    check("re-login: window listeners do not pile up (Q-07)", after <= before, f"{before} -> {after}")
    check("re-login: exactly one mind canvas", pg.evaluate("document.querySelectorAll('canvas.mind-canvas').length") == 1)
    pg.evaluate("window.__peterMind.rig.controls.autoRotate = false")
    _palette_show(pg, "Henna")
    try:
        pg.wait_for_function("(() => { const e = document.querySelector('.mind-inspector-panel .mi-title');"
                             " return e && e.offsetParent !== null && e.textContent === 'Henna'; })()", timeout=10000)
        ok = True
    except Exception:
        ok = False
    check("re-login: palette 'Show in the mind' drives the NEW scene (Q-07)", ok)

    # ── Q-25: a turn replay never creates nodes or changes the live state ── #
    pg.route("**/api/mind/turn/ghost1", lambda r: r.fulfill(json={"turn_id": "ghost1", "events": [
        {"type": "turn_start", "turn_id": "ghost1", "agent": "peter"},
        {"type": "gap_detected", "turn_id": "ghost1", "term": "Phantom topic"},
        {"type": "node_touched", "turn_id": "ghost1", "node_id": "ent_henna"},
        {"type": "traverse", "turn_id": "ghost1", "path": ["ent_henna"], "edges": []},
        {"type": "turn_end", "turn_id": "ghost1", "agent": "peter"}]}))
    ids0 = sorted(pg.evaluate("window.__peterMind.layer.allNodes().map(n => n.id)"))
    states = pg.evaluate("""(async () => { const m = window.__peterMind; const seen = new Set();
        const t = setInterval(() => seen.add(m.state()), 50); const ok = await m.replayTurn('ghost1');
        clearInterval(t); return [ok, [...seen]]; })()""")
    ids1 = sorted(pg.evaluate("window.__peterMind.layer.allNodes().map(n => n.id)"))
    check("turn replay leaves the scene's nodes unchanged (Q-25)", states[0] and ids0 == ids1, f"{set(ids1) ^ set(ids0)}")
    check("turn replay never flips the live state (Q-25)", states[1] == ["awake"] and
          pg.inner_text(".mind-state") == "awake", str(states[1]))

    # ── Q-13 / Q-19: streaming appends text nodes, keeps newlines, renders markdown once ── #
    sockets = []
    held = []
    pg2 = ctx.new_page()
    pg2.on("pageerror", lambda e: page_errors.append(str(e)))
    pg2.route_web_socket("**/ws/mind**", lambda ws: sockets.append(ws))
    pg2.route("**/api/chat", lambda r: held.append(r))
    _login(pg2, base, token, "#/app/chat")
    pg2.wait_for_selector("#chat-input", timeout=15000)
    for _ in range(50):
        if sockets:
            break
        pg2.wait_for_timeout(100)
    pg2.fill("#chat-input", "steps please")
    pg2.keyboard.press("Enter")
    pg2.wait_for_selector(".msg-peter .typing", timeout=5000)
    deltas = ["Steps:\n", "1. Open it.\n", "2. Close it.\n"]
    sockets[0].send(json.dumps({"type": "answer_delta", "turn_id": "", "text": deltas[0]}))
    pg2.wait_for_selector(".answer-stream", timeout=5000)
    pg2.evaluate("window.__n1 = document.querySelector('.answer-stream').firstChild")
    for d in deltas[1:]:
        sockets[0].send(json.dumps({"type": "answer_delta", "turn_id": "", "text": d}))
    pg2.wait_for_function("document.querySelector('.answer-stream').childNodes.length === 3", timeout=5000)
    st = pg2.evaluate("""(() => { const s = document.querySelector('.answer-stream'); return {
        same: s.firstChild === window.__n1, text: s.textContent,
        busy: s.closest('.answer').getAttribute('aria-busy') }; })()""")
    check("streamed sentences are appended, earlier nodes keep their identity (Q-19)", st["same"] and st["busy"] == "true", str(st))
    check("streamed text keeps its newlines (Q-13)", st["text"] == "".join(deltas), repr(st["text"]))
    held[0].fulfill(json={"response": "Steps:\n1. Open it.\n2. Close it.", "user_id": "x", "task_id": None, "turn_id": None})
    pg2.wait_for_selector(".msg-peter .answer ol li", timeout=5000)
    check("the finished answer is rendered as markdown once", pg2.evaluate(
        "!document.querySelector('.answer-stream') && document.querySelector('.msg-peter .answer').getAttribute('aria-busy') === null"))
    pg2.close()
    ctx.close()

    # ── Q-09: the digest shows whatever view the app opens on ── #
    from core.user_context import web_context
    from engine.proactivity import Insight, InsightStore, insights_db_path
    store = InsightStore(insights_db_path(web_context(USER, "UI Smoke")))
    store.put("last_active", _t.time() - 5 * 3600)
    store.add(Insight(kind="research_done", severity="useful", title="Smoke digest insight", body="b",
                      dedupe_key=f"smoke-digest-{_t.time()}"))
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: page_errors.append(str(e)))
    _login(pg, base, token, "#/app/settings")
    try:
        pg.wait_for_function("[...document.querySelectorAll('.toast-text')].some(t => t.textContent.startsWith('While you were away'))",
                             timeout=15000)
        ok = True
    except Exception:
        ok = False
    pg.screenshot(path=str(OUT / "8_digest_on_settings.png"))
    check("'While you were away' digest shows when the app opens on Settings (Q-09)", ok)
    ctx.close()

    # ── voice UI (Q-08, Q-10, Q-31) with a fake microphone ── #
    for name, vp in (("desktop", {"width": 1280, "height": 800}), ("phone", {"width": 390, "height": 844})):
        ctx = browser.new_context(viewport=vp, permissions=["microphone"])
        pg = ctx.new_page()
        pg.on("pageerror", lambda e: page_errors.append(str(e)))
        pg.route("**/api/config", _voice_config)
        _login(pg, base, token, "#/app/chat")
        pg.wait_for_selector(".voice-btn", timeout=15000)
        pg.click(".voice-btn")
        try:
            pg.wait_for_selector(".voice-dock:not([hidden])", timeout=20000)
            docked = True
        except Exception:
            docked = False
        check(f"{name}: conversation mode opens the voice dock", docked)
        pg.wait_for_timeout(500)
        pg.screenshot(path=str(OUT / f"9_voice_{name}.png"))
        if docked:
            for sel in ("button[aria-label='Send']", "#chat-input"):
                box = pg.locator(sel).bounding_box()
                x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                check(f"{name}: the voice dock does not cover {sel} (Q-08)", pg.evaluate(hit, [sel, x, y]))
            if name == "desktop":
                pg.click(".voice-pause")
                pg.click(".voice-dock .btn-danger")              # End
                pg.click(".voice-btn")
                pg.wait_for_selector(".voice-dock:not([hidden])", timeout=10000)
                pg.wait_for_timeout(300)
                pg.click(".voice-pause")
                pg.wait_for_timeout(300)
                check("Pause mic works after End → Voice (Q-31)", "Resume mic" in pg.inner_text(".voice-pause"))
                pg.click(".voice-dock .btn-danger")
        if name == "desktop":
            # ── Q-10: Space on interactive elements is never push-to-talk, even with PTT enabled ── #
            pg.evaluate("localStorage.setItem('peter_prefs_v1', JSON.stringify({pushToTalk: true, pushToTalkChosen: true}))")
            pg.evaluate("""(() => { const d = document.createElement('details'); d.id = 'qa-d';
                const s = document.createElement('summary'); s.id = 'qa-s'; s.textContent = 'How Peter got this';
                d.append(s, document.createTextNode('x')); document.querySelector('.chat-list').appendChild(d); })()""")
            pg.focus("#qa-s")
            pg.keyboard.down("Space"); pg.wait_for_timeout(600); pg.keyboard.up("Space"); pg.wait_for_timeout(300)
            check("Space on a focused <summary> toggles it and does not open the mic (Q-10)",
                  pg.evaluate("document.getElementById('qa-d').open && document.querySelector('.voice-dock').hidden"))
            pg.focus("a.rail-a[href='#/app/mind']")
            pg.keyboard.down("Space"); pg.wait_for_timeout(600)
            check("Space on a focused rail link does not open the mic (Q-10)", pg.evaluate("document.querySelector('.voice-dock').hidden"))
            pg.keyboard.up("Space")
            pg.goto(base + "/#/app/chat"); pg.wait_for_selector(".voice-btn", timeout=15000)
            pg.evaluate("document.activeElement && document.activeElement.blur()")
            pg.keyboard.down("Space")
            try:
                pg.wait_for_selector(".voice-dock:not([hidden])", timeout=15000)
                ok = True
            except Exception:
                ok = False
            pg.keyboard.up("Space")
            check("Space with nothing focused is push-to-talk when opted in", ok)
        ctx.close()

    # ── Q-20: 390 px: every control on screen, Sign out reachable ── #
    ctx = browser.new_context(viewport={"width": 390, "height": 844})
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: page_errors.append(str(e)))
    _login(pg, base, token, "#/app/chat")
    pg.wait_for_selector("#chat-input", timeout=15000)
    for view in ("chat", "mind", "memory", "insights", "settings"):
        pg.evaluate(f"location.hash = '#/app/{view}'")
        pg.wait_for_timeout(2500 if view == "mind" else 1200)
        off = pg.evaluate("""(() => [...document.querySelectorAll('.main button, .main select, .main a, .main input')]
            .filter(e => e.offsetParent !== null && !e.closest('[hidden]'))
            .map(e => [e.textContent.trim().slice(0, 20) || e.getAttribute('aria-label') || e.tagName, e.getBoundingClientRect()])
            .filter(([, r]) => r.width > 0 && (r.right > innerWidth + 1 || r.left < -1))
            .map(([n]) => n))()""")
        pg.screenshot(path=str(OUT / f"10_phone_{view}.png"))
        check(f"390 px {view}: every control is on screen (Q-20)", off == [], str(off[:5]))
    pg.click(".set-signout")
    try:
        pg.wait_for_selector(".auth-form", timeout=10000)
        ok = True
    except Exception:
        ok = False
    check("390 px: Sign out is reachable from Settings (Q-20)", ok)
    ctx.close()

    # ── Q-32: the in-app Reduce motion stops CSS animations ── #
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    pg = ctx.new_page()
    _login(pg, base, token, "#/app/settings")
    pg.evaluate("localStorage.setItem('peter_prefs_v1', JSON.stringify({reduceMotion: true}))")
    pg.reload()
    pg.wait_for_selector(".set-card", timeout=15000)
    dur = pg.evaluate("""(() => { const d = document.createElement('div'); d.className = 'typing';
        const s = document.createElement('span'); d.appendChild(s); document.body.appendChild(d);
        const v = getComputedStyle(s).animationDuration; d.remove(); return [document.documentElement.dataset.motion, v]; })()""")
    check("in-app Reduce motion stops CSS animations (Q-32)", dur[0] == "reduce" and float(dur[1].rstrip("s") or 1) <= 0.0001, str(dur))
    ctx.close()


def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("SKIP: playwright not installed (pip install playwright && python -m playwright install chromium)")
        return 2
    if not (ROOT / "web" / "dist" / "index.html").exists():
        print("FAIL: web/dist missing — run: cd web && npm install && npm run build")
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    seed()
    port = free_port()
    secret = "ui-smoke-" + str(os.getpid())
    # Deterministic sleep: no web research, no LLM calls during the smoke run
    smoke_cfg = OUT / "cognition_smoke.yaml"
    smoke_cfg.write_text("research:\n  enabled: false\nresolver:\n  use_llm: false\n"
                         "sleep:\n  research_items_per_cycle: 0\n", encoding="utf-8")
    env = {**os.environ, "JWT_SECRET": secret, "EVOLUTION_MODE": "active", "AUTH_MODE": "jwt",
           "PETER_COGNITION_CONFIG": str(smoke_cfg), "VOICE_MODE": "on", "PROACTIVITY_MODE": "on"}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "server.app:app", "--port", str(port)],
                              cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    failures, page_errors = [], []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail and not ok else ''}")
        if not ok:
            failures.append(name)

    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(base + "/", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        os.environ["JWT_SECRET"] = secret
        import importlib
        import server.auth as auth
        importlib.reload(auth)
        token = auth.create_access_token(USER, "UI Smoke")
        auth_hdr = "{'Content-Type':'application/json','Authorization':'Bearer '+sessionStorage.getItem('peter_access_token')}"

        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                              "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"])
            page = browser.new_page(viewport={"width": 1440, "height": 860})
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.goto(base + "/#/login")
            page.evaluate(f"sessionStorage.setItem('peter_access_token', {json.dumps(token)})")
            page.goto(base + "/?mindDebug=1#/app/mind")   # the debug hook only exists with ?mindDebug
            page.wait_for_function("window.__peterMind && window.__peterMind.layer.size() > 0", timeout=30000)
            page.wait_for_timeout(2500)
            page.screenshot(path=str(OUT / "1_overview.png"))

            ids = page.evaluate("window.__peterMind.layer.allNodes().map(n => n.id)")
            check("knowledge web renders all seeded topics",
                  {"ent_henna", "ent_saree", "ent_invoices", "ent_stale_trivia"} <= set(ids), str(ids))
            tiers = page.evaluate("Object.fromEntries(window.__peterMind.layer.allNodes().map(n => [n.id, n.style.scale]))")
            check("high-usage topic drawn bigger than a low-usage one", tiers.get("ent_henna", 0) > tiers.get("ent_invoices", 9))

            page.evaluate("window.__peterMind.rig.controls.autoRotate = false")
            xy = page.evaluate("window.__peterMind.screenPos('ent_saree')")
            page.mouse.click(xy[0], xy[1])
            page.wait_for_selector(".mind-inspector-panel .mi-title", timeout=10000)
            page.wait_for_timeout(600)
            title = page.inner_text(".mind-inspector-panel .mi-title")
            panel = page.inner_text(".mind-inspector-panel")
            page.screenshot(path=str(OUT / "2_inspector.png"))
            check("inspector opens for the clicked node", title == "Saree", title)
            check("inspector shows usage, records and sources",
                  "usage score" in panel and "RECORDS" in panel.upper() and "Saree source" in panel)
            page.keyboard.press("Escape")
            page.click("[data-act='home']")
            page.wait_for_timeout(1200)

            xy = page.evaluate("window.__peterMind.screenPos('ent_henna')")
            page.mouse.dblclick(xy[0], xy[1])
            page.wait_for_timeout(1800)
            toast = page.inner_text(".mind-toast")
            page.screenshot(path=str(OUT / "3_vectors.png"))
            check("double-click opens the node's vector cloud", "vectors in k_henna" in toast, toast)
            page.keyboard.press("Escape")

            r = page.evaluate(f"fetch('/api/mind/sleep', {{method:'POST', headers:{auth_hdr}, body: JSON.stringify({{mode:'active'}})}}).then(r => r.json())")
            check("sleep endpoint starts a cycle", bool(r.get("started")), str(r))
            try:
                page.wait_for_selector(".mind-state[data-state='sleeping']", timeout=20000)
                page.screenshot(path=str(OUT / "4_sleeping.png"))
                slept = True
            except Exception:
                slept = False
            check("scene enters sleep mode", slept)
            try:
                page.wait_for_selector(".mind-state[data-state='awake']", timeout=120000)
                page.wait_for_timeout(3000)
                woke = True
            except Exception:
                woke = False
            check("scene wakes after the cycle", woke)
            page.screenshot(path=str(OUT / "5_after_sleep.png"))
            ids_after = page.evaluate("window.__peterMind.layer.allNodes().map(n => n.id)")
            check("stale topic was pruned from the scene", "ent_stale_trivia" not in ids_after, str(ids_after))
            # ── phase W/M/P views ── #
            for view, sel in [("chat", ".chat-welcome"), ("insights", ".ins-list"), ("settings", ".set-card"),
                              ("memory", ".mem-browser")]:
                page.click(f".rail a[href='#/app/{view}']")
                try:
                    page.wait_for_selector(sel, timeout=10000)
                    ok = True
                except Exception:
                    ok = False
                page.wait_for_timeout(700)
                page.screenshot(path=str(OUT / f"6_{view}.png"))
                check(f"{view} view renders", ok)
            page.keyboard.press("Control+k")
            try:
                page.wait_for_selector("dialog.palette[open]", timeout=5000)
                pal = True
            except Exception:
                pal = False
            page.screenshot(path=str(OUT / "7_palette.png"))
            check("command palette opens with Ctrl+K", pal)
            page.keyboard.press("Escape")
            page.click(".rail a[href='#/app/mind']")
            page.click("[data-act='filters']")
            page.wait_for_selector(".mind-filters:not([hidden])", timeout=5000)
            check("mind filter panel opens", True)
            qa_checks(browser, base, token, check, page_errors)
            check("no JavaScript errors", not page_errors, "; ".join(page_errors[:3]))
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except Exception:
            server.kill()
        time.sleep(1)
        shutil.rmtree(ROOT / "data" / "users" / USER, ignore_errors=True)

    print(f"\nScreenshots: {OUT}")
    print("UI SMOKE: " + ("PASS" if not failures else f"FAIL ({len(failures)}): " + ", ".join(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
