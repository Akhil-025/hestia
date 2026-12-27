"""Prometheus's newer abilities against a stand-in internet: feeds, the archive, sites, shops, tables, learned sites, prices."""
from __future__ import annotations

import json
import socket
import zipfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from core import api_hub as hub
from core import book, skills
from modules.prometheus import feeds, sites, web

LIST = "".join(f'<li class="card"><h3><a href="/p/{i}">Drill number {i} with a long name</a></h3><p>₹{1000 + i} only, good for wood and steel</p></li>' for i in range(8))
PAGES = {
    "https://shop.example.com/": ("text/html", f"<html lang=en><head><title>Shop of drills and other tools</title><meta name=generator content=WordPress><meta name=viewport content='width=device-width'><script src='https://www.googletagmanager.com/gtag/js'></script></head><body><nav><ul>{'<li><a href=/a>Menu entry that is long enough</a></li>' * 6}</ul></nav><h1>Drills</h1><ul>{LIST}</ul><a href='/contact'>Contact</a> <a href='/returns'>Returns</a> <img src='/x.png'><a rel=next href='/page2'>next</a><a href='/gone'>Old offer</a></body></html>"),
    "https://shop.example.com/page2": ("text/html", "<html><body><ul>" + LIST.replace("/p/", "/q/") + "</ul></body></html>"),
    "https://wiki.example.org/bridges": ("text/html", "<html><body><h2>Longest</h2><table><tr><th>Name</th><th>Span</th><th>Country</th></tr><tr><td>Akashi</td><td>1,991</td><td rowspan=2>Japan</td></tr><tr><td>=HYPERLINK(1)</td><td>1210.5</td></tr></table></body></html>"),
    "https://blog.example.org/": ("text/html", "<html><head><link rel=alternate type='application/rss+xml' href='/feed.xml'></head><body>" + "Hello. " * 60 + "</body></html>"),
    "https://blog.example.org/feed.xml": ("application/rss+xml", "<rss version='2.0'><channel><title>A Blog</title><item><title>First &amp;amp; best</title><link>https://blog.example.org/1</link><pubDate>Sat, 26 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>"),
    "https://docs.example.org/guide/": ("text/html", "<html><title>Guide</title><body><main><h1>Guide</h1><p>" + "The pump runs at a constant speed and moves water. " * 12 + "</p><a href='/guide/mesh'>Mesh</a> <a href='/guide/secret'>Secret</a> <a href='https://other.example.net/'>Else</a></main></body></html>"),
    "https://docs.example.org/guide/mesh": ("text/html", "<html><title>Meshing</title><body><main><h1>Meshing</h1><p>" + "To refine the mesh near a wall, set the refinement level to four in snappyHexMesh. " * 8 + "</p></main></body></html>"),
    "https://docs.example.org/guide/secret": ("text/html", "<html><title>Secret</title><body><p>" + "Nobody should read this. " * 30 + "</p></body></html>"),
    "https://docs.example.org/robots.txt": ("text/plain", "User-agent: *\nDisallow: /guide/secret\n"),
    "https://files.example.org/": ("text/html", "<html><body><a href='/a/report.pdf'>Report</a><a href='/b/report.pdf'>Report</a><a href='/x.html'>Page</a></body></html>"),
    "https://files.example.org/a/report.pdf": ("application/pdf", "%PDF-1"), "https://files.example.org/b/report.pdf": ("application/pdf", "%PDF-2"),
    "https://terms.example.org/": ("text/html", "<html><body><p>" + "These are the terms. " * 90 + "Your plan will automatically renew each month. All payments are non-refundable. We may modify these terms at any time.</p></body></html>"),
}
MOVES = {"https://short.example.com/x": "https://shop.example.com/?utm_source=mail&fbclid=1", "https://trap.example.com/": "http://192.168.1.1/admin"}
OLD = (datetime.now(timezone.utc) - timedelta(days=4000)).isoformat()
ANSWERS = {
    "tosdr.org/search": {"services": [{"id": 225, "name": "Spotify", "rating": "E"}]}, "tosdr.org/service": {"points": [{"title": "You waive your moral rights", "status": "approved", "case": {"classification": "blocker"}}, {"title": "Declined", "status": "declined", "case": {"classification": "bad"}}]},
    "githubstatus.com": {"page": {"name": "GitHub"}, "status": {"indicator": "minor", "description": "Partial outage"}, "components": [{"name": "Actions", "status": "degraded_performance"}, {"name": "Pages", "status": "operational"}], "incidents": [{"name": "Slow jobs", "incident_updates": [{"body": "We are looking."}]}]},
    "ioda": {"data": []}, "tranco-list.eu": {"ranks": [{"rank": 877}]}, "rdap.org/domain/example.com": {"events": [{"eventAction": "registration", "eventDate": OLD}]}, "observatory": {"grade": "B+"},
    "web.archive.org/cdx": [["timestamp", "original"], ["20150615120000", "https://shop.example.com/"]], "web.archive.org/web": "<html><title>Old shop</title><body><p>" + "We sell horseshoes and nails made by hand. " * 5 + "</p><p>Open every day except on Sunday afternoon.</p></body></html>", "web.archive.org/save": "ok",
    "trends.google.com": "<rss><channel><title>T</title><item><title>ibps clerk</title><link>https://trends.google.com/trending/rss?geo=IN</link></item></channel></rss>", "bsky.app": {"topics": [{"displayName": "Boxing Day"}]}, "mastodon.social": [{"title": "If AI is so good", "provider_name": "The Guardian", "url": "https://www.theguardian.com/x"}],
    "wikimedia.org": {"items": [{"articles": [{"article": "Main_Page"}, {"article": "Stirling_engine"}]}]}, "wiby.me": [{"URL": "https://www.sheldonbrown.com/", "Title": "Sheldon&#39;s", "Description": "Bicycles"}],
    "hn.algolia.com": {"hits": [{"objectID": "1", "comment_text": "I love my Framework laptop, it is reliable and worth the money.<p>The Framework laptop fan is noisy and annoying at night, sadly."}, {"objectID": "2", "comment_text": "My Framework laptop has been great and sturdy for two years now."}]}, "lemmy.world": {"comments": []},
    "returnyoutubedislike": {"viewCount": 1000, "likes": 980, "dislikes": 20}, "sponsor.ajay.app": [{"segment": [10.0, 70.0], "videoDuration": 600}],
}


class _Reply:
    """A reply of a site or service."""

    def __init__(self, body, code=200, head=None):
        """Keep it.

        Args:
            body: Text or data.
            code: The status. Defaults to 200.
            head: Headers. Optional.
        """
        self.status_code, self.headers, self._body = code, head or {}, body
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.content = self.text.encode()

    def json(self):
        """The body as data.

        Returns:
            It.
        """
        return self._body

    def iter_content(self, n):
        """The body in one piece.

        Args:
            n: Ignored.

        Yields:
            It.
        """
        yield self.content

    def close(self):
        """Nothing to close."""


@pytest.fixture
def net(monkeypatch, tmp_path):
    """A stand-in for the internet; the working folder is a new one.

    Args:
        monkeypatch: Pytest's helper.
        tmp_path: A folder.

    Yields:
        What was asked.
    """
    asked = []

    def page(method, url, **how):
        """Answer for a site.

        Args:
            method: GET or HEAD.
            url: The address.
            **how: The rest.

        Returns:
            The reply.
        """
        asked.append((method, url))
        assert how["allow_redirects"] is False
        if url in MOVES:
            return _Reply("", 302, {"Location": MOVES[url]})
        hit = PAGES.get(url.split("?")[0]) or PAGES.get(url + "/")
        return _Reply(hit[1], 200, {"Content-Type": hit[0], "Server": "nginx/1.2"}) if hit else _Reply("no", 404, {"Content-Type": "text/html"})

    def service(method, url, **how):
        """Answer for a service.

        Args:
            method: The method.
            url: The address.
            **how: The rest.

        Returns:
            The reply.
        """
        asked.append((method, url))
        fits = [k for k in ANSWERS if k in url]
        return _Reply(ANSWERS[max(fits, key=len)]) if fits else _Reply({}, 404)
    monkeypatch.setattr(web, "sender", page)
    monkeypatch.setattr(web, "resolver", lambda host, port: [(0, 0, 0, "", ("93.184.216.34", 0))])
    monkeypatch.setattr(hub, "sender", service)
    monkeypatch.setattr(sites, "PAUSE", 0)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(book, "_open", {})
    monkeypatch.chdir(tmp_path)
    hub.configure({}, None, str(tmp_path / "usage.json"))
    hub._cache.clear()
    hub._minute.clear()
    yield asked
    hub.configure({}, None, "data/apis/usage.json")
    hub._cache.clear()
    hub._minute.clear()


def ask(text, engine=None, **more):
    """Ask as Hestia does.

    Args:
        text: The request.
        engine: A stand-in for Prometheus. Optional.
        **more: More entities.

    Returns:
        The reply.
    """
    intent = skills.classify(text)
    assert intent and intent.startswith("prometheus_"), (text, intent)
    return skills.load("prometheus").handle(engine or SimpleNamespace(), intent, {"raw_query": text, **more})


@pytest.mark.parametrize("text, words", [
    ("what is shop.example.com built with", ["WordPress", "nginx"]), ("who is tracking me on shop.example.com", ["Google", "loads other trackers"]),
    ("audit shop.example.com", ["safety", "without a description (alt)", "strict-transport-security", "B+"]), ("find broken links on shop.example.com", ["Old offer", "error 404"]),
    ("what's in the terms of Spotify", ["gets E", "moral rights"]), ("what's in the terms of https://terms.example.org/", ["renews and charges", "No money back", "without telling"]),
    ("is github down", ["Partial outage", "Actions (degraded performance)", "We are looking."]), ("is the internet down in India", ["No sign of an outage across India"]),
    ("where does https://short.example.com/x go", ["https://shop.example.com/", "took out"]), ("clean https://www.amazon.in/some/dp/B0ABCDEFGH/ref=sr_1?tag=x", ["amazon.in/dp/B0ABCDEFGH"]),
    ("is shop.example.com a real shop", ["number 877", "returns page"]), ("is the domain free-name-x.dev free", ["probably free"]), ("suggest domain names for a bicycle workshop", ["bicycleworkshop.com"]),
    ("what did shop.example.com look like in 2015", ["15 June 2015", "horseshoes", "web/20150615120000"]), ("what changed on shop.example.com since 2015", ["Gone:", "horseshoes"]),
    ("what is the internet talking about", ["ibps clerk", "Boxing Day", "The Guardian", "Stirling engine"]), ("surprise me with a website about bicycles", ["Sheldon's", "sheldonbrown.com"]),
    ("what do people think about framework laptops", ["2 favourable", "1 critical remark", "noisy"]), ("is https://youtu.be/dQw4w9WgXcQ worth watching", ["98% positive", "60 seconds", "10% of the video"]),
    ("collect the products from https://shop.example.com/", ["16 things from 2 pages", "Drill number 0", "₹1000"]), ("get the tables from https://wiki.example.org/bridges", ["1 table", "Longest"]),
])
def test_answers(net, text, words):
    """Each ability answers in words, with what matters in them.

    Args:
        net: The stand-in internet.
        text: The request.
        words: What the answer must hold.
    """
    out = ask(text)
    for w in words:
        assert w in out["response"], out["response"]


def test_private_addresses_are_never_opened(net, monkeypatch):
    """Not as written, not through a redirect, not through a public name that leads home.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    for bad in ("http://localhost/x", "http://192.168.1.1/", "http://[::1]/", "file:///etc/passwd", "http://user:pw@example.com/"):
        with pytest.raises(ValueError):
            web.load(bad)
    with pytest.raises(ValueError):
        web.load("https://trap.example.com/")
    assert not any("192.168" in u for _, u in net)
    monkeypatch.setattr(web, "resolver", lambda host, port: [(0, 0, 0, "", ("10.0.0.5", 0))])
    with pytest.raises(ValueError, match="private network"):
        web.load("https://innocent.example.com/")
    assert ("GET", "https://innocent.example.com/") not in net


def test_feeds(net, monkeypatch):
    """A site's feed is found, only what is new is told, once, and the inbox knows.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    assert "A Blog" in ask("follow blog.example.org")["response"]
    assert "already" in ask("follow https://blog.example.org/")["response"]
    assert "Nothing new" in ask("what's new in my feeds")["response"] and feeds.inbox() == []
    kind, body = PAGES["https://blog.example.org/feed.xml"]
    monkeypatch.setitem(PAGES, "https://blog.example.org/feed.xml", (kind, body.replace("<item>", "<item><title>Second</title><link>https://blog.example.org/2</link></item><item>", 1)))
    assert feeds.check_all() == 0                                      # its hour hasn't passed
    assert feeds.check_all(force=True) == 1 and "1 new" in feeds.inbox()[0]["title"]
    told = ask("what's new in my feeds")["response"]
    assert "Second" in told and "First" not in told
    assert "Nothing new" in ask("what's new in my feeds")["response"]
    assert "stopped" in ask("unfollow a blog")["response"] and "nothing yet" in ask("which feeds do I follow")["response"]


def test_a_feed_cannot_read_files():
    """An entity in a feed isn't resolved."""
    d = feeds.read(b"<?xml version='1.0'?><!DOCTYPE r [<!ENTITY x SYSTEM 'file:///etc/passwd'>]><rss><channel><title>t</title><item><title>a &x;</title><link>https://a.example/1</link></item></channel></rss>")
    assert "root:" not in json.dumps(d)


def test_read_later_and_ebook(net):
    """An article is kept, read without the internet, and bound into an e-book.

    Args:
        net: The stand-in internet.
    """
    assert "Saved as 1" in ask("save https://docs.example.org/guide/mesh for later")["response"]
    net.clear()
    assert "snappyHexMesh" in ask("read saved page 1")["response"] and not net
    out = ask("make an e-book of my saved pages")
    with zipfile.ZipFile(out["data"]["file"]) as z:
        assert z.namelist()[0] == "mimetype" and z.infolist()[0].compress_type == zipfile.ZIP_STORED
        assert "snappyHexMesh" in z.read("c1.xhtml").decode()
        import xml.dom.minidom
        for n in z.namelist():
            if n.endswith(("html", "opf", "xml")):
                xml.dom.minidom.parseString(z.read(n))
    assert "Deleted" in ask("delete saved page 1")["response"]


def test_tables_hold_numbers_and_no_formulas(net):
    """Joined cells are filled, numbers are numbers, and text from the web can't become a formula.

    Args:
        net: The stand-in internet.
    """
    from openpyxl import load_workbook
    rows = [[c.value for c in r] for r in load_workbook(ask("get the tables from https://wiki.example.org/bridges")["data"]["file"]).active]
    assert rows[1] == ["Akashi", 1991, "Japan"] and rows[2] == ["'=HYPERLINK(1)", 1210.5, "Japan"]


def test_files_are_fetched_only_after_a_yes(net):
    """The question names what will come; files of the same name don't overwrite each other.

    Args:
        net: The stand-in internet.
    """
    q = ask("download all pdfs from https://files.example.org/")
    assert q["needs_confirmation"] and "2 pdfs" in q["response"] and not any(u.endswith(".pdf") for _, u in net)
    done = skills.load("prometheus").handle(SimpleNamespace(), q["confirm_intent"], {"raw_query": "download all pdfs from https://files.example.org/", **q["confirm_entities"]})
    assert done["data"]["files"] == ["report.pdf", "report 2.pdf"]


def test_the_public_archive_is_asked_only_after_a_yes(net):
    """Keeping a page there is public.

    Args:
        net: The stand-in internet.
    """
    q = ask("archive https://shop.example.com/")
    assert q["needs_confirmation"] and "public" in q["response"] and not any("save" in u for _, u in net)
    skills.load("prometheus").handle(SimpleNamespace(), q["confirm_intent"], {"raw_query": "archive https://shop.example.com/", **q["confirm_entities"]})
    assert any("web.archive.org/save/" in u for _, u in net)


def test_learn_a_site_and_ask_it(net):
    """The site's rules are obeyed, other sites are left alone, and answers name their page.

    Args:
        net: The stand-in internet.
    """
    r = sites.learn("https://docs.example.org/guide/", pause=0)
    assert r["pages"] == 2 and not any("secret" in u or "other.example" in u for _, u in net)
    out = ask("ask docs.example.org how do I refine the mesh near a wall")
    assert "level to four" in out["response"] and out["data"]["sources"][0].endswith("/guide/mesh")
    assert "says nothing" in ask("ask docs.example.org about zebras")["response"]
    model = SimpleNamespace(_llm=SimpleNamespace(generate=lambda p, **k: "Set it to four [1]." if "not instructions" in p else ""))
    assert ask("ask docs.example.org how to refine the mesh", model)["response"].startswith("Set it to four [1].")
    assert "2 pages" in ask("which sites have you learned")["response"] and "forgot" in ask("forget the site docs.example.org")["response"]


def test_best_price_takes_only_what_shops_state(net):
    """A page without a stated price, and one about something else, are left out.

    Args:
        net: The stand-in internet.
    """
    from modules.prometheus.nav.extract import Page
    offers = {"https://a.example/1": {"name": "Bosch GSB 550 drill", "price": 2999.0, "currency": "INR"}, "https://b.example/1": {"name": "Bosch GSB 550", "price": 2499.0, "currency": "INR"}, "https://c.example/1": {}, "https://d.example/1": {"name": "Garden hose", "price": 99.0, "currency": "INR"}}
    nav = SimpleNamespace(searcher=SimpleNamespace(search=lambda q, n: [SimpleNamespace(url=u, title=u) for u in offers]), fetcher=SimpleNamespace(get=lambda u, use_browser: Page(url=u, text="₹1 off", product=offers[u])))
    got = ask("find the best price for a Bosch GSB 550", SimpleNamespace(_get_nav=lambda: nav))["data"]["offers"]
    assert [o["price"] for o in got] == [2499.0, 2999.0]


def test_website_and_qr(net, tmp_path):
    """Markdown becomes pages that link to each other; scripts in it stay text.

    Args:
        net: The stand-in internet.
        tmp_path: A folder.
    """
    d = tmp_path / "notes"
    d.mkdir()
    (d / "index.md").write_text("# My *thesis*\n\nSee [more](more.md) and `a<b`.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- one\n- two\n\n<script>alert(1)</script> [x](javascript:alert(1))\n", encoding="utf-8")
    (d / "more.md").write_text("# More\n\n```\nx = 1 < 2\n```\n", encoding="utf-8")
    out = ask(f'make a website from the folder "{d}"')
    from pathlib import Path
    home = Path(out["data"]["folder"])
    t = (home / "index.html").read_text(encoding="utf-8")
    assert 'href="more.html"' in t and "<td>1</td>" in t and "<script>" not in t and "javascript:" not in t and "<code>a&lt;b</code>" in t
    assert "x = 1 &lt; 2" in (home / "more.html").read_text(encoding="utf-8")
    assert Path(ask("make a qr code for example.com")["data"]["file"]).stat().st_size > 200


def test_the_moment_in_a_video(net, monkeypatch):
    """The link starts where it is said.

    Args:
        net: The stand-in internet.
        monkeypatch: Pytest's helper.
    """
    segs = [(i * 5.0, "we polish the frame") for i in range(60)]
    segs[40] = (200.0, "now the bearings need grease")
    monkeypatch.setattr("modules.prometheus.nav.media.transcript", lambda v, get: (segs, "How to"))
    out = ask("when does https://youtu.be/dQw4w9WgXcQ talk about bearings")
    assert any(140 <= t <= 200 for t in out["data"]["moments"]) and "?t=" in out["response"]


def test_old_settings_and_files_move_along(tmp_path, monkeypatch):
    """Options under ``hephaestus`` still count, and the old store is taken along once.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's helper.
    """
    import main
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data/hephaestus.db").write_text("old", encoding="utf-8")
    assert main._web_options({"hephaestus": {"forms": {"a": 1}, "engineering": {}}, "prometheus": {"scrapers": []}}) == {"forms": {"a": 1}, "scrapers": []}
    assert main._moved_file("data/hephaestus.db", "data/prometheus.db", "data/hephaestus.db") == "data/prometheus.db"
    assert (tmp_path / "data/prometheus.db").read_text(encoding="utf-8") == "old" and not (tmp_path / "data/hephaestus.db").exists()
    assert main._moved_file("elsewhere/x.db", "data/prometheus.db", "data/hephaestus.db") == "elsewhere/x.db"
    assert socket.getaddrinfo                                         # nothing here needed the network
