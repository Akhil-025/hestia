"""
modules/prometheus/site_skills.py

A site taken apart: what it is built with, how well it is made, who watches you there, dead links, what its terms take from you,
whether a shop deserves your money, where a short link leads, and whether a service is having a bad day.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Optional
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from core import api_hub as hub
from core.skills import Skills, listed, plural
from modules.prometheus import web

SKILLS = Skills("prometheus")

#: What gives a technique away: name, kind, pattern in "headers + page".
BUILT = (
    ("WordPress", "content system", r"wp-content/|wp-includes/|content=[\"']?WordPress"), ("Drupal", "content system", r"drupal-settings-json|x-generator: Drupal|/sites/default/files"), ("Joomla", "content system", r"content=[\"']?Joomla|/media/jui/"),
    ("Ghost", "content system", r"content=[\"']?Ghost"), ("Webflow", "site builder", r"data-wf-(?:page|site)|webflow\.js"), ("Wix", "site builder", r"static\.wixstatic\.com|x-wix-request-id"), ("Squarespace", "site builder", r"static1\.squarespace\.com|squarespace\.com/universal"),
    ("Framer", "site builder", r"framerusercontent\.com"), ("Shopify", "shop system", r"cdn\.shopify\.com|x-shopify"), ("WooCommerce", "shop system", r"/plugins/woocommerce/"), ("Magento", "shop system", r"/static/version\d+/frontend|Magento_"),
    ("Next.js", "framework", r"/_next/static|x-powered-by: Next\.js|__NEXT_DATA__"), ("Nuxt", "framework", r"/_nuxt/|__NUXT__"), ("Astro", "framework", r"astro-island|/_astro/|content=[\"']?Astro"), ("SvelteKit", "framework", r"/_app/immutable/|data-sveltekit"), ("Gatsby", "framework", r"___gatsby"), ("Remix", "framework", r"__remixContext"),
    ("Angular", "framework", r"ng-version="), ("React", "framework", r"data-reactroot|react(?:-dom)?(?:\.production)?(?:\.min)?\.js"), ("Vue", "framework", r"data-v-[0-9a-f]{8}|vue(?:\.runtime)?(?:\.global)?(?:\.prod)?(?:\.min)?\.js"), ("htmx", "library", r"htmx(?:\.min)?\.js|hx-get="), ("Alpine.js", "library", r"alpinejs|x-data="),
    ("jQuery", "library", r"jquery[.-]?[\d.]*(?:\.min)?\.js"), ("Bootstrap", "style", r"bootstrap(?:\.bundle)?(?:\.min)?\.(?:css|js)"), ("Tailwind CSS", "style", r"tailwind|--tw-"), ("Three.js", "library", r"three(?:\.module)?(?:\.min)?\.js"),
    ("Hugo", "static generator", r"content=[\"']?Hugo"), ("Jekyll", "static generator", r"content=[\"']?Jekyll"), ("Docusaurus", "static generator", r"docusaurus"), ("MkDocs", "static generator", r"content=[\"']?mkdocs"), ("Sphinx", "static generator", r"_static/documentation_options\.js|sphinx"), ("MediaWiki", "wiki", r"content=[\"']?MediaWiki"), ("Discourse", "forum", r"content=[\"']?Discourse"),
    ("PHP", "language", r"x-powered-by: PHP|set-cookie: PHPSESSID"), ("ASP.NET", "language", r"x-aspnet|x-powered-by: ASP\.NET|__VIEWSTATE"), ("Django", "language", r"csrfmiddlewaretoken|set-cookie: csrftoken"), ("Laravel", "language", r"laravel_session"), ("Ruby on Rails", "language", r"content=[\"']?authenticity_token|name=[\"']?csrf-param"), ("Express", "language", r"x-powered-by: Express"),
    ("nginx", "server", r"\nserver: nginx"), ("Apache", "server", r"\nserver: Apache"), ("LiteSpeed", "server", r"\nserver: LiteSpeed"), ("Caddy", "server", r"\nserver: Caddy"), ("IIS", "server", r"\nserver: Microsoft-IIS"),
    ("Cloudflare", "delivery", r"\ncf-ray:|\nserver: cloudflare"), ("Vercel", "hosting", r"\nx-vercel-id:|\nserver: Vercel"), ("Netlify", "hosting", r"\nx-nf-request-id:|\nserver: Netlify"), ("GitHub Pages", "hosting", r"\nserver: GitHub\.com|x-github-request-id"), ("Amazon CloudFront", "delivery", r"\nx-amz-cf-id:"), ("Fastly", "delivery", r"\nx-served-by: cache-"), ("Akamai", "delivery", r"\nx-akamai|\nserver: AkamaiGHost"), ("Google Cloud", "hosting", r"\nvia: 1\.1 google|\nserver: Google Frontend"), ("Fly.io", "hosting", r"\nfly-request-id:"),
    ("Stripe", "payment", r"js\.stripe\.com"), ("Razorpay", "payment", r"checkout\.razorpay\.com"), ("PayPal", "payment", r"paypal\.com/sdk"), ("Cashfree", "payment", r"sdk\.cashfree\.com"), ("PayU", "payment", r"payu\.in|payumoney"),
)

#: Who is behind a host that watches visitors, and what for.
WATCHERS = {
    "google-analytics.com": ("Google", "visitor counting"), "googletagmanager.com": ("Google", "loads other trackers"), "doubleclick.net": ("Google", "advertising"), "googlesyndication.com": ("Google", "advertising"), "googleadservices.com": ("Google", "advertising"), "google.com/recaptcha": ("Google", "robot check"),
    "facebook.net": ("Meta", "advertising"), "facebook.com": ("Meta", "advertising"), "hotjar.com": ("Hotjar", "records your mouse and scrolling"), "clarity.ms": ("Microsoft", "records your mouse and scrolling"), "bing.com": ("Microsoft", "advertising"), "fullstory.com": ("FullStory", "records your mouse and scrolling"), "mouseflow.com": ("Mouseflow", "records your mouse and scrolling"), "smartlook.com": ("Smartlook", "records your mouse and scrolling"), "logrocket.com": ("LogRocket", "records your mouse and scrolling"),
    "tiktok.com": ("TikTok", "advertising"), "ads-twitter.com": ("X", "advertising"), "snapchat.com": ("Snap", "advertising"), "pinterest.com": ("Pinterest", "advertising"), "linkedin.com": ("LinkedIn", "advertising"), "licdn.com": ("LinkedIn", "advertising"), "amazon-adsystem.com": ("Amazon", "advertising"), "criteo.com": ("Criteo", "follows you to other sites"), "criteo.net": ("Criteo", "follows you to other sites"), "taboola.com": ("Taboola", "advertising"), "outbrain.com": ("Outbrain", "advertising"), "adnxs.com": ("Xandr", "advertising"), "rubiconproject.com": ("Magnite", "advertising"), "pubmatic.com": ("PubMatic", "advertising"),
    "scorecardresearch.com": ("Comscore", "visitor counting"), "quantserve.com": ("Quantcast", "builds profiles"), "demdex.net": ("Adobe", "builds profiles"), "omtrdc.net": ("Adobe", "visitor counting"), "segment.com": ("Twilio Segment", "passes your data on"), "segment.io": ("Twilio Segment", "passes your data on"), "mixpanel.com": ("Mixpanel", "visitor counting"), "amplitude.com": ("Amplitude", "visitor counting"), "clevertap.com": ("CleverTap", "visitor counting"), "moengage.com": ("MoEngage", "visitor counting"), "webengage.com": ("WebEngage", "visitor counting"), "branch.io": ("Branch", "links your devices"), "appsflyer.com": ("AppsFlyer", "links your devices"),
    "nr-data.net": ("New Relic", "speed measuring"), "sentry.io": ("Sentry", "error reports"), "yandex.ru": ("Yandex", "records your mouse and scrolling"), "matomo.cloud": ("Matomo", "visitor counting"), "plausible.io": ("Plausible", "visitor counting without cookies"), "cloudflareinsights.com": ("Cloudflare", "visitor counting without cookies"), "onetrust.com": ("OneTrust", "cookie question"), "cookielaw.org": ("OneTrust", "cookie question"),
}


def _head(got: web.Got) -> str:
    """Headers and page in one text to search.

    Args:
        got (web.Got): The page.

    Returns:
        str: The text.
    """
    return "\n" + "\n".join(f"{k}: {v}" for k, v in got.headers.items()) + "\n" + got.text


@SKILLS.add("prometheus_site_built", r"what(?:'s| is| was)? (?P<u>\S+\.\S+) (?:built|made|running|powered)(?: with| on| by| of)?", r"(?:what|which) (?:technolog(?:y|ies)|framework|cms|tech stack|stack|software) (?:does|do|is|are) (?P<u2>\S+\.\S+)(?: (?:use|using|run on|built with))?", r"tech ?stack of (?P<u3>\S+\.\S+)")
def site_built(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a site is made with, from its own traces.

    Say, for example: "what is example.com built with".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address.

    Returns:
        tuple[str, dict]: The techniques by kind.
    """
    got = web.load(web.address(m.get("u") or m.get("u2") or m.get("u3") or text, "site"))
    t = _head(got)
    found: dict[str, list[str]] = {}
    for name, kind, sign in BUILT:
        if re.search(sign, t, re.I):
            found.setdefault(kind, []).append(name)
    said = re.search(r'<meta[^>]+name="generator"[^>]+content="([^"]{2,60})"', got.text, re.I)
    if said and not any(n.lower() in said[1].lower() for v in found.values() for n in v):
        found.setdefault("generator", []).append(said[1])
    if not found:
        return f"{web.host(got.url)} hides it well: I found no known traces.", {"built": {}}
    return f"{web.host(got.url)}:\n" + "\n".join(f"- {k[0].upper() + k[1:]}: {listed(v)}" for k, v in found.items()) + "\nThis is what the first page gives away; what runs behind it can't be seen.", {"built": found}


@SKILLS.add("prometheus_site_trackers", r"(?:who|what)(?: is|'s)? (?:tracks|tracking|watches|watching|follows|spying on|spies on) (?:me|people|visitors|you) (?:on|at) (?P<u>\S+\.\S+)", r"(?:which |show (?:me )?(?:the )?|find (?:the )?)?trackers (?:are )?(?:on|at|of) (?P<u2>\S+\.\S+)")
def site_trackers(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Who else learns of a visit.

    Say, for example: "who is tracking me on example.com".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address.

    Returns:
        tuple[str, dict]: Companies, what they do, and the cookies set at once.
    """
    got = web.load(web.address(m.get("u") or m.get("u2") or text, "site"))
    doc, me = web.tree(got), web.owner(web.host(got.url))
    src = {web.host(u) for u in doc.xpath("//script/@src | //iframe/@src | //img/@src | //link[@rel='stylesheet']/@href") if u.startswith("http")}
    others = sorted({web.owner(h) for h in src} - {me, ""})
    who: dict[str, set] = {}
    for h, (name, does) in WATCHERS.items():
        if h in got.text and web.owner(h.split("/")[0]) != me and re.search(rf"(?:src=|https?:)[^\s<>]{{0,60}}{re.escape(h)}", got.text):
            who.setdefault(name, set()).add(does)
    jar = [c.split("=")[0].strip() for c in re.split(r",(?=[^;,]+=)", got.headers.get("set-cookie", "")) if "=" in c]
    out = [f"{web.host(got.url)} loads things from {plural(len(others), 'other company', 'other companies')}."] if others else [f"{web.host(got.url)} loads nothing from others on its first page."]
    if who:
        out.append(f"{plural(len(who), 'of them watches', 'of them watch')} you:")
        out += [f"- {n}: {listed(sorted(d))}" for n, d in sorted(who.items())]
    elif others:
        out.append("None of them is a known tracker.")
    if jar:
        out.append(f"It sets {plural(len(jar), 'cookie')} before you agree to anything: {listed(jar[:6])}.")
    out.append("Trackers that are only loaded after a cookie question don't show here. Hestia's own browser blocks the known ones.")
    return "\n".join(out), {"others": others, "watchers": {k: sorted(v) for k, v in who.items()}, "cookies": jar}


_WANTED = {"strict-transport-security": "forces HTTPS", "content-security-policy": "limits what scripts may run", "x-content-type-options": "stops guessing of file types", "referrer-policy": "limits what other sites learn"}


def audit(got: web.Got) -> dict[str, tuple[int, list[str]]]:
    """Judge a page from what it sends.

    Args:
        got (web.Got): The page.

    Returns:
        dict[str, tuple[int, list[str]]]: Points of 100 and what to improve, for speed, findability, access and safety.
    """
    doc, h = web.tree(got), got.headers
    out: dict[str, tuple[int, list[str]]] = {}

    def judge(name: str, checks: list[tuple[bool, int, str]]) -> None:
        """Add one subject.

        Args:
            name (str): The subject.
            checks (list[tuple[bool, int, str]]): Whether it is fine, its weight, and what to do if not.
        """
        whole = sum(w for _, w, _ in checks)
        out[name] = (round(100 * sum(w for ok, w, _ in checks if ok) / whole), [s for ok, _, s in checks if not ok])
    scripts, styles, images = doc.xpath("//script[@src]"), doc.xpath("//link[@rel='stylesheet']"), doc.xpath("//img")
    blocking = [s for s in doc.xpath("//head/script[@src]") if s.get("async") is None and s.get("defer") is None and s.get("type") != "module"]
    lazy = [i for i in images[6:] if i.get("loading") != "lazy"]
    judge("Speed", [(got.ms < 800, 3, f"The first answer took {got.ms} ms; under 800 is good"), (len(got.body) < 200_000, 2, f"The page itself weighs {len(got.body) // 1024} KB; under 200 is good"), (bool(h.get("content-encoding")) or len(got.body) < 20_000, 2, "Switch on compression (gzip, Brotli)"), (len(blocking) <= 2, 3, f"{len(blocking)} scripts hold up the page; add defer"),
                    (len(scripts) <= 20, 2, f"{len(scripts)} script files; join or drop some"), (len(styles) <= 6, 1, f"{len(styles)} style files"), (len(lazy) <= 3, 2, f"{len(lazy)} pictures further down load at once; add loading=\"lazy\""), (sum(1 for i in images if i.get("width") and i.get("height")) >= len(images) * 0.6, 1, "Pictures without width and height make the page jump"), (len(got.hops) <= 1, 1, f"{len(got.hops)} redirects before the page")])
    title, about = " ".join((doc.xpath("string(//title)") or "").split()), " ".join(doc.xpath("//meta[@name='description']/@content")[:1])
    heads = doc.xpath("//h1")
    judge("Findability", [(10 <= len(title) <= 65, 3, f"The title has {len(title)} letters; 10 to 65 is shown whole"), (50 <= len(about) <= 170, 3, "Write a description of 50 to 170 letters" if not about else f"The description has {len(about)} letters; 50 to 170 is shown whole"), (len(heads) == 1, 2, f"{len(heads)} main headings (h1); one is right"), (bool(doc.xpath("//link[@rel='canonical']")), 1, "Name the main address (canonical)"), (bool(doc.xpath("//meta[starts-with(@property,'og:')]")), 1, "Add Open Graph tags, so shared links get a picture"), (bool(doc.xpath("//script[@type='application/ld+json']")), 1, "Add structured data (schema.org)"),
                          (not any("noindex" in c.lower() for c in doc.xpath("//meta[@name='robots']/@content")), 4, "It tells search engines to stay away (noindex)")])
    nameless = [i for i in images if i.get("alt") is None]
    fields = [i for i in doc.xpath("//input[not(@type='hidden') and not(@type='submit') and not(@type='button')] | //select | //textarea") if not (i.get("aria-label") or i.get("aria-labelledby") or i.get("title") or (i.get("id") and doc.xpath("//label[@for=$n]", n=i.get("id"))) or i.xpath("ancestor::label"))]
    empty = [a for a in doc.xpath("//a[@href] | //button") if not web.words(a) and not a.get("aria-label") and not a.get("title") and not a.xpath(".//img[@alt!=''] | .//svg/title")]
    judge("Access for everyone", [(bool(doc.get("lang") or doc.xpath("/html/@lang")), 3, "State the language in <html lang>"), (not nameless, 3, f"{plural(len(nameless), 'picture')} without a description (alt)"), (not fields, 3, f"{plural(len(fields), 'field')} without a label"), (not empty, 2, f"{plural(len(empty), 'link or button', 'links or buttons')} without words"), (bool(doc.xpath("//meta[@name='viewport']")), 3, "Add the viewport tag, or phones show a tiny page"), (not any(re.search(r"user-scalable\s*=\s*no|maximum-scale\s*=\s*1(?:\D|$)", c) for c in doc.xpath("//meta[@name='viewport']/@content")), 2, "It forbids zooming")])
    mixed = [u for u in doc.xpath("//script/@src | //img/@src | //iframe/@src") if u.startswith("http://")]
    judge("Safety", [(got.url.startswith("https://"), 5, "It has no HTTPS")] + [(k in h, 1, f"Header {k} is missing ({why})") for k, why in _WANTED.items()] + [(not mixed, 2, f"{plural(len(mixed), 'part')} loaded without HTTPS"), (not re.search(r"\d", h.get("server", "") + h.get("x-powered-by", "")), 1, "It tells everyone the version of its server")])
    return out


@SKILLS.add("prometheus_site_audit", r"(?:audit|grade|rate|judge|test) (?:the |my )?(?:website |site |page |web page )?(?P<u>(?!.*\.(?:py|csv|xlsx|docx|pdf|stl|step|zip|txt)\b)\S+\.\S+)(?: (?:for (?:me|speed|seo|accessibility)))?", r"how (?:good|well (?:made|built)) is (?:the )?(?:website|site|page) (?P<u2>\S+\.\S+)", r"how can i improve (?:my )?(?:website|site|page) (?P<u3>\S+\.\S+)")
def site_audit(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Speed, findability, access and safety of a page, with what to do.

    Say, for example: "audit example.com".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address.

    Returns:
        tuple[str, dict]: Points and the list of work.
    """
    got = web.load(web.address(m.get("u") or m.get("u2") or m.get("u3") or text, "site"))
    r = audit(got)
    base = "{0.scheme}://{0.netloc}".format(urlsplit(got.url))
    more = []
    for path, what in (("/robots.txt", "robots.txt"), ("/sitemap.xml", "a sitemap"), ("/llms.txt", "llms.txt, the short guide for AI assistants")):
        try:
            x = web.load(base + path, largest=100_000, timeout=8)
            if not x.is_html and x.body.strip():
                more.append(what)
                if path == "/robots.txt" and (shut := sorted({b for b in ("GPTBot", "ClaudeBot", "Google-Extended", "CCBot", "PerplexityBot") if re.search(rf"user-agent:\s*{b}[\s\S]{{0,200}}?disallow:\s*/\s*$", x.text, re.I | re.M)})):
                    more[-1] += f" (keeps out {listed(shut)})"
        except ValueError:
            continue
    out = [f"{web.host(got.url)}: " + ", ".join(f"{k.lower()} {p}" for k, (p, _) in r.items()) + " (of 100)."]
    for k, (_, todo) in r.items():
        out += [f"{k}:"] + [f"- {t}" for t in todo[:5]] if todo else []
    out.append(f"It has {listed(more)}." if more else "It has no robots.txt, sitemap or llms.txt.")
    try:
        g = ((hub.get("observatory", "https://observatory-api.mdn.mozilla.net/api/v2/scan", {"host": urlsplit(got.url).hostname}, method="POST", ttl=3600, timeout=30) or {}).get("grade"))
        out.append(f"Mozilla's own safety check gives it {g}." if g else "")
    except ValueError:
        g = None
    out.append("I read the page without a browser, so what scripts add later isn't judged.")
    return "\n".join(x for x in out if x), {"points": {k: p for k, (p, _) in r.items()}, "todo": {k: t for k, (_, t) in r.items()}, "mozilla": g}


@SKILLS.add("prometheus_broken_links", r"(?:find|check|look)(?: for)?(?: the)? (?:broken|dead) links (?:on|at|in) (?P<u>\S+\.\S+)", r"(?:check|test) (?:the |all )?links (?:on|at|of) (?P<u2>\S+\.\S+)", r"check (?P<u3>\S+\.\S+) for (?:broken|dead) links")
def broken_links(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Try every link of a page.

    Say, for example: "find broken links on example.com".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address.

    Returns:
        tuple[str, dict]: Those that lead nowhere.
    """
    got = web.load(web.address(m.get("u") or m.get("u2") or m.get("u3") or text, "site"))
    at: dict[str, str] = {}
    for a in web.tree(got).xpath("//a[@href]"):
        u = a.get("href").split("#")[0]
        if u.startswith(("http://", "https://")):
            at.setdefault(u, web.words(a, 50) or "(no words)")
    urls = list(at)[:150]

    def tryit(u: str) -> tuple[str, str]:
        """Whether a link works.

        Args:
            u (str): The address.

        Returns:
            tuple[str, str]: It and what is wrong, or "".
        """
        try:
            r = web.load(u, method="HEAD", missing=True, timeout=10)
            if r.status in (400, 403, 404, 405, 501):             # some servers only answer a real request
                r = web.load(u, missing=True, timeout=10, largest=20_000)
            return u, "" if r.status < 400 or r.status in (401, 403, 429, 999) else f"error {r.status}"
        except ValueError as exc:
            return u, str(exc)
    with ThreadPoolExecutor(8) as pool:
        bad = [(u, why) for u, why in pool.map(tryit, urls) if why]
    if not bad:
        return f"All {len(urls)} links on that page work.", {"checked": len(urls), "broken": []}
    return f"{len(bad)} of {plural(len(urls), 'link')} lead nowhere:\n" + "\n".join(f"- {at[u]}: {u} ({why})" for u, why in bad[:20]), {"checked": len(urls), "broken": [{"url": u, "words": at[u], "why": w} for u, w in bad]}


#: Clauses to look for when nobody has reviewed the terms: what they mean, and how they are worded.
CLAUSES = (
    ("You can't sue them together with others", r"class[- ]action (?:waiver|lawsuit)|waive[^.]{0,80}class action"), ("Disputes go to a private arbitrator, not a court", r"binding arbitration|settled by arbitration|arbitration and conciliation act"), ("It renews and charges you until you cancel", r"automatically renew|auto[- ]?renew"), ("No money back", r"non[- ]refundable|no refunds?\b"),
    ("They may change the terms without telling you", r"(?:modify|change|amend|update)[^.]{0,80}(?:at any time|without (?:prior )?notice)"), ("They may use what you upload, free and for ever", r"(?:perpetual|irrevocable)[^.]{0,120}licen[cs]e|licen[cs]e[^.]{0,120}(?:perpetual|irrevocable)"), ("They may close your account for any reason", r"(?:terminate|suspend)[^.]{0,100}(?:any reason|sole discretion|without (?:prior )?(?:notice|cause))"), ("They pass your data to advertisers or partners", r"(?:share|disclose|sell)[^.]{0,120}(?:advertis|marketing partners|third[- ]part)"),
    ("They use your content to train AI", r"(?:train|improve)[^.]{0,80}(?:machine learning|artificial intelligence|\bAI\b|models)"), ("They follow where you are", r"(?:precise|geo)[- ]?location|location data"), ("They keep data after you leave", r"retain[^.]{0,120}(?:after|as long as)"), ("They owe you little or nothing if it goes wrong", r"liability[^.]{0,120}(?:shall not exceed|limited to)|in no event[^.]{0,60}liable"),
)


@SKILLS.add("prometheus_terms", r"(?:what(?:'s| is)(?: hidden)? in|read(?: me)?|summari[sz]e|check|explain) the (?:terms(?: (?:of service|of use|and conditions))?|privacy policy|fine print|small print|tos) (?:of|for|at|on) (?P<s>.+)", r"(?:should i|is it safe to|can i) (?:accept|agree to) the (?:terms|privacy policy)(?: and conditions)? (?:of|for) (?P<s2>.+)", r"what (?:does|do) (?P<s3>.+?) do with my data")
def terms(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What you give away with "I agree".

    Say, for example: "what's in the terms of Spotify".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``s`` is a service or the address of its terms.

    Returns:
        tuple[str, dict]: The points that matter.

    Raises:
        ValueError: When nobody has read them.
    """
    want = (m.get("s") or m.get("s2") or m.get("s3") or "").strip()
    if not want:
        raise ValueError("Whose terms? For example \"what's in the terms of Spotify\"")
    link = re.search(r"https?://\S+", want)
    if not link:
        name = re.sub(r"\.(?:com|org|net|in|io)$", "", want.lower())
        rows = [s for s in (hub.get("tosdr", "https://api.tosdr.org/search/v5", {"query": name}, ttl=86400) or {}).get("services") or []]
        hit = next((s for s in rows if s["name"].lower() == name), None) or next((s for s in rows if s["name"].lower().startswith(name) and s.get("rating") in "ABCDE"), None)
        if not hit:
            raise ValueError(f"Nobody has reviewed the terms of {want} at ToS;DR. Give me the address of the terms and I'll look for the usual traps myself")
        pts = [p for p in (hub.get("tosdr", "https://api.tosdr.org/service/v3", {"id": hit["id"]}, ttl=86400) or {}).get("points") or [] if p.get("status") == "approved"]
        by: dict[str, list[str]] = {}
        for p in pts:
            by.setdefault((p.get("case") or {}).get("classification", ""), []).append(" ".join(p["title"].split()).rstrip("."))
        grade = {"A": "good for you", "B": "fair", "C": "middling", "D": "bad for you", "E": "very bad for you"}.get(hit.get("rating") or "")
        out = [f"{hit['name']}" + (f" gets {hit['rating']}, {grade}, from the volunteers of ToS;DR." if grade else " has no final grade at ToS;DR yet.")]
        for k, head in (("blocker", "Worst:"), ("bad", "Bad:"), ("good", "Good:")):
            got = list(dict.fromkeys(by.get(k, [])))
            out += [head] + [f"- {x}" for x in got[:7 if k == "bad" else 4]] if got else []
        out.append(f"https://tosdr.org/en/service/{hit['id']}")
        return "\n".join(out), {"service": hit["name"], "grade": hit.get("rating"), "points": by}
    got = web.load(web.public(link[0]))
    body = " ".join(web.words(web.tree(got)).split())
    if len(body) < 1500:
        raise ValueError("There is hardly any text at that address; the terms may be on another page")
    found = [(say, x) for say, how in CLAUSES if (x := re.search(rf"[^.]{{0,160}}(?:{how})[^.]{{0,160}}", body, re.I))]
    if not found:
        return "I found none of the usual traps in there. I only look for twelve known ones, so this is no promise.", {"found": []}
    return f"{len(body.split())} words. What stands out:\n" + "\n".join(f"- {say}: \"{x[0].strip()[:200]}\"" for say, x in found) + "\nI look for twelve known clauses by their wording; I'm no lawyer.", {"found": [s for s, _ in found]}


#: Status pages that share one format (Atlassian Statuspage).
STATUS = {"github": "www.githubstatus.com", "cloudflare": "www.cloudflarestatus.com", "discord": "discordstatus.com", "reddit": "www.redditstatus.com", "openai": "status.openai.com", "chatgpt": "status.openai.com", "claude": "status.claude.com", "anthropic": "status.claude.com", "dropbox": "status.dropbox.com", "zoom": "www.zoomstatus.com", "figma": "status.figma.com", "npm": "status.npmjs.org", "pypi": "status.python.org", "python": "status.python.org",
          "twilio": "status.twilio.com", "vercel": "www.vercel-status.com", "netlify": "www.netlifystatus.com", "digitalocean": "status.digitalocean.com", "atlassian": "status.atlassian.com", "jira": "jira-software.status.atlassian.com", "trello": "trello.status.atlassian.com", "bitbucket": "bitbucket.status.atlassian.com", "canva": "www.canvastatus.com", "groq": "groqstatus.com", "epic games": "status.epicgames.com"}
_SERVICES = "|".join(sorted(map(re.escape, STATUS), key=len, reverse=True))


@SKILLS.add("prometheus_outage", rf"(?:is|are) (?P<s>{_SERVICES}) (?:down|up|working|having (?:problems|issues|trouble)|broken|ok(?:ay)?)(?: (?:right )?now| today)?", rf"(?:status|outage|outages) (?:of|at) (?P<s2>{_SERVICES})", r"(?:is|are) (?:the internet|there (?:an )?internet outages?) (?:down|working|out)?\s*(?:in|across) (?P<c>[a-z ]+?)(?: (?:right )?now| today)?")
def outage(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether a service, or the internet of a country, is in trouble.

    Say, for example: "is github down".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``s`` is a service, ``c`` a country.

    Returns:
        tuple[str, dict]: What its own status page says.

    Raises:
        ValueError: When it has none that I know.
    """
    if m.get("c"):
        import json
        from pathlib import Path
        want = m["c"].strip().lower()
        rows = json.loads((Path(__file__).resolve().parents[2] / "config" / "countries.json").read_text(encoding="utf-8"))
        code = next((r["code"] for r in rows if want in (r["name"].lower(), r["official"].lower(), r["code"].lower())), "")
        if not code:
            raise ValueError(f"I don't know a country called {m['c']}")
        now = int(datetime.now(timezone.utc).timestamp())
        got = (hub.get("ioda", "https://api.ioda.inetintel.cc.gatech.edu/v2/outages/alerts", {"entityType": "country", "entityCode": code.upper(), "from": now - 6 * 3600, "until": now, "limit": 20}, ttl=300, timeout=25) or {}).get("data") or []
        bad = [a for a in got if a.get("level") in ("critical", "warning")]
        return (f"Georgia Tech's outage watch raised {plural(len(bad), 'alarm')} for {m['c'].strip().title()} in the last six hours." if bad else f"No sign of an outage across {m['c'].strip().title()} in the last six hours. Your own provider may still have a problem."), {"alerts": bad}
    name = (m.get("s") or m.get("s2") or "").lower()
    if name not in STATUS:
        raise ValueError(f"I know the status pages of {listed(sorted({k.capitalize() for k in STATUS})[:12])} and others. For any site, ask \"is example.com up\"")
    d = hub.get("statuspage", f"https://{STATUS[name]}/api/v2/summary.json", ttl=60)
    if not d:
        raise ValueError(f"The status page of {name} has moved. Ask \"is {name}.com up\" instead")
    ill = [f"{c['name']} ({c['status'].replace('_', ' ')})" for c in d.get("components") or [] if c.get("status") not in ("operational", None) and not c.get("group")]
    trouble = [f"{i['name']}: {' '.join(((i.get('incident_updates') or [{}])[0].get('body') or i.get('status', '')).split())[:250]}" for i in d.get("incidents") or []]
    calm = (d.get("status") or {}).get("indicator") == "none"
    return f"{d['page']['name']}: {d['status']['description']}." + (f"\nAffected: {listed(ill[:8])}." if ill else "") + "".join(f"\n- {t}" for t in trouble[:4]) + ("\nIf it still doesn't work for you, the problem is nearer to you." if calm else ""), {"service": name, "ok": calm, "affected": ill, "incidents": trouble}


_JUNK = re.compile(r"^(?:utm_\w+|fbclid|gclid|dclid|msclkid|igshid?|mc_[ce]id|si|ref|ref_src|_hs\w+|yclid|vero_id|spm|scm|trk|trkCampaign|cmpid|s_cid|feature|share_id|affid|tag|linkCode|pf_rd_\w+|pd_rd_\w+)$", re.I)


def clean(url: str) -> str:
    """A link without the parts that only follow you.

    Args:
        url (str): The link.

    Returns:
        str: The same place, shorter.
    """
    u = urlsplit(url)
    keep = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if not _JUNK.match(k)]
    path = re.sub(r"/ref=[^/]*$", "", u.path)
    if "amazon." in (u.hostname or "") and (p := re.search(r"/(?:dp|gp/product)/([A-Z0-9]{10})", path)):
        path, keep = f"/dp/{p[1]}", []
    return urlunsplit((u.scheme, u.netloc, path, urlencode(keep), ""))


@SKILLS.add("prometheus_link_expand", r"where does (?:this |the )?(?:link )?(?P<u>\S+\.\S+)(?: link)? (?:go|lead|point)(?: to)?", r"(?:expand|unshorten|clean(?: up)?|unwrap) (?:this |the )?(?:link )?(?P<u2>\S+\.\S+)")
def link_expand(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Follow a link without opening it in your browser, and strip what follows you.

    Say, for example: "where does https://bit.ly/3xyz go".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the link.

    Returns:
        tuple[str, dict]: Where it ends.
    """
    url = web.address(m.get("u") or m.get("u2") or text, "link")
    got = web.load(url, missing=True, largest=200_000)
    end = clean(got.url)
    title = " ".join(unquote(re.sub(r"<[^>]+>", "", t[1])).split())[:120] if (t := re.search(r"<title[^>]*>(.*?)</title>", got.text, re.I | re.S)) else ""
    way = [web.host(h) for h in got.hops]
    return f"It leads to {end}" + (f" (\"{title}\")" if title else "") + (f", by way of {listed(list(dict.fromkeys(way)))}" if way else "") + "." + (" I took out the parts that only follow you." if end != got.url.split("#")[0] else "") + (f" That page answers with an error ({got.status})." if got.status >= 400 else "") + " Ask \"is this link safe\" if you don't know the site.", {"url": end, "hops": got.hops}


def _born(name: str) -> Optional[datetime]:
    """When a domain was registered.

    Args:
        name (str): The domain.

    Returns:
        Optional[datetime]: The day, or None when it isn't known.
    """
    d = hub.get("rdap", f"https://rdap.org/domain/{name}", ttl=86400, timeout=15)
    day = next((e.get("eventDate", "") for e in (d or {}).get("events") or [] if e.get("eventAction") == "registration"), "")
    try:
        at = datetime.fromisoformat(day.replace("Z", "+00:00"))
        return at if at.tzinfo else at.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


@SKILLS.add("prometheus_shop_check", r"(?:is|can i trust|should i (?:buy|order) (?:from|at)) (?:the )?(?:shop |store |online shop |website )?(?P<u>\S+\.\S+)(?: (?:a )?(?:real|genuine|legit(?:imate)?|trustworthy|fake|a scam|fraud)(?: (?:shop|store|site|website))?)", r"(?:can i trust|should i (?:buy|order) (?:from|at)) (?:the )?(?:shop |store |online shop |website )?(?P<u2>\S+\.\S+)", r"check the (?:shop|store) (?P<u3>\S+\.\S+)")
def shop_check(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Signs that a shop is honest, and signs that it isn't.

    Say, for example: "is shopdeals.example.com a real shop".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the shop.

    Returns:
        tuple[str, dict]: Both lists and what they add up to.
    """
    got = web.load(web.address(m.get("u") or m.get("u2") or m.get("u3") or text, "shop"))
    name, doc = web.owner(web.host(got.url)), web.tree(got)
    t = web.words(doc)
    good, bad, points = [], [], 0

    def note(ok: Optional[bool], w: int, yes: str, no: str = "") -> None:
        """Weigh one sign.

        Args:
            ok (Optional[bool]): Whether it is a good one; None when it isn't known.
            w (int): Its weight.
            yes (str): The words if it is good.
            no (str): The words if it is bad. Defaults to ``''``.
        """
        nonlocal points
        if ok is None:
            return
        if ok:
            good.append(yes)
            points += w
        elif no:
            bad.append(no)
            points -= w
    try:
        born = _born(name)
        days = (datetime.now(timezone.utc) - born).days if born else None
        note(None if days is None else days > 730, 3 if days is None or days > 730 or days < 180 else 1, f"its name is {(days or 0) // 365} years old", f"its name was registered only {days} days ago")
    except ValueError:
        pass
    try:
        ranks = (hub.get("tranco", f"https://tranco-list.eu/api/ranks/domain/{name}", ttl=86400) or {}).get("ranks") or []
        note(True if ranks else False, 3 if ranks and ranks[0]["rank"] < 100_000 else 1, f"it is number {ranks[0]['rank']:,} among the world's sites" if ranks else "", "it isn't among the million most visited sites")
    except ValueError:
        pass
    links = " ".join(doc.xpath("//a/@href")) + " " + t
    gst = re.search(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", got.text)
    note(got.url.startswith("https://"), 1, "it uses HTTPS", "it has no HTTPS: never pay there")
    note(bool(gst), 2, f"it states a GST number ({gst[0]}), which you can look up at gst.gov.in" if gst else "")
    note(bool(re.search(r"(?i)return|refund", links)), 1, "it has a returns page", "it says nothing about returns")
    note(bool(re.search(r"(?i)contact|customer (?:care|service)|support", links)), 1, "it has a contact page", "it gives no way to reach it")
    mail = re.search(r"[\w.+-]+@(gmail|yahoo|outlook|hotmail|rediffmail)\.\w+", got.text, re.I)
    note(False if mail else None, 1, "", f"it uses a free mail address ({mail[0]})" if mail else "")
    offs = [int(x) for x in re.findall(r"(\d{2}) ?% ?(?:off|discount)", t, re.I)]
    note(False if len([o for o in offs if o >= 75]) >= 3 else None, 2, "", "many things are 75% off or more")
    note(False if re.search(r"(?i)only \d+ left|offer ends in|hurry|\d+ people (?:are )?(?:viewing|looking)|limited time", t) else None, 1, "", "it presses you to hurry")
    note(True if re.search(r"(?i)razorpay|stripe|paypal|cashfree|payu|ccavenue|billdesk|shopify", got.text) else None, 1, "it uses a known payment company")
    note(False if re.search(r"(?i)(?:only|pay (?:via|by|with)) (?:upi|crypto|bitcoin|bank transfer|gift card)", t) else None, 3, "", "it wants payment that can't be reversed")
    say = "This looks like an established shop." if points >= 5 else "Mixed signs. Pay by card or on delivery, so that you can get your money back." if points >= 0 else "I would not buy there."
    return f"{say}\n" + ("For it: " + "; ".join(good) + ".\n" if good else "") + ("Against it: " + "; ".join(bad) + ".\n" if bad else "") + "These are signs, no proof. Look for reviews elsewhere too.", {"points": points, "good": good, "bad": bad, "site": name}


@SKILLS.add("prometheus_domain_ideas", r"(?:is|are) (?:the )?(?:domain|name|address) (?P<u>[a-z0-9-]+(?:\.[a-z]{2,})+) (?:free|available|taken)", r"(?:find|suggest|show)(?: me)? (?:free |available )?(?:domains?|domain names?|web addresses) (?:for|like|with) (?P<n>.+)")
def domain_ideas(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether a name is free, or free names for an idea.

    Say, for example: "suggest domain names for a bicycle workshop".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is a domain, ``n`` an idea.

    Returns:
        tuple[str, dict]: The free ones.

    Raises:
        ValueError: When there is no name to try.
    """
    if m.get("u"):
        free = hub.get("rdap", f"https://rdap.org/domain/{m['u'].lower()}", ttl=600, timeout=15) is None
        return f"{m['u'].lower()} is " + ("probably free: no registry knows it. A registrar has the last word." if free else "taken."), {"free": free}
    w = [x for x in re.findall(r"[a-z0-9]+", (m.get("n") or "").lower()) if x not in ("a", "an", "the", "my", "for", "and", "of")][:3]
    if not w:
        raise ValueError("For what? For example \"suggest domain names for a bicycle workshop\"")
    stem = "".join(w)
    names = [f"{stem}.{e}" for e in ("com", "in", "dev", "io", "app", "org")] + [f"get{stem}.com", f"{stem}hq.com", f"{'-'.join(w)}.com" if len(w) > 1 else f"try{stem}.com", f"{stem}lab.com", f"{w[0]}{w[-1][:4]}ly.com" if len(w) > 1 else f"{stem}ly.com"]

    def ask(n: str) -> tuple[str, Optional[bool]]:
        """Whether a name is free.

        Say, for example: "what's the real-world range of the Tata Nexon EV, with sources" or "who
        is the current prime minister of India".

        Args:
            n (str): The name.

        Returns:
            tuple[str, Optional[bool]]: It and the answer; None when nobody says.
        """
        try:
            return n, hub.get("rdap", f"https://rdap.org/domain/{n}", ttl=3600, timeout=15) is None
        except ValueError:
            return n, None
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(ask, dict.fromkeys(names)))
    free = [n for n, f in got if f]
    if all(f is None for _, f in got):
        raise ValueError("I can't reach the register of domain names right now, so I don't know which are free. These would fit: " + ", ".join(n for n, _ in got[:6]))
    return ("Probably free: " + ", ".join(free) + "." if free else "All of those are taken.") + (" Taken: " + ", ".join(n for n, f in got if f is False) + "." if any(f is False for _, f in got) else "") + " A registrar has the last word, and some names cost extra.", {"free": free}
