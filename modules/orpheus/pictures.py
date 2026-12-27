"""
modules/orpheus/pictures.py

Pictures from words. Cloudflare's free amount comes first when you have a key, then Pollinations and the AI Horde, which need none.
When the internet is away a simple landscape is painted here, in the colours of the words, so that a film is never without pictures.
"""
from __future__ import annotations

import base64
import io
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core import api_hub as hub
from core import creative

logger = logging.getLogger(__name__)
SHAPES = {"wide": (1280, 720), "tall": (720, 1280), "square": (1024, 1024)}
LOOKS = {"photo": "photorealistic, natural light, 35mm film photograph", "cinematic": "cinematic film still, dramatic light, shallow depth of field", "anime": "anime illustration, clean lines, vivid sky", "watercolour": "watercolour painting on rough paper, soft edges", "oil": "oil painting, thick brush strokes", "comic": "comic book art, bold ink lines, flat colours", "pixel": "pixel art, 16-bit video game", "sketch": "pencil sketch, cross-hatching", "3d": "3D rendered animation, soft light, rounded shapes",
         "noir": "black and white film noir, hard shadows", "miniature": "indian miniature painting, gold details, flat perspective", "madhubani": "madhubani folk painting, dense patterns, natural pigments", "cyberpunk": "cyberpunk city, neon light, rain", "clay": "claymation, handmade clay figures", "storybook": "children's storybook illustration, warm gouache", "fantasy": "fantasy concept art, epic scale", "vintage": "faded 1970s photograph, grain", "minimal": "minimalist poster art, few colours, large shapes"}
_LOOK_WORDS = (("watercolour", r"water ?colou?r"), ("oil", r"\boil\b|van gogh"), ("3d", r"\b3d\b|animated (?:film|movie)|cartoon"), ("miniature", r"miniature|mughal"), ("pixel", r"pixel|8-?bit|16-?bit"), ("sketch", r"sketch|pencil|charcoal"), ("photo", r"photo\w*|realistic"), ("storybook", r"story ?book|children'?s|bedtime|fairy"), ("vintage", r"vintage|retro|old film"), ("noir", r"noir|black and white"), ("comic", r"comic|manga|superhero"), ("clay", r"clay"), ("minimal", r"minimal"))
#: When a service may be asked again, so that nobody's limit is overrun.
_free_at: dict[str, float] = {}


def look_of(words: str, default: str = "cinematic") -> str:
    """The look that some words ask for.

    Args:
        words (str): The wish.
        default (str): When none is named. Defaults to ``'cinematic'``.

    Returns:
        str: The look that some words ask for.
    """
    w = (words or "").lower()
    return next((k for k, rx in _LOOK_WORDS if re.search(rx, w)), next((k for k in LOOKS if re.search(rf"\b{k}\b", w)), default))


def shape_of(words: str, default: str = "wide") -> str:
    """Wide, tall or square.

    Args:
        words (str): The wish.
        default (str): When nothing is said. Defaults to ``'wide'``.

    Returns:
        str: The text.
    """
    return "tall" if re.search(r"\b(?:vertical|portrait|tall|reels?|shorts?\b(?! film| movie| story)|tiktok|phone wallpaper|9:16|status)\b", words or "", re.I) else "square" if re.search(r"\b(?:square|1:1|cover|profile)\b", words or "", re.I) else default


def _cloudflare(prompt: str, size: tuple[int, int], seed: int) -> bytes:
    """FLUX at Cloudflare.

    Args:
        prompt (str): What to show.
        size (tuple[int, int]): Unused; it paints squares, which are cut to size.
        seed (int): Another number gives another picture.

    Returns:
        bytes: The picture.
    """
    d = hub.get("cloudflare", f"https://api.cloudflare.com/client/v4/accounts/{hub.key('CLOUDFLARE_ACCOUNT_ID')}/ai/run/@cf/black-forest-labs/flux-1-schnell", body={"prompt": prompt[:2000], "steps": 4, "seed": seed}, ttl=0, timeout=60, largest=20_000_000)
    return base64.b64decode(d["result"]["image"])


def _pollinations(prompt: str, size: tuple[int, int], seed: int) -> bytes:
    """The free picture of Pollinations; one in 45 seconds.

    Args:
        prompt (str): What to show.
        size (tuple[int, int]): Width and height wanted.
        seed (int): Another number gives another picture.

    Returns:
        bytes: The picture.
    """
    from urllib.parse import quote
    wait = _free_at.get("pollinations", 0) - time.monotonic()
    if wait > 0:
        time.sleep(min(wait, 50))
    _free_at["pollinations"] = time.monotonic() + 46
    k = 768 / max(size)
    return hub.get("pollinations", "https://image.pollinations.ai/prompt/" + quote(prompt[:700], safe=""), {"width": int(size[0] * k), "height": int(size[1] * k), "seed": seed, "safe": "true"}, kind="bytes", ttl=0, timeout=90, largest=20_000_000)


def _horde(prompt: str, size: tuple[int, int], seed: int) -> bytes:
    """A picture from the AI Horde; waits for a volunteer.

    Args:
        prompt (str): What to show.
        size (tuple[int, int]): Width and height wanted.
        seed (int): Another number gives another picture.

    Returns:
        bytes: The picture.

    Raises:
        ValueError: When nobody took it in time.
    """
    at, k = "https://aihorde.net/api/v2/generate/", 640 / max(size)
    body = {"prompt": prompt[:900], "nsfw": False, "censor_nsfw": True, "r2": False, "params": {"width": int(size[0] * k) // 64 * 64, "height": int(size[1] * k) // 64 * 64, "steps": 20, "n": 1, "seed": str(seed)}}
    n = hub.get("aihorde", at + "async", body=body, ttl=0, timeout=30)["id"]
    for _ in range(50):
        time.sleep(6)
        s = hub.get("aihorde", f"{at}check/{n}", ttl=0, timeout=30) or {}
        if s.get("faulted") or s.get("is_possible") is False:
            break
        if s.get("done"):
            return base64.b64decode(hub.get("aihorde", f"{at}status/{n}", ttl=0, timeout=60, largest=20_000_000)["generations"][0]["img"])
    raise ValueError("Nobody in the AI Horde had time for the picture")


_SKIES = (("night", r"night|moon|star|dark|space|midnight", ((8, 12, 34), (38, 44, 88))), ("dusk", r"sunset|dusk|evening|romantic|love|warm|desert", ((52, 34, 88), (244, 142, 86))), ("storm", r"storm|rain|sad|monsoon|horror|fog", ((38, 48, 58), (120, 134, 142))), ("dawn", r"morning|dawn|sunrise|hope|garden|spring", ((116, 176, 214), (252, 214, 170))), ("day", r"", ((58, 128, 190), (190, 222, 236))))


def paint(prompt: str, size: tuple[int, int], seed: int = 0) -> Any:
    """A simple landscape in the colours of the words, painted here.

    Args:
        prompt (str): The words.
        size (tuple[int, int]): Width and height.
        seed (int): Another number gives another picture. Defaults to ``0``.

    Returns:
        Any: A Pillow picture.
    """
    from PIL import Image, ImageDraw, ImageFilter
    rnd, (w, h) = random.Random(f"{prompt}|{seed}"), size
    name, _, (top, low) = next(s for s in _SKIES if re.search(s[1], prompt, re.I))
    strip = Image.new("RGB", (1, 64))
    for y in range(64):
        strip.putpixel((0, y), tuple(int(a + (b - a) * (y / 63) ** 1.2) for a, b in zip(top, low)))
    im = strip.resize((w, h), Image.Resampling.BICUBIC)
    glow = Image.new("RGB", (w, h))
    x, y, r = rnd.uniform(0.2, 0.8) * w, rnd.uniform(0.18, 0.4) * h, min(w, h) * rnd.uniform(0.05, 0.09)
    light = (236, 238, 226) if name in ("night", "storm") else (255, 236, 190)
    ImageDraw.Draw(glow).ellipse((x - r * 3, y - r * 3, x + r * 3, y + r * 3), fill=tuple(c // 3 for c in light))
    from PIL import ImageChops
    im = ImageChops.add(im, glow.filter(ImageFilter.GaussianBlur(r * 1.4)))
    d = ImageDraw.Draw(im)
    if name != "storm":
        d.ellipse((x - r, y - r, x + r, y + r), fill=light)
    if name == "night":
        for _ in range(140):
            a, b, s = rnd.random() * w, rnd.random() * h * 0.6, rnd.choice((1, 1, 2, 3))
            d.ellipse((a, b, a + s, b + s), fill=(230, 232, 240))
    sea = bool(re.search(r"sea|ocean|beach|lake|river|ship|boat|wave|harbou?r|lighthouse", prompt, re.I))
    for i in range(4):
        t, base = (i + 1) / 4, h * (0.55 + 0.12 * i)
        col = tuple(int(b * (1 - t) + a * t * 0.45) for a, b in zip(top, low))
        pts, v = [(0, h)], rnd.uniform(-1, 1)
        for k in range(0, w + 40, 40):
            v = v * 0.86 + rnd.uniform(-1, 1) * 0.5
            pts.append((k, base + v * h * (0.012 if sea and i else 0.075) * (1.3 - t * 0.6)))
        d.polygon([*pts, (w, h)], fill=col)
        if re.search(r"city|street|town|mumbai|delhi|building|office", prompt, re.I) and i in (1, 2):
            a = 0.0
            while a < w:
                bw, bh = rnd.uniform(0.03, 0.08) * w, rnd.uniform(0.08, 0.34) * h
                d.rectangle((a, base - bh, a + bw, h), fill=col)
                for wy in range(int(base - bh + 8), int(base), 16):
                    for wx in range(int(a + 5), int(a + bw - 6), 12):
                        if rnd.random() < 0.35:
                            d.rectangle((wx, wy, wx + 4, wy + 6), fill=(250, 214, 140))
                a += bw + rnd.uniform(0, 6)
        if re.search(r"forest|tree|jungle|wood", prompt, re.I) and i >= 2:
            for _ in range(26):
                a, s = rnd.random() * w, rnd.uniform(0.08, 0.2) * h
                d.polygon([(a - s * 0.28, base + 14), (a, base - s), (a + s * 0.28, base + 14)], fill=tuple(int(c * 0.8) for c in col))
    return im


def fit(data: bytes, size: tuple[int, int]) -> Any:
    """Cut a picture to a size.

    Args:
        data (bytes): The picture.
        size (tuple[int, int]): Width and height.

    Returns:
        Any: A Pillow picture.

    Raises:
        ValueError: When it isn't a picture.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The service sent something that isn't a picture") from exc
    return ImageOps.fit(im.convert("RGB"), size, Image.Resampling.LANCZOS)


def picture(prompt: str, out: Path, *, look: str = "cinematic", shape: str = "wide", seed: Optional[int] = None, paint_too: bool = True) -> str:
    """Make a picture.

    Args:
        prompt (str): What it shows.
        out (Path): The jpg or png to write.
        look (str): Of ``LOOKS``. Defaults to ``'cinematic'``.
        shape (str): Of ``SHAPES``. Defaults to ``'wide'``.
        seed (Optional[int]): Another number gives another picture; by chance when omitted. Optional.
        paint_too (bool): Whether a painted landscape will do when no service answers. Defaults to ``True``.

    Returns:
        str: Who made it.

    Raises:
        ValueError: When nobody could, and painting won't do.
    """
    creative.decent(prompt)
    size, seed = SHAPES[shape], random.randrange(1, 2 ** 31) if seed is None else seed
    full, why = f"{prompt.strip().rstrip('.')}. {LOOKS.get(look, look)}. No text, no letters.", []
    ways: tuple[tuple[str, Callable[..., bytes]], ...] = (("cloudflare", _cloudflare), ("pollinations", _pollinations), ("aihorde", _horde))
    for name, way in ways if creative.setting("cloud", True) else ():
        if not hub.ready(name) or _free_at.get("off " + name, 0) > time.monotonic():
            continue
        try:
            fit(way(full, size, seed) or b"", size).save(out, quality=92)
            return hub.service(name).name
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            logger.info("No picture from %s (%s).", name, exc if isinstance(exc, ValueError) else type(exc).__name__)
            why.append(str(exc) if isinstance(exc, ValueError) else f"{hub.service(name).name} answered in a form I don't know")
            if re.search(r"limit|reach|refused|accept", why[-1]):
                _free_at["off " + name] = time.monotonic() + (300 if "limit" in why[-1] else 900)      # don't knock again at once
    if not paint_too:
        raise ValueError("No picture service answered: " + "; ".join(w.rstrip(".") for w in why or ["they are switched off"]))
    paint(prompt, size, seed).save(out, quality=92)
    return "my own brush"
