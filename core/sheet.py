"""
core/sheet.py

A sheet to draw on with boxes, lines, pictures and words, saved as SVG, PDF, PNG or JPG. Words are measured, wrapped and made smaller
until they fit their box, so nothing runs over an edge.
"""
from __future__ import annotations

import base64
import html
import math
from pathlib import Path
from typing import Any, Optional, Sequence

#: Colours that can be told apart, also by colour-blind eyes, in this order.
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, SOFT, RULE = "#1d2228", "#5b6670", "#c9d1d7"


def tint(colour: str, share: float = 0.14) -> str:
    """A light version of a colour, for areas behind dark words.

    Args:
        colour (str): Such as "#257de0".
        share (float): How much of it is left; the rest is white. Defaults to ``0.14``.

    Returns:
        str: The colour.
    """
    return "#" + "".join(f"{round(255 - (255 - int(colour[i:i + 2], 16)) * share):02x}" for i in (1, 3, 5))


def width(text: str, size: float, bold: bool = False) -> float:
    """How wide a line is.

    Args:
        text (str): The line.
        size (float): The size of its letters.
        bold (bool): Whether it is heavy. Defaults to ``False``.

    Returns:
        float: In the units of the sheet.
    """
    import fitz
    known = "".join(c if ord(c) < 256 else "n" for c in text)
    more = sum(0.45 for c in text if ord(c) >= 0x2E80)                      # Chinese and Japanese signs are as wide as they are high
    return fitz.get_text_length(known, fontname="hebo" if bold else "helv", fontsize=size) + more * size


def lines_of(text: str, size: float, most: float, bold: bool = False) -> list[str]:
    """A text in lines that aren't wider than a box.

    Args:
        text (str): The text; its own line breaks stay.
        size (float): The size of its letters.
        most (float): The width.
        bold (bool): Whether it is heavy. Defaults to ``False``.

    Returns:
        list[str]: A text in lines that aren't wider than a box.
    """
    out = []
    for part in str(text).split("\n"):
        now = ""
        for w in part.split() or [""]:
            if now and width(f"{now} {w}", size, bold) > most:
                out.append(now)
                now = w
            else:
                now = f"{now} {w}".strip()
        out.append(now)
    return out


class Sheet:
    """A drawing that is kept as a list of things and can be saved in several forms."""

    def __init__(self, w: float, h: float, ground: str = "#ffffff", title: str = "") -> None:
        """Take a sheet.

        Args:
            w (float): Its width, in points.
            h (float): Its height.
            ground (str): Its colour; "" for a clear one. Defaults to white.
            title (str): What it shows. Defaults to ``''``.
        """
        self.w, self.h, self.ground, self.title = float(w), float(h), ground, title
        self.things: list[tuple] = []

    def box(self, x: float, y: float, w: float, h: float, fill: str = "", line: str = "", thick: float = 1.2, round_: float = 0) -> None:
        """A rectangle.

        Args:
            x (float): Its left side.
            y (float): Its top.
            w (float): Its width.
            h (float): Its height.
            fill (str): The colour inside. Defaults to none.
            line (str): The colour of its edge. Defaults to none.
            thick (float): The width of the edge. Defaults to ``1.2``.
            round_ (float): The radius of its corners. Defaults to ``0``.
        """
        self.things.append(("box", x, y, w, h, fill, line, thick, min(round_, w / 2, h / 2)))

    def oval(self, x: float, y: float, rx: float, ry: float, fill: str = "", line: str = "", thick: float = 1.2) -> None:
        """An ellipse.

        Args:
            x (float): Its middle.
            y (float): Its middle.
            rx (float): Half its width.
            ry (float): Half its height.
            fill (str): The colour inside. Defaults to none.
            line (str): The colour of its edge. Defaults to none.
            thick (float): The width of the edge. Defaults to ``1.2``.
        """
        self.things.append(("oval", x, y, rx, ry, fill, line, thick))

    def shape(self, points: Sequence[tuple[float, float]], fill: str = "", line: str = "", thick: float = 1.2) -> None:
        """A closed shape with corners.

        Args:
            points (Sequence[tuple[float, float]]): The corners.
            fill (str): The colour inside. Defaults to none.
            line (str): The colour of its edge. Defaults to none.
            thick (float): The width of the edge. Defaults to ``1.2``.
        """
        self.things.append(("shape", list(points), fill, line, thick))

    def line(self, points: Sequence[tuple[float, float]], colour: str = INK, thick: float = 1.2, arrow: bool = False, dash: bool = False) -> None:
        """A line through points.

        Args:
            points (Sequence[tuple[float, float]]): They.
            colour (str): Its colour. Optional.
            thick (float): Its width. Defaults to ``1.2``.
            arrow (bool): Whether it ends in an arrow. Defaults to ``False``.
            dash (bool): Whether it is broken. Defaults to ``False``.
        """
        pts = list(points)
        if arrow and len(pts) > 1:
            (ax, ay), (bx, by) = pts[-2], pts[-1]
            d, s = math.hypot(bx - ax, by - ay) or 1, 5 + thick * 2.2
            ux, uy = (bx - ax) / d, (by - ay) / d
            pts[-1] = (bx - ux * s * 0.8, by - uy * s * 0.8)
            self.things.append(("line", pts, colour, thick, dash))
            self.shape([(bx, by), (bx - ux * s - uy * s * 0.45, by - uy * s + ux * s * 0.45), (bx - ux * s + uy * s * 0.45, by - uy * s - ux * s * 0.45)], colour)
        else:
            self.things.append(("line", pts, colour, thick, dash))

    def picture(self, x: float, y: float, w: float, h: float, file: Path) -> None:
        """A picture; it fills the box and what stands over is cut off.

        Args:
            x (float): The left side.
            y (float): The top.
            w (float): The width.
            h (float): The height.
            file (Path): A JPG or PNG.
        """
        import io

        from PIL import Image, ImageOps
        with Image.open(file) as im:
            k = min(2.5, 2200 / max(w, h))
            got = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (max(1, round(w * k)), max(1, round(h * k))))
        b = io.BytesIO()
        got.save(b, "JPEG", quality=88)
        self.things.append(("picture", x, y, w, h, b.getvalue()))

    def words(self, x: float, y: float, w: float, h: float, text: str, size: float = 12, colour: str = INK, bold: bool = False, at: str = "middle", top: bool = False, least: float = 5) -> float:
        """Words inside a box, made smaller until they fit.

        Args:
            x (float): The left side of the box.
            y (float): Its top.
            w (float): Its width.
            h (float): Its height.
            text (str): The words.
            size (float): The largest size of the letters. Defaults to ``12``.
            colour (str): Their colour. Optional.
            bold (bool): Whether they are heavy. Defaults to ``False``.
            at (str): "start", "middle" or "end". Defaults to ``'middle'``.
            top (bool): Whether they begin at the top instead of the middle. Defaults to ``False``.
            least (float): The smallest size. Defaults to ``5``.

        Returns:
            float: Where the last line ends.
        """
        text = str(text or "").strip()
        if not text:
            return y
        while True:
            rows = lines_of(text, size, w, bold)
            if size <= least or len(rows) * size * 1.25 <= h + 0.5 and max(width(r, size, bold) for r in rows) <= w + 0.5:
                break
            size = max(least, size * 0.94)
        step = size * 1.25
        rows = rows[:max(1, int((h + 0.5) // step))]
        y0 = y if top else y + (h - step * len(rows)) / 2
        for i, r in enumerate(rows):
            self.things.append(("words", {"start": x, "middle": x + w / 2, "end": x + w}[at], y0 + i * step + size * 0.95, r, size, colour, bold, at))
        return y0 + step * len(rows)

    def svg(self) -> str:
        """The sheet as SVG.

        Returns:
            str: The source.
        """
        n = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")                                                    # noqa: E731
        look = lambda fill, line, thick: f'fill="{fill or "none"}"' + (f' stroke="{line}" stroke-width="{n(thick)}"' if line else "")     # noqa: E731
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n(self.w)} {n(self.h)}" width="{n(self.w)}" height="{n(self.h)}" font-family="\'Segoe UI\', Helvetica, Arial, sans-serif">', f"<title>{html.escape(self.title)}</title>"]
        if self.ground:
            out.append(f'<rect width="{n(self.w)}" height="{n(self.h)}" fill="{self.ground}"/>')
        for k, *a in self.things:
            if k == "box":
                out.append(f'<rect x="{n(a[0])}" y="{n(a[1])}" width="{n(a[2])}" height="{n(a[3])}" rx="{n(a[7])}" {look(*a[4:7])}/>')
            elif k == "oval":
                out.append(f'<ellipse cx="{n(a[0])}" cy="{n(a[1])}" rx="{n(a[2])}" ry="{n(a[3])}" {look(*a[4:7])}/>')
            elif k == "shape":
                out.append(f'<polygon points="{" ".join(f"{n(p)},{n(q)}" for p, q in a[0])}" {look(*a[1:4])}/>')
            elif k == "line":
                dash = ' stroke-dasharray="6 4"' if a[3] else ""
                out.append(f'<polyline points="{" ".join(f"{n(p)},{n(q)}" for p, q in a[0])}" fill="none" stroke="{a[1]}" stroke-width="{n(a[2])}" stroke-linejoin="round"{dash}/>')
            elif k == "picture":
                out.append(f'<image x="{n(a[0])}" y="{n(a[1])}" width="{n(a[2])}" height="{n(a[3])}" href="data:image/jpeg;base64,{base64.b64encode(a[4]).decode()}"/>')
            else:
                heavy = ' font-weight="700"' if a[5] else ""
                out.append(f'<text x="{n(a[0])}" y="{n(a[1])}" font-size="{n(a[3])}" fill="{a[4]}" text-anchor="{a[6]}"{heavy}>{html.escape(a[2])}</text>')
        return "\n".join([*out, "</svg>\n"])

    def onto(self, page: Any) -> None:
        """Draw it on a page of a PDF.

        Args:
            page (Any): A page of PyMuPDF.
        """
        import fitz
        c = lambda s: tuple(int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)) if s else None                     # noqa: E731
        if self.ground:
            page.draw_rect(page.rect, color=None, fill=c(self.ground), width=0)
        for k, *a in self.things:
            if k == "box":
                x, y, w, h, fill, line, thick, r = a
                page.draw_rect(fitz.Rect(x, y, x + w, y + h), color=c(line), fill=c(fill), width=thick if line else 0, radius=min(0.5, r / min(w, h)) if r and min(w, h) > 0 else None)
            elif k == "oval":
                page.draw_oval(fitz.Rect(a[0] - a[2], a[1] - a[3], a[0] + a[2], a[1] + a[3]), color=c(a[5]), fill=c(a[4]), width=a[6] if a[5] else 0)
            elif k == "shape":
                page.draw_polyline([fitz.Point(*p) for p in a[0]], color=c(a[2]), fill=c(a[1]), width=a[3] if a[2] else 0, closePath=True)
            elif k == "line":
                page.draw_polyline([fitz.Point(*p) for p in a[0]], color=c(a[1]), width=a[2], dashes="[6 4] 0" if a[3] else None, lineJoin=1)
            elif k == "picture":
                page.insert_image(fitz.Rect(a[0], a[1], a[0] + a[2], a[1] + a[3]), stream=a[4])
            else:
                x, y, text, size, colour, bold, at = a
                if all(ord(ch) < 256 for ch in text):
                    wide = width(text, size, bold)
                    page.insert_text((x - {"start": 0, "middle": wide / 2, "end": wide}[at], y), text, fontsize=size, fontname="hebo" if bold else "helv", color=c(colour))
                else:                                                               # other letters are joined and placed by the layout engine
                    wide = width(text, size, bold) * 1.6 + 20
                    left = x - {"start": 0, "middle": wide / 2, "end": wide}[at]
                    page.insert_htmlbox(fitz.Rect(left, y - size * 0.95, left + wide, y + size * 0.9), f'<p style="margin:0;font-family:sans-serif;font-size:{size}px;line-height:1.2;color:{colour};text-align:{ {"start": "left", "middle": "center", "end": "right"}[at]};{"font-weight:bold" if bold else ""}">{html.escape(text)}</p>')

    def save(self, path: Path, dots: Optional[int] = None) -> Path:
        """Save it.

        Args:
            path (Path): Where to: ``.svg``, ``.pdf``, ``.png``, ``.jpg`` or ``.webp``.
            dots (Optional[int]): The longer side of a picture in pixels. Optional.

        Returns:
            Path: The file.
        """
        return save([self], path, dots)


def save(sheets: Sequence[Sheet], path: Path, dots: Optional[int] = None) -> Path:
    """Save sheets: all of them in a PDF, the first in any other form.

    Args:
        sheets (Sequence[Sheet]): They.
        path (Path): Where to; the ending says how.
        dots (Optional[int]): The longer side of a picture in pixels. Optional.

    Returns:
        Path: The file.
    """
    import fitz
    kind = path.suffix[1:].lower()
    if kind == "svg":
        path.write_text(sheets[0].svg(), encoding="utf-8")
        return path
    with fitz.open() as d:
        for s in sheets if kind == "pdf" else sheets[:1]:
            s.onto(d.new_page(width=s.w, height=s.h))
        if kind == "pdf":
            d.set_metadata({"title": sheets[0].title, "producer": "Hestia"})
            d.save(path, garbage=4, deflate=True)
            return path
        s = sheets[0]
        k = (dots or max(1600, min(4000, max(s.w, s.h) * 2))) / max(s.w, s.h)
        pix = d[0].get_pixmap(matrix=fitz.Matrix(k, k), alpha=not s.ground and kind in ("png", "webp"))
        if kind == "png":
            pix.save(path)
        else:
            from PIL import Image
            im = Image.frombytes("RGBA" if pix.alpha else "RGB", (pix.width, pix.height), pix.samples)
            (im if kind != "jpg" else im.convert("RGB")).save(path, quality=92)
    return path
