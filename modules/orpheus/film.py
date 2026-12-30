"""
modules/orpheus/film.py

Puts films together with ffmpeg: a slow camera over each picture, or a moving clip, with the voice, the words below, music that steps
back while somebody speaks, a title and an end. Only this part runs on your computer; an NVIDIA card does the compressing when it can.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

from modules.orpheus.voices import length, run

logger = logging.getLogger(__name__)
FPS = 24


@lru_cache(maxsize=1)
def encoder() -> tuple[str, ...]:
    """How to compress film here.

    Returns:
        tuple[str, ...]: The arguments for ffmpeg: the graphics card's encoder when a test with it works.
    """
    exe = shutil.which("ffmpeg")
    if exe and shutil.which("nvidia-smi"):
        r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=320x240:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, timeout=60)
        if r.returncode == 0:
            return ("-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-color_range", "tv", "-pix_fmt", "yuv420p")
    return ("-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-color_range", "tv", "-pix_fmt", "yuv420p")


def font(size: int, text: str = "", bold: bool = False) -> Any:
    """A font that has the letters of a text.

    Args:
        size (int): Its size.
        text (str): What will be written. Defaults to ``''``.
        bold (bool): Whether it should be heavy. Defaults to ``False``.

    Returns:
        Any: A Pillow font; None when no font here can write it.
    """
    from PIL import ImageFont, features
    indic = any(0x900 <= ord(c) <= 0xD7F for c in text)
    far = any(ord(c) >= 0x3000 for c in text)
    arab = any(0x600 <= ord(c) <= 0x6FF for c in text)
    if (indic or arab) and not (features.check("raqm") and features.check("fribidi")):
        return None                                               # the letters would come out in pieces
    names = ["Nirmala.ttc", "NirmalaB.ttf" if bold else "Nirmala.ttf", "NotoSansDevanagari-Regular.ttf"] if indic else ["YuGothM.ttc", "msyh.ttc", "malgun.ttf", "NotoSansCJK-Regular.ttc"] if far else ["segoeuib.ttf" if bold else "segoeui.ttf", "Arial.ttf", "Helvetica.ttc", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return None if indic or far or arab else ImageFont.load_default(size)


def wrap(d: Any, text: str, f: Any, width: float) -> list[str]:
    """A text in lines that fit.

    Args:
        d (Any): A Pillow drawing.
        text (str): The text.
        f (Any): The font.
        width (float): The most pixels.

    Returns:
        list[str]: The lines.
    """
    lines, now = [], ""
    for w in text.split():
        if now and d.textlength(f"{now} {w}", font=f) > width:
            lines.append(now)
            now = w
        else:
            now = f"{now} {w}".strip()
    return [*lines, now] if now else lines


def words_on(size: tuple[int, int], text: str, out: Path, *, big: bool = False, small: str = "") -> bool:
    """Write words on glass: below the picture, or large in the middle.

    Args:
        size (tuple[int, int]): Width and height.
        text (str): The words.
        out (Path): The png to write.
        big (bool): Whether it is a title. Defaults to ``False``.
        small (str): A line under a title. Defaults to ``''``.

    Returns:
        bool: Whether a font here could write them.
    """
    from PIL import Image, ImageDraw
    w, h = size
    px = int(min(w, h) * (0.11 if big else 0.048))
    f = font(px, text, big)
    if f is None:
        return False
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lines = wrap(d, text, f, w * 0.84)[:5]
    step = int(px * 1.3)
    y = (h - step * len(lines)) // 2 if big else h - int(h * 0.06) - step * len(lines)
    if not big:
        wide = max(d.textlength(x, font=f) for x in lines)
        d.rounded_rectangle(((w - wide) / 2 - px * 0.6, y - px * 0.3, (w + wide) / 2 + px * 0.6, y + step * len(lines) + px * 0.2), px * 0.35, fill=(0, 0, 0, 140))
    for x in lines:
        d.text(((w - d.textlength(x, font=f)) / 2, y), x, font=f, fill=(255, 255, 255, 255), stroke_width=px // 22 if big else 0, stroke_fill=(0, 0, 0, 200))
        y += step
    if big and small and (g := font(int(px * 0.4), small)):
        d.text(((w - d.textlength(small, font=g)) / 2, y + px * 0.2), small, font=g, fill=(230, 230, 230, 255), stroke_width=2, stroke_fill=(0, 0, 0, 160))
    im.save(out)
    return True


def scene(source: Path, seconds: float, out: Path, size: tuple[int, int], *, captions: Sequence[tuple[float, float, str]] = (), move: int = 0, title: str = "", small: str = "", fade: float = 0.4) -> bool:
    """One scene without sound.

    Args:
        source (Path): A picture, or a clip; a short clip runs again, backwards, so that it doesn't jump.
        seconds (float): How long.
        out (Path): The mp4 to write.
        size (tuple[int, int]): Width and height.
        captions (Sequence[tuple[float, float, str]]): Words below, each with its begin and end in the scene. Optional.
        move (int): Which way the camera goes. Defaults to ``0``.
        title (str): Large words in the middle. Defaults to ``''``.
        small (str): A line under the title. Defaults to ``''``.
        fade (float): Seconds from and to black. Defaults to ``0.4``.

    Returns:
        bool: Whether the words could be written.
    """
    w, h = size
    n = max(2, round(seconds * FPS))
    with tempfile.TemporaryDirectory() as tmp:
        rows = [(0.0, seconds, title)] if title else [c for c in captions if c[2].strip() and c[0] < seconds]
        panes = [(a, b, Path(tmp) / f"g{i}.png") for i, (a, b, t) in enumerate(rows) if words_on(size, t, Path(tmp) / f"g{i}.png", big=bool(title), small=small)]
        written, fade = len(panes) == len(rows), min(fade, seconds / 5)
        if source.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            z = (f"1+0.14*on/{n}", f"1.14-0.14*on/{n}", "1.12", "1.12")[move % 4]
            x = ("iw/2-(iw/zoom/2)", "iw/2-(iw/zoom/2)", f"(iw-iw/zoom)*on/{n}", f"(iw-iw/zoom)*(1-on/{n})")[move % 4]
            base = f"[0:v]scale={w * 2}:{h * 2}:force_original_aspect_ratio=increase,crop={w * 2}:{h * 2},zoompan=z='{z}':x='{x}':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={FPS}"
            args = ["-i", str(source)]
        else:
            args = ["-i", str(source)]
            base = f"[0:v]fps={FPS},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
            have = length(source)
            if have and have < seconds - 0.1:
                frames = max(2, int(have * FPS))
                base += f",split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1,loop=-1:{2 * frames}:0"
        base += f",setsar=1,trim=end_frame={n},setpts=N/({FPS}*TB)"
        for i, (a, b, p) in enumerate(panes, 1):
            args += ["-loop", "1", "-i", str(p)]
            at, end = max(0.0, a), min(seconds, b)
            base += f"[p{i}];[{i}:v]format=rgba,fade=in:st={at + 0.05:.2f}:d=0.25:alpha=1,fade=out:st={max(at, end - 0.25):.2f}:d=0.25:alpha=1[g{i}];[p{i}][g{i}]overlay=0:0:shortest=1:enable='between(t,{at:.2f},{end:.2f})'"
        run([*args, "-filter_complex", base + (f",fade=in:st=0:d={fade:.2f},fade=out:st={seconds - fade:.2f}:d={fade:.2f}" if fade > 0.02 else "") + ",scale=in_range=auto:out_range=tv,format=yuv420p,setparams=range=limited[v]", "-map", "[v]", "-frames:v", str(n), "-r", str(FPS), "-an", *encoder(), str(out)])
    return written


def stamp(t: float) -> str:
    """A time as subtitles write it.

    Args:
        t (float): Seconds.

    Returns:
        str: ``00:01:02,500``.
    """
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def subtitles(rows: Sequence[tuple[float, float, str]], out: Path) -> Path:
    """Write a subtitle file.

    Args:
        rows (Sequence[tuple[float, float, str]]): Begin, end and words.
        out (Path): The srt.

    Returns:
        Path: The same.
    """
    out.write_text("\n".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{t}\n" for i, (a, b, t) in enumerate(((a, b, t) for a, b, t in rows if t.strip()), 1)), encoding="utf-8")
    return out


def join(scenes: Sequence[Path], out: Path, *, voices: Sequence[tuple[float, Path]] = (), music: Optional[Path] = None, loud: float = 0.35, title: str = "") -> Path:
    """Put scenes, voices and music together.

    Args:
        scenes (Sequence[Path]): The scenes in their order.
        out (Path): The mp4 to write.
        voices (Sequence[tuple[float, Path]]): When each voice begins, and its file. Optional.
        music (Optional[Path]): Music or a song. Optional.
        loud (float): How loud the music is; it steps back while somebody speaks. Defaults to ``0.35``.
        title (str): Kept in the file. Defaults to ``''``.

    Returns:
        Path: The film.
    """
    name = re.sub(r"[^\w .,!?-]", "", title)
    with tempfile.TemporaryDirectory() as tmp:
        plan = Path(tmp) / "l.txt"
        rows = [p.resolve().as_posix().replace("'", "'\\''") for p in scenes]
        plan.write_text("".join(f"file '{r}'\n" for r in rows), encoding="utf-8")
        total = sum(length(p) for p in scenes)
        args, f, tracks = ["-f", "concat", "-safe", "0", "-i", str(plan)], [], []
        for i, (at, p) in enumerate(voices, 1):
            args += ["-i", str(p)]
            f.append(f"[{i}:a]aresample=44100,aformat=channel_layouts=stereo,adelay={int(at * 1000)}:all=1[v{i}]")
        if voices:
            f.append("".join(f"[v{i}]" for i in range(1, len(voices) + 1)) + f"amix=inputs={len(voices)}:normalize=0:dropout_transition=0,apad,atrim=0:{total:.3f}" + (",asplit=2[say][key]" if music else "[say]"))
            tracks.append("[say]")
        if music:
            k = len(voices) + 1
            args += ["-stream_loop", "-1", "-i", str(music)]
            f.append(f"[{k}:a]aresample=44100,aformat=channel_layouts=stereo,atrim=0:{total:.3f},volume={loud if voices else 1.0},afade=out:st={max(0.0, total - 2.5):.2f}:d=2.5" + ("[m];[m][key]sidechaincompress=threshold=0.03:ratio=6:attack=60:release=500[mus]" if voices else "[mus]"))
            tracks.append("[mus]")
        sound = ["-an"]
        if tracks:
            f.append("".join(tracks) + (f"amix=inputs={len(tracks)}:normalize=0," if len(tracks) > 1 else "") + "alimiter=limit=0.95[a]")
            sound = ["-filter_complex", ";".join(f), "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
        run([*args, *sound, "-c:v", "copy", "-t", f"{total:.3f}", "-movflags", "+faststart", "-metadata", f"title={name}", str(out)])
    return out
