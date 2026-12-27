"""Look at pictures and videos: describe them, read their text and find similar ones."""

# modules/iris/analyser.py

import base64
import json
import logging
import requests
from pathlib import Path
from PIL import Image, ExifTags
import io
import re
import tempfile
from datetime import datetime

from core.image_formats import HEIC_EXTENSIONS, enable_heic

from . import video as video_mod


def _extract_exif(image: "Image.Image") -> dict:
    """Pull date-taken, GPS coordinates, and camera make/model out of an
    already-open PIL Image's EXIF data. Returns an empty
    dict — never raises — for an image with no EXIF block at all (very
    common: screenshots, downloaded/re-saved images, most PNGs), a
    malformed one, or any of the individual tags being absent.

    Args:
        image ('Image.Image'): The image to work on.

    Returns:
        dict: The parsed exif.
    """
    result: dict = {}
    try:
        exif = image.getexif()
        if not exif:
            return result
        tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}

        date_str = tags.get("DateTimeOriginal") or tags.get("DateTime")
        if date_str:
            try:
                result["date_taken"] = datetime.strptime(
                    str(date_str), "%Y:%m:%d %H:%M:%S"
                ).isoformat()
            except ValueError:
                pass  # unexpected date format — skip rather than guess

        if tags.get("Make"):
            result["camera_make"] = str(tags["Make"]).strip()
        if tags.get("Model"):
            result["camera_model"] = str(tags["Model"]).strip()

        gps_info = exif.get_ifd(ExifTags.IFD.GPSInfo) if hasattr(exif, "get_ifd") else None
        if gps_info:
            lat = _gps_to_decimal(gps_info.get(2), gps_info.get(1))
            lon = _gps_to_decimal(gps_info.get(4), gps_info.get(3))
            if lat is not None:
                result["gps_lat"] = lat
            if lon is not None:
                result["gps_lon"] = lon
    except Exception as exc:  # pragma: no cover - defensive, EXIF is notoriously messy
        logging.getLogger(__name__).debug("EXIF extraction failed: %s", exc)
    return result


def _gps_to_decimal(coord, ref) -> "float | None":
    """Convert an EXIF GPS coordinate — a ((deg_num, deg_den), (min_num,
    min_den), (sec_num, sec_den)) tuple, or Pillow's newer IFDRational
    triple — plus a hemisphere reference ('N'/'S'/'E'/'W'), into decimal
    degrees. Returns None for anything that doesn't parse cleanly rather
    than guessing.

    Args:
        coord: The coordinate as degrees, minutes and seconds.
        ref: The direction, such as ``N`` or ``W``.

    Returns:
        'float | None': The converted value. None if ``not coord or not ref`` or ``(TypeError,
            ValueError, ZeroDivisionError)`` is caught.
    """
    if not coord or not ref:
        return None
    try:
        degrees, minutes, seconds = (float(v) for v in coord)
        decimal = degrees + minutes / 60.0 + seconds / 3600.0
        if str(ref).upper() in ("S", "W"):
            decimal = -decimal
        return decimal
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _load_image_base64(file_path: Path, extract_exif: bool = False) -> tuple:
    """Open, downscale, and JPEG-encode an image file to base64 — the exact
    steps `analyse_file` already does per-image, extracted so
    `IrisEngine.describe_change` can load two images the
    same way without duplicating the resize/encode logic. Returns
    (base64_str, exif_dict) — exif_dict is {} unless extract_exif=True.

    Args:
        file_path (Path): Path of the file to work on.
        extract_exif (bool): Whether to read time, place and camera too. Defaults to ``False``.

    Returns:
        tuple: The values, in a fixed order.
    """
    with Image.open(file_path) as img:
        exif_data = _extract_exif(img) if extract_exif else {}
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        img.thumbnail((1024, 1024))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("utf-8"), exif_data


# The caption/tags/mood prompt shared by photo and video-frame analysis.
_ANALYSIS_PROMPT = (
    "You are an image description assistant. "
    "You MUST respond using ONLY this exact format with no other text:\n\n"
    "CAPTION: A clear one-sentence description of the image.\n"
    "TAGS: tag1, tag2, tag3, tag4, tag5\n"
    "MOOD: oneword\n\n"
    "Example response:\n"
    "CAPTION: A group of friends laughing at a birthday party.\n"
    "TAGS: people, party, birthday, friends, celebration\n"
    "MOOD: joyful\n\n"
    "Now describe the image following this format exactly."
)


class IrisAnalyser:
    """Iris analyser."""
    def __init__(
        self,
        db,
        ollama_host: str,
        ollama_port: int,
        ollama_model: str = "llava:7b",
        embedder=None,     # ClipEmbedder | None — optional, degrades silently
        vector_index=None,  # ImageVectorIndex | None — optional, degrades silently
        video_frames: int = video_mod.DEFAULT_FRAMES,
        work_dir=None,      # where temporary video frames are written (default: system temp)
    ):
        """Initialise the ``IrisAnalyser``.

        Args:
            db: Database handle.
            ollama_host (str): The computer that runs Ollama.
            ollama_port (int): The port of Ollama.
            ollama_model (str): The model that looks at pictures. Defaults to ``'llava:7b'``.
            embedder: Turns text into numbers that carry its meaning; loaded when left out.
            vector_index: The search by meaning. Optional.
            video_frames (int): How many pictures of a video are looked at. Defaults to
                ``video_mod.DEFAULT_FRAMES``.
            work_dir: Path of the work folder. Optional.
        """
        self.db = db
        self.ollama_host = ollama_host
        self.ollama_port = ollama_port
        self.ollama_model = ollama_model
        self.embedder = embedder
        self.vector_index = vector_index
        self.video_frames = video_frames
        self.work_dir = str(work_dir) if work_dir else None
        self.logger = logging.getLogger(__name__)

    def analyse_file(self, file_id: int) -> bool:
        """Describe one photo and save the description.

        Args:
            file_id (int): Identifier of the file.

        Returns:
            bool: True for yes, False for no.

        Raises:
            RuntimeError: If ``not response``.
        """
        try:
            file_record = self.db.get_file(file_id)
            if not file_record:
                self.logger.error(f"File ID {file_id} not found in DB.")
                return False
            file_path = Path(file_record.get("file_path"))
            file_type = file_record.get("file_type", "")
            if not file_path.exists():
                self.logger.error(f"File not found on disk: {file_path}")
                return False
            if file_type == "video":
                return self._analyse_video(file_id, file_path)
            if file_type != "image":
                return True
  
            UNSUPPORTED_EXTS = {'.heic', '.heif', '.raw', '.nef', '.cr2',
                                '.arw', '.dng', '.orf', '.sr2'}
            if enable_heic():
                UNSUPPORTED_EXTS -= HEIC_EXTENSIONS
            if file_path.suffix.lower() in UNSUPPORTED_EXTS:
                self.logger.info(f"Skipping unsupported format: {file_path.name}")
                return True
            self.logger.info(f"Analysing image: {file_path}")
            image_base64, exif_data = _load_image_base64(file_path, extract_exif=True)

            if exif_data:
                try:
                    self.db.update_file_exif(file_id, **exif_data)
                except Exception as exc:
                    self.logger.warning(f"Failed to store EXIF for file {file_id}: {exc}")

            # Semantic embedding is independent of the caption LLM call below
            # (different failure modes — a slow/unavailable Ollama vision
            # model shouldn't block CLIP indexing, and vice versa), so it
            # runs as its own best-effort step. Both `embedder` and
            # `vector_index` are optional and silently no-op if unavailable.
            self._embed_and_index(file_id, file_path)

            prompt = _ANALYSIS_PROMPT
            response = self._send_to_ollama(image_base64, prompt)
            if not response:
                raise RuntimeError("Empty response from Ollama")
            # Parse and update DB, always mark processed, handle errors
            try:
                caption, tags, mood = self._parse_response(response)

                # Ensure safe defaults
                caption = caption or "Unlabeled photo"
                tags = tags or "photo"
                mood = mood or "neutral"

                # Convert tags to JSON string
                tags_json = json.dumps([t.strip() for t in tags.split(",") if t.strip()])

                # Write to DB
                self.db.update_file_analysis(
                    file_id,
                    caption,
                    tags_json,
                    None,       # objects (not used yet)
                    mood,
                    False,      # is_sensitive
                    None        # blur_score
                )

                # Mark as processed
                self.db.mark_file_processed(file_id)

                # Photos that look like they hold text (screenshots, documents, whiteboards, signs) get their text
                # read and stored, so search finds them by what they say. Best effort, never fails the analysis.
                if getattr(self, "ocr_on_analyse", True):
                    try:
                        from modules.iris import ocr as _ocr
                        if _ocr.looks_textual(caption, tags, str(file_path)):
                            text, engine = _ocr.read_text(str(file_path), self.vision_prompt,
                                                          getattr(self, "ocr_lang", "eng"))
                            if hasattr(self.db, "set_ocr_text"):
                                self.db.set_ocr_text(file_id, text, engine or "none")
                    except Exception as exc:
                        self.logger.info(f"OCR skipped for file {file_id}: {exc}")

                return True

            except Exception as e:
                self.logger.error(f"Parse/update failed for file {file_id}: {e}")
                return False
        except Exception as e:
            self.logger.error(f"Error analysing file {file_id}: {e}")
            try:
                self.db.mark_file_error(file_id, str(e))  # retryable, unlike mark_file_processed
            except Exception:
                logging.getLogger(__name__).debug("ignored error in analyse_file", exc_info=True)
            return False

    def _analyse_video(self, file_id: int, file_path: Path) -> bool:
        """Caption and index a video from a few evenly spaced frames.

        Each sampled frame is captioned by the vision model; the captions and
        tags are merged into one record for the video, and the frames' CLIP
        embeddings are averaged into one embedding under the video's own
        file_id (see modules/iris/video.py). Raises on failure so analyse_file's
        handler records a retryable error, as it does for a photo: no frames
        readable (OpenCV missing, unsupported codec) or no caption from the
        model at all. Frames are written to a temporary folder and deleted.

        Args:
            file_id (int): Identifier of the file.
            file_path (Path): Path of the file to work on.

        Returns:
            bool: True for yes, False for no.

        Raises:
            RuntimeError: If ``not results``.
        """
        self.logger.info(f"Analysing video: {file_path}")
        info = video_mod.probe_video(file_path)
        if info is not None:
            try:
                self.db.update_video_info(file_id, info.duration_seconds or None)
            except Exception as exc:
                self.logger.warning(f"Failed to store video length for file {file_id}: {exc}")

        with tempfile.TemporaryDirectory(dir=self.work_dir, prefix="iris_frames_") as tmp:
            frames = video_mod.sample_frames(file_path, tmp, self.video_frames)
            if not frames:
                raise RuntimeError(
                    "couldn't read any frames from this video (OpenCV missing, "
                    "or a codec it can't open)"
                )
            if self.embedder is not None and self.vector_index is not None:
                try:
                    vector = video_mod.video_embedding(self.embedder, frames)
                    if vector is not None:
                        self.vector_index.upsert(file_id, vector)
                except Exception as exc:
                    self.logger.warning(f"[Iris] Video embedding failed for file {file_id}: {exc}")

            results = []
            for frame in frames:
                image_base64, _ = _load_image_base64(frame)
                response = self._send_to_ollama(image_base64, _ANALYSIS_PROMPT)
                if response:
                    results.append(self._parse_response(response))
            if not results:
                raise RuntimeError("Empty response from Ollama")

        caption, tags, mood = video_mod.combine_frame_results(results)
        self.db.update_file_analysis(
            file_id, caption, json.dumps(tags), None, mood, False, None
        )
        self.db.mark_file_processed(file_id)
        return True

    def _embed_and_index(self, file_id: int, file_path: Path) -> None:
        """Best-effort: compute a CLIP embedding for this image and upsert it
        into the vector index, keyed by Iris's own file_id. Never raises —
        a missing/unavailable embedder or vector_index (e.g. torch not
        installed) must not block caption analysis, which is the primary
        path this method is called from.

        Args:
            file_id (int): Identifier of the file.
            file_path (Path): Path of the file to work on.
        """
        if self.embedder is None or self.vector_index is None:
            return
        try:
            vector = self.embedder.embed_image(file_path)
            if vector is None:
                return
            self.vector_index.upsert(file_id, vector)
        except Exception as e:
            self.logger.warning(f"[Iris] Embedding step failed for file {file_id}: {e}")

    def vision_prompt(self, path: str, prompt: str) -> str:
        """Ask the vision model *prompt* about the image at *path* (used for OCR fallback and photo questions).

        Args:
            path (str): Where the picture is.
            prompt (str): What the language model is asked.

        Returns:
            str: The finished text.
        """
        b64 = _load_image_base64(Path(path))[0]
        if not b64:
            return ""
        return self._send_to_ollama(b64, prompt)

    def _send_to_ollama(self, images: "str | list", prompt: str) -> str:
        """*images* is a single base64 string (the normal single-photo
        analysis case) or a list of them — llava's ollama API accepts
        multiple images in one call, which is exactly what "describe what
        changed between these two photos" needs: one call
        with both images, not two separate single-image analyses stitched
        together after the fact (which would lose any direct comparison
        the model could make between them).

        Args:
            images ('str | list'): The picture or pictures, as text.
            prompt (str): Prompt sent to the language model.

        Returns:
            str: The text.
        """
        image_list = images if isinstance(images, list) else [images]
        url = f"http://{self.ollama_host}:{self.ollama_port}/api/generate"
        payload = {
            "model": self.ollama_model,
            "prompt": prompt,
            "images": image_list,
            "stream": False
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")
        except Exception as e:
            self.logger.error(f"Ollama API error: {e}")
            return ""

    def run_batch(self, limit: int = 10) -> dict:
        """Describe the photos that are waiting.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            dict: A dictionary with ``analysed`` and ``errors``.
        """
        analysed = 0
        errors = 0

        for _ in range(limit):
            item = self.db.get_next_queued()
            if not item:
                break

            queue_id = item["id"]
            file_id = item["file_id"]

            self.db.mark_queue_processing(queue_id)

            try:
                result = self.analyse_file(file_id)

                if result is True:
                    self.db.mark_queue_done(queue_id)
                    analysed += 1
                else:
                    self.db.mark_queue_failed(queue_id, "Analysis returned False")
                    errors += 1

            except Exception as e:
                self.db.mark_queue_failed(queue_id, str(e))
                errors += 1

        return {"analysed": analysed, "errors": errors}

    def _parse_response(self, response: str):
        """Take caption, tags and mood out of the vision model's answer.

        Args:
            response (str): Response to inspect.

        Returns:
            The parsed response.
        """
        caption = tags = mood = None

        # Try structured parse first
        cap_match  = re.search(r"CAPTION:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
        tag_match  = re.search(r"TAGS:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
        mood_match = re.search(r"MOOD:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)

        if cap_match:
            caption = cap_match.group(1).strip()
        if tag_match:
            tags = tag_match.group(1).strip()
        if mood_match:
            mood = mood_match.group(1).strip()

        # Fallback: if structured parse failed, use free-form response as caption
        if not caption and response.strip():
            lines = [l.strip() for l in response.strip().splitlines() if l.strip()]
            # Use first non-empty line as caption (truncated to 200 chars)
            caption = lines[0][:120] if lines else response[:200]
            # Extract last word of response as mood fallback
            words = response.split()
            mood = mood or (words[-1].strip('.,!?').lower() if words else "neutral")
            # Use all lines joined as tags fallback
            tags = tags or "photo"

        return caption, tags, mood