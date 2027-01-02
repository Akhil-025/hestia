"""
modules/iris/iris_engine.py

IrisEngine: single entry point for Iris image/video/audio ingestion and search.
"""
from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
from modules.base import BaseModule  
import logging
import asyncio
import json
import re
from .config import get_config, IrisConfig
from pathlib import Path
from typing import Any, Optional
from .db import IrisDB
from .ingestion import FileIngestor
from .embeddings import ClipEmbedder, ImageVectorIndex, filter_hits
from . import video as video_mod
from . import detection as detection_mod
from .faces import FaceService, OpenCVFaceBackend
try:
    from .analyser import IrisAnalyser, _load_image_base64
except ImportError:
    IrisAnalyser = None
    _load_image_base64 = None
    logging.warning("[Iris] requests library not available, IrisAnalyser disabled.")

logger = logging.getLogger(__name__)

# Breadboard photo check. Deliberately small: one vision-model
# call on one photo, looking only for faults that can be SEEN. It is not PCB
# fault classification and it cannot measure anything, so the reply format
# forces a verdict the engine can hold the model to, and the spoken answer
# always says it was a visual check.
_CIRCUIT_PROMPT = (
    "You are helping a hobbyist check a photo of a breadboard circuit. "
    "Look ONLY for problems you can actually see in this photo, such as:\n"
    "- a component leg or jumper end that is not seated in a hole, or a bent leg "
    "touching a neighbouring leg;\n"
    "- an LED that looks reversed relative to the others, or an LED with no "
    "resistor in series;\n"
    "- an electrolytic capacitor or other polarised part whose stripe or long leg "
    "looks reversed;\n"
    "- two wires or legs in the same row that would short;\n"
    "- an IC not straddling the centre channel;\n"
    "- a power rail with no supply wire, or red and black wires that look swapped.\n"
    "Do not invent parts you cannot see. You cannot measure voltage or test the "
    "circuit, so never say it works.\n"
    "If the image is too blurry or dark, or does not show a breadboard, say CANNOT_TELL "
    "and why.\n\n"
    "Reply in EXACTLY this format and nothing else:\n"
    "VERDICT: LOOKS_OK or POSSIBLE_PROBLEMS or CANNOT_TELL\n"
    "FINDINGS:\n"
    "- one short line per problem or reason, saying where in the photo it is\n"
    "(write '- none' under FINDINGS when the verdict is LOOKS_OK)"
)
_CIRCUIT_VERDICTS = ("LOOKS_OK", "POSSIBLE_PROBLEMS", "CANNOT_TELL")
_CIRCUIT_NOTE = "That is a visual check only; I can't test the circuit, so check it against your schematic."
_MAX_CIRCUIT_FINDINGS = 8


def parse_circuit_reply(reply: str) -> dict:
    """Read the vision model's reply to ``_CIRCUIT_PROMPT``.

    Returns ``{"verdict": one of _CIRCUIT_VERDICTS or "UNREADABLE", "findings": [...]}``.
    A reply with no recognisable verdict is UNREADABLE rather than guessed at.
    A LOOKS_OK verdict that still lists problems is downgraded to
    POSSIBLE_PROBLEMS: when the model contradicts itself, the cautious reading wins.

    Args:
        reply (str): Reply text.

    Returns:
        dict: The parsed circuit reply.
    """
    text = str(reply or "")
    m = re.search(r"VERDICT\s*:\s*([A-Za-z_ ]+)", text)
    verdict = re.sub(r"[ ]+", "_", m.group(1).strip().upper()) if m else ""
    verdict = verdict if verdict in _CIRCUIT_VERDICTS else "UNREADABLE"
    findings: list[str] = []
    after = text.split("FINDINGS", 1)[1] if "FINDINGS" in text else ""
    for line in after.splitlines():
        line = line.strip()
        if not line or line.endswith(":") and not line.startswith(("-", "*")):
            continue
        item = re.sub(r"^(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if not item or re.match(r"(?i)^(none|n/a|nothing|no problems?)\b", item):
            continue
        findings.append(item[:200])
        if len(findings) >= _MAX_CIRCUIT_FINDINGS:
            break
    if verdict == "LOOKS_OK" and findings:
        verdict = "POSSIBLE_PROBLEMS"
    return {"verdict": verdict, "findings": findings}


class IrisEngine(BaseModule):               
    """Iris engine."""
    SKILLS = "modules.iris.skills"
    name = "iris"
    QUERIES = {"export_review": "query_export_review", "media_index": "query_media_index", "image_text": "query_image_text",
               "recording_text": "query_recording_text"}

    def __init__(self, hestia_llm=None, embedder=None, vector_index=None,
                 face_service=None, detector=None, camera_factory=None):
        """Initialise the ``IrisEngine``.

        Args:
            hestia_llm: Hestia's language model. Optional.
            embedder: Turns text into numbers that carry its meaning; loaded when left out.
            vector_index: The search by meaning. Optional.
            face_service: Recognises faces. Optional.
            detector: Finds things in pictures. Optional.
            camera_factory: Opens a camera; for tests. Optional.
        """
        try:
            self.config: IrisConfig = get_config()
            self.db = IrisDB(self.config.db_path)
            self.ingestor = FileIngestor(self.config, self.db)
            self.hestia_llm = hestia_llm

            # CLIP semantic search (see embeddings.py).
            # Both are injectable for tests; default to real implementations
            # that degrade to unavailable on their own if torch/chromadb
            # aren't installed, so Iris as a whole never fails to construct
            # because of this.
            self.embedder = embedder if embedder is not None else ClipEmbedder()
            self.vector_index = (
                vector_index if vector_index is not None
                else ImageVectorIndex(self.config.chroma_dir)
            )

            ollama_host = "127.0.0.1"
            ollama_port = 11434
            self.analyser = (
                IrisAnalyser(
                    self.db, ollama_host, ollama_port, "llava:7b",
                    embedder=self.embedder, vector_index=self.vector_index,
                    video_frames=getattr(self.config, "video_frames", 4),
                    work_dir=self.config.cache_dir,
                )
                if IrisAnalyser else None
            )

            # Face grouping and camera object detection. Both are
            # off by default (biometric data / opens the webcam), both load
            # their models lazily, and both are injectable for tests, so
            # neither can stop Iris constructing.
            self.faces = face_service if face_service is not None else FaceService(
                self.db,
                OpenCVFaceBackend(
                    getattr(self.config, "face_detector_model", ""),
                    getattr(self.config, "face_recognizer_model", ""),
                    min_face_size=getattr(self.config, "face_min_size", 40),
                ),
                enabled=getattr(self.config, "faces_enabled", False),
                threshold=getattr(self.config, "face_match_threshold", 0.45),
                min_cluster_size=getattr(self.config, "face_min_cluster_size", 2),
            )
            self.detector = detector if detector is not None else detection_mod.YoloDetector(
                getattr(self.config, "detector_model", "yolov8n.pt"),
                getattr(self.config, "detector_confidence", 0.4),
            )
            self._camera_factory = camera_factory if camera_factory is not None else (
                lambda: detection_mod.Camera(getattr(self.config, "camera_index", 0))
            )
            if self.analyser is not None:
                self.analyser.ocr_on_analyse = bool(getattr(self.config, "ocr_on_analyse", True))
                self.analyser.ocr_lang = str(getattr(self.config, "ocr_lang", "eng"))
            logger.info("[Iris] Engine ready")
        except Exception as e:
            logger.error(f"[Iris] Engine init failed: {e}")
            raise


    def can_handle(self, intent: str) -> bool:   
        """Accepts both the full prefixed intent name (as emitted by the NLU / used by Hecate's Tier-1.5
        direct routing) and the stripped form produced by HestiaOrchestrator._strip_module_prefix()
        before dispatch — without this, "iris_search" gets stripped to "search" and can_handle() would
        reject it, silently falling back to chat.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True for yes, False for no.
        """
        return intent in {
            "iris_search", "iris_ingest", "iris_analyse", "iris_status", "iris_query",
            "search", "ingest", "analyse", "status", "query",
            # cleanup/organisation/comparison
            # tools beyond plain ingest/search.
            "iris_find_duplicates", "find_duplicates",
            "iris_correct_caption", "correct_caption",
            "iris_organize_albums", "organize_albums",
            "iris_compare_photos", "compare_photos",
            # (re-index, find-similar), faces, objects
            "iris_reindex", "reindex",
            "iris_find_similar", "find_similar",
            "iris_scan_faces", "scan_faces",
            "iris_list_people", "list_people",
            "iris_name_person", "name_person",
            "iris_find_person", "find_person",
            "iris_forget_faces", "forget_faces",
            "iris_detect_objects", "detect_objects",
            # "does anything look wrong on this breadboard"
            "iris_check_circuit", "check_circuit",
            # Text in photos, questions about a photo, place names
            "iris_read_text", "read_text",
            "iris_ask_photo", "ask_photo",
            "iris_scan_text", "scan_text",
            "iris_resolve_places", "resolve_places",
            # What is this (and, for parts, everything Hephaestus can calculate about it)
            "iris_identify", "identify",
        }

    def query_export_review(self, params: dict) -> dict:
        """Flags blank, tiny or unreadable page images of an export.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        from PIL import Image
        pages = []
        for number, raw in enumerate(params.get("paths") or [], 1):
            path, issues = inside_data(raw), []
            if path is None:
                pages.append({"page": number, "issues": ["not a file under data/"]})
                continue
            try:
                with Image.open(path) as image:
                    low, high = image.convert("L").getextrema()
                    if low == high:
                        issues.append("blank")
                    if min(image.size) < 500:
                        issues.append("too small to read reliably")
            except OSError:
                issues.append("can't be opened")
            pages.append({"page": number, "issues": issues})
        if not pages:
            return answer(UNKNOWN, "No page images were given")
        return answer(pages=pages, clipping_checked=False)

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Send a request to the method that answers it.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = entities.get("raw_query", context.get("raw_query", "")).lower()

        # Normalise: accept both the "iris_"-prefixed intent (as emitted by
        # the NLU / used by Hecate's Tier-1.5 direct routing) and the
        # stripped form HestiaOrchestrator._strip_module_prefix() actually
        # passes to handle() for every non-trigger-tier dispatch ("iris_"
        # is in the orchestrator's known prefix list). Branching on the
        # prefixed form only, as this used to, meant the normal dispatch
        # path — intent="search"/"ingest"/"analyse"/"status" — never
        # matched anything here and silently fell through to the blank,
        # 0.0-confidence response below, even though can_handle() had
        # already reported True for that exact intent.
        canonical = intent[len("iris_"):] if intent.startswith("iris_") else intent

        if canonical in ("read_text", "ask_photo", "scan_text", "resolve_places"):
            return self._handle_text_and_places(canonical, entities, context)
        if canonical == "identify":
            return self._identify(entities, context)

        if canonical == "ingest":
            stats = self.ingest(force=bool(entities.get("force")))
            if stats.get("exceeds_quota"):
                quota_gb = stats["quota_bytes"] / 1e9
                projected_gb = stats["projected_bytes"] / 1e9
                return {
                    "response": (
                        f"Ingesting this would use about {projected_gb:.1f} GB, "
                        f"over your {quota_gb:.1f} GB storage quota — skipped. "
                        f"Free up space, raise the quota, or ingest anyway."
                    ),
                    "data": stats,
                    "confidence": 0.9,
                }
            return {
                "response": (
                    f"Media ingestion complete. "
                    f"{stats.get('ingested', 0)} files processed, "
                    f"{stats.get('duplicates_skipped', 0)} duplicates skipped."
                ),
                "data": stats,
                "confidence": 1.0,
            }

        elif canonical == "analyse":
            if re.search(r"\b(?:last|latest|newest|most recent)\b", raw) and not re.search(r"\b(?:photos|images|pictures|\d+)\b", raw):
                return self._describe_latest(raw)
            response = self.analyse(limit=20)
            return {"response": response, "data": {}, "confidence": 0.9}

        elif canonical == "status":
            # Previously had no branch at all — can_handle() accepted
            # "status"/"iris_status" but handle() silently dropped it into
            # the blank fallback below.
            return {"response": self.status(), "data": {}, "confidence": 0.9}

        elif canonical in {"search", "query"}:
            # "photos of Mom" — if the query names someone Iris has been told
            # about, answer from the face groups instead.
            person_reply = self._person_search(raw or entities.get("query", ""))
            if person_reply is not None:
                return person_reply
            result = self.search(raw or entities.get("query", ""))
            return {
                "response": result or self._no_match_message(),
                "data": {},
                "confidence": 0.85 if result else 0.3,
            }

        elif canonical == "find_duplicates":
            groups = self.find_duplicates()
            if not groups:
                response = "No duplicate or near-duplicate photos found."
            else:
                total_files = sum(len(g["files"]) for g in groups)
                response = (
                    f"Found {len(groups)} duplicate group(s) "
                    f"({total_files} files total). Largest group: "
                    f"{len(groups[0]['files'])} file(s)."
                )
            return {"response": response, "data": {"groups": groups}, "confidence": 0.9}

        elif canonical == "correct_caption":
            file_id = entities.get("file_id")
            caption = entities.get("caption")
            tags = entities.get("tags")
            if file_id is None or (caption is None and tags is None):
                return {
                    "response": "Tell me which photo and what the caption or tags should be.",
                    "data": {}, "confidence": 0.0,
                }
            ok = self.db.correct_caption(int(file_id), caption=caption, tags=tags)
            response = "Updated." if ok else "I couldn't find that photo."
            return {"response": response, "data": {"updated": ok}, "confidence": 0.9 if ok else 0.3}

        elif canonical == "organize_albums":
            albums = self.organize_into_albums()
            if not albums:
                response = "Not enough indexed photos with embeddings to organize into albums yet."
            else:
                response = f"Organized {sum(len(a['files']) for a in albums)} photos into {len(albums)} album(s)."
            return {"response": response, "data": {"albums": albums}, "confidence": 0.85 if albums else 0.4}

        elif canonical == "compare_photos":
            file_id_a = entities.get("file_id_a") or entities.get("file_id_1")
            file_id_b = entities.get("file_id_b") or entities.get("file_id_2")
            if file_id_a is None or file_id_b is None:
                return {
                    "response": "Tell me which two photos to compare.",
                    "data": {}, "confidence": 0.0,
                }
            result = self.describe_change(int(file_id_a), int(file_id_b))
            return {
                "response": result.get("description", "I couldn't compare those photos."),
                "data": result, "confidence": 0.85 if result.get("description") else 0.2,
            }

        elif canonical == "check_circuit":
            return self._circuit_reply(self.check_circuit(_as_int(entities.get("file_id"), None)))

        elif canonical == "reindex":
            stats = self.reindex_embeddings(_as_int(entities.get("limit"), 200))
            if stats["unavailable"]:
                response = ("Semantic search isn't available right now (the CLIP model or the "
                            "vector index didn't load), so there's nothing to index.")
            else:
                response = (f"Indexed {stats['indexed']} item(s) for semantic search"
                            + (f"; {stats['failed']} couldn't be read" if stats["failed"] else "")
                            + (f"; about {stats['remaining']} still to do, ask again to continue"
                               if stats["remaining"] else "")
                            + ("." if stats["indexed"] or stats["failed"] or stats["remaining"]
                               else "; everything is already indexed."))
            return {"response": response, "data": stats,
                    "confidence": 0.3 if stats["unavailable"] else 0.9}

        elif canonical == "find_similar":
            fid = _as_int(entities.get("file_id"), None)
            if fid is None:
                return {"response": "Tell me which photo to find look-alikes of.",
                        "data": {}, "confidence": 0.0}
            result = self.find_similar(fid, _as_int(entities.get("limit"), 10))
            if result.get("error"):
                return {"response": result["error"], "data": result, "confidence": 0.3}
            if not result["matches"]:
                return {"response": "I didn't find anything similar.", "data": result, "confidence": 0.5}
            lines = [f"Found {len(result['matches'])} similar photo(s):"]
            lines += [f"{i}. {self._describe(r)}" for i, r in enumerate(result["matches"], 1)]
            return {"response": "\n".join(lines), "data": result, "confidence": 0.85}

        elif canonical == "scan_faces":
            stats = self.faces.scan(_as_int(entities.get("limit"), 100))
            if not stats.get("available"):
                return {"response": stats["message"], "data": stats, "confidence": 0.5}
            response = (f"Scanned {stats['scanned']} photo(s) and found {stats['faces_found']} face(s). "
                        f"{stats['new_people']} new group(s), {stats['added_to_existing']} face(s) added "
                        f"to people I already know")
            response += f"; {stats['failed']} photo(s) couldn't be read" if stats["failed"] else ""
            response += f". {stats['remaining']} photo(s) still to scan." if stats["remaining"] else "."
            if stats["new_people"]:
                response += " Say who someone is to name them, e.g. 'Person 3 is Mom'."
            return {"response": response, "data": stats, "confidence": 0.9}

        elif canonical == "list_people":
            blocked = self.faces.unavailable_reason()
            if blocked:
                return {"response": blocked, "data": {}, "confidence": 0.5}
            people = self.faces.list_people()
            if not people:
                return {"response": "I haven't grouped any faces yet. Ask me to scan your photos for faces first.",
                        "data": {"people": []}, "confidence": 0.5}
            lines = [f"I know {len(people)} group(s) of faces:"]
            lines += [f"- {p['label']}: {p['photo_count']} photo(s)" for p in people[:20]]
            if len(people) > 20:
                lines.append(f"…and {len(people) - 20} more.")
            return {"response": "\n".join(lines), "data": {"people": people}, "confidence": 0.9}

        elif canonical == "name_person":
            blocked = self.faces.unavailable_reason()
            if blocked:
                return {"response": blocked, "data": {}, "confidence": 0.5}
            ref, name = entities.get("person"), entities.get("name")
            if ref is None or name is None:
                return {"response": "Tell me which group and who it is, e.g. 'Person 3 is Mom'.",
                        "data": {}, "confidence": 0.0}
            outcome = self.faces.name_person(ref, name)
            if not outcome["ok"]:
                return {"response": outcome["reason"], "data": outcome, "confidence": 0.3}
            response = (f"Merged them: they're all {outcome['label']} now." if outcome["merged"]
                        else f"Got it, that's {outcome['label']}.")
            return {"response": response, "data": outcome, "confidence": 0.9}

        elif canonical == "find_person":
            blocked = self.faces.unavailable_reason()
            if blocked:
                return {"response": blocked, "data": {}, "confidence": 0.5}
            reply = self._person_files_reply(entities.get("person") or entities.get("name"), "")
            return reply or {"response": "I don't know anyone by that name yet.", "data": {}, "confidence": 0.3}

        elif canonical == "forget_faces":
            counts = self.faces.forget_all()
            return {"response": (f"Done. I deleted {counts['faces']} face record(s) and "
                                 f"{counts['people']} person group(s). Your photos are untouched."),
                    "data": counts, "confidence": 0.95}

        elif canonical == "detect_objects":
            result = self.detect_objects(
                file_id=_as_int(entities.get("file_id"), None),
                seconds=_as_float(entities.get("seconds"), None),
            )
            return {"response": result["response"], "data": result.get("data", {}),
                    "confidence": result.get("confidence", 0.8)}

        return {"response": "I'm not sure how to handle that media request.", "data": {}, "confidence": 0.0}

    def query_image_text(self, params: dict) -> Optional[dict]:
        """The text in an image, for other modules through the Query Port (Pluto reading a receipt).

        Args:
            params (dict): ``path`` of the image.

        Returns:
            Optional[dict]: ``text`` and ``engine`` (``""`` when nothing could read it), or None when the file
                isn't there.
        """
        from modules.iris import ocr as ocr_mod
        path = str(params.get("path") or "")
        if not path or not Path(path).is_file():
            return None
        vision = getattr(self.analyser, "vision_prompt", None) if self.analyser else None
        text, engine = ocr_mod.read_text(path, vision, getattr(self.config, "ocr_lang", "eng"))
        return {"text": text or "", "engine": engine or ""}

    def query_recording_text(self, params: dict) -> dict:
        """What is said in a recording, with times, for a module that works on the words.

        Args:
            params (dict): ``path`` of a sound or video file.

        Returns:
            dict: ``parts`` (``start`` in seconds and ``text``), or ``problem`` with a sentence.
        """
        from modules.iris.media_skills import FILM, SOUND, hear, sound
        path = Path(str(params.get("path") or ""))
        if not path.is_file() or path.suffix.lower() not in SOUND + FILM:
            return {"problem": "That isn't a recording I can read"}
        try:
            parts = hear(sound(path), str(getattr(self.config, "transcribe_model", None) or "small"), None)
        except ValueError as exc:
            return {"problem": str(exc)}
        return {"parts": [{"start": float(p["start"]), "text": str(p["text"]).strip()} for p in parts]} if parts else {"problem": "I hear no speech in that recording"}

    def query_media_index(self, params: dict) -> list[dict]:
        """Captioned photos, for other modules through the Query Port (the memory web).

        Args:
            params (dict): What to ask for.

        Returns:
            list[dict]: ``id``, ``file_path``, ``caption``, ``tags``, ``location_name``, ``ocr_text`` (first 300
                characters) and ``date_taken`` of each captioned photo, newest first.
        """
        limit = max(1, min(int(params.get("limit") or 3000), 10000))
        rows = self.db._conn.execute(
            "SELECT id, file_path, caption, tags, location_name, ocr_text, date_taken FROM files "
            "WHERE caption IS NOT NULL AND caption<>'' ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["ocr_text"] = (d.get("ocr_text") or "")[:300]
            out.append(d)
        return out

    def get_context(self) -> dict:
        """Tell the other modules how many photos there are and what the latest show.

        Returns:
            dict: A dictionary with ``iris_total``, ``iris_processed``, ``iris_pending`` and
                ``iris_recent_captions``.
        """
        try:
            s = self.stats()
            recent = self.db.get_all_files(limit=3)
            recent_captions = [
                f.get("caption", "") for f in recent if f.get("caption")
            ]
            return {
                "iris_total":         s.get("total_files", 0),
                "iris_processed":     s.get("processed", 0),
                "iris_pending":       s.get("pending", 0),
                "iris_recent_captions": recent_captions,
            }
        except Exception:
            return {}

    def check_storage_quota(self, source_dir: str = None) -> "dict | None":
        """Returns None if no quota is configured, or if
        ingesting *source_dir* wouldn't push total ingested media past it.
        Otherwise returns a warning dict describing by how much.

        The incoming estimate sums every file under source_dir regardless
        of whether it's already ingested (duplicates get skipped at
        ingest time and don't consume additional space) — this errs
        toward warning a LITTLE early rather than under-estimating and
        letting a quota get blown past silently, which is the one failure
        mode a "guard" must never have.

        Args:
            source_dir (str): The folder with the pictures. Optional.

        Returns:
            'dict | None': A dictionary with ``exceeds_quota``, ``quota_bytes``, ``current_bytes``,
                ``estimated_incoming_bytes`` and ``projected_bytes``.
        """
        quota = getattr(self.config, "storage_quota_bytes", None)
        if not quota:
            return None

        directory = Path(source_dir or self.config.source_dir)
        if not directory.is_dir():
            return None

        try:
            incoming = sum(
                f.stat().st_size for f in directory.rglob("*") if f.is_file()
            )
        except OSError:
            return None  # can't estimate — don't block ingestion over it

        current = self.db.get_total_ingested_bytes()
        projected = current + incoming
        if projected <= quota:
            return None

        return {
            "exceeds_quota": True,
            "quota_bytes": quota,
            "current_bytes": current,
            "estimated_incoming_bytes": incoming,
            "projected_bytes": projected,
        }

    def ingest(self, source_dir: str = None, force: bool = False) -> dict:
        """Read the pictures and videos of a folder.

        Args:
            source_dir (str): Path of the source folder. Optional.
            force (bool): Do it even when it would normally be skipped. Defaults to ``False``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            dir_to_use = source_dir or self.config.source_dir

            if not force:
                quota_warning = self.check_storage_quota(dir_to_use)
                if quota_warning is not None:
                    return {**quota_warning, "ingested": 0, "duplicates_skipped": 0,
                            "errors": 0, "total_size": 0}

            coro = self.ingestor.process_directory(
                Path(dir_to_use), recursive=True
            )

            try:
                loop = asyncio.get_running_loop()

                # ⚠️ If we're already inside the event loop thread
                if loop.is_running():
                    # Offload to thread to avoid blocking loop
                    import concurrent.futures

                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(lambda: asyncio.run(coro))
                        return future.result()

            except RuntimeError:
                # No running loop
                return asyncio.run(coro)

        except Exception as e:
            logger.error(f"[Iris] Ingest error: {e}")
            return {
                "ingested": 0,
                "duplicates_skipped": 0,
                "errors": 1,
                "total_size": 0,
            }

    def _semantic_matches(self, query: str, limit: int) -> list[dict]:
        """CLIP-embedding-based matches, ranked nearest-first. Returns [] (not
        an error) whenever the embedder/vector_index aren't available or the
        query can't be embedded — this is a ranking *enhancement* over
        caption/tag search, never a hard dependency for search() to work.

        Args:
            query (str): The user's query.
            limit (int): Maximum number of items to return.

        Returns:
            list[dict]: The entries, each a ``dict``.
        """
        try:
            query_vector = self.embedder.embed_text(query)
            if query_vector is None:
                return []
            hits = self.vector_index.query(query_vector, top_k=limit)
            # Optional relevance cut-offs (off unless configured)
            hits = filter_hits(
                hits,
                _as_float(getattr(self.config, "semantic_max_distance", None), None),
                _as_float(getattr(self.config, "semantic_relative_margin", None), None),
            )
            matches = []
            for file_id, _distance in hits:
                record = self.db.get_file(file_id)
                if record:
                    matches.append(record)
            return matches
        except Exception as e:
            logger.warning(f"[Iris] Semantic search failed, falling back to caption/tag: {e}")
            return []

    def search_records(self, query: str, limit: int = 10) -> list[dict]:
        """Photo/video matches as records (not a spoken sentence) - used by the
        web UI's cross-module search.

        Same sources as ``search`` (semantic, caption, tags, detected objects),
        semantic hits first, de-duplicated by path. Date/camera filter words
        are not parsed here: this is "find everything related to X", and the
        voice/Telegram search remains the way to filter by date.

        Args:
            query (str): The user's query.
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            list[dict]: The entries, each a ``dict``.
        """
        if not query or not query.strip():
            return []
        limit = max(1, int(limit))
        merged: dict[str, dict] = {}
        for batch in (
            self._semantic_matches(query, limit),
            self.db.search_files_by_caption(query, limit),
            self.db.search_files_by_tags(query, limit),
            self._object_matches(query, limit),
        ):
            for rec in batch or []:
                path = rec.get("file_path") or str(rec.get("id"))
                merged.setdefault(path, rec)
        return list(merged.values())[:limit]

    def _no_match_message(self) -> str:
        """Say why nothing came back when the CLIP model could not be loaded.

        Returns:
            str: The finished text.
        """
        try:
            emb = getattr(self, "embedder", None) or getattr(self, "_embedder", None)
            if emb is not None and not emb.available and not getattr(emb, "_load_failed", False):
                import psutil
                free = psutil.virtual_memory().available / 1024 ** 3
                return (f"No matching media found. Photo similarity search is paused because only "
                        f"{free:.1f} GB of RAM is free; close some apps and try again.")
        except Exception:
            logging.getLogger(__name__).debug("ignored error in _no_match_message", exc_info=True)
        return "No matching media found."

    def search(self, query: str, limit: int = 10) -> "str | None":
        """Find pictures by what your words say about them.

        Args:
            query (str): The user's query.
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            'str | None': The text. None if ``not combined`` or ``Exception`` is caught.
        """
        try:
            # Date taken / camera / "with location" filters, alongside the
            # caption, tag and semantic search. With no such words in the query
            # this is a no-op and behaves exactly as before.
            from modules.iris.query_filters import parse_photo_query
            pq = parse_photo_query(query)
            exif_rows: list = []
            if pq.active:
                exif_rows = self.db.search_files_by_exif(
                    date_from=pq.date_from, date_to=pq.date_to, camera=pq.camera,
                    has_location=pq.has_location, limit=500,
                )
                if not pq.text:
                    results_semantic, results_caption, results_tags = exif_rows[:limit], [], []
                else:
                    query = pq.text
                    results_semantic = self._semantic_matches(query, limit * 5)
                    results_caption = self.db.search_files_by_caption(query, limit * 5)
                    results_tags = self.db.search_files_by_tags(query, limit * 5)
            else:
                results_semantic = self._semantic_matches(query, limit)
                results_caption = self.db.search_files_by_caption(query, limit)
                results_tags = self.db.search_files_by_tags(query, limit)
            # Photos whose text (OCR) contains the words, and photos taken at a named place.
            text_rows = self._text_matches(query, limit)
            place_rows = self._place_matches(query, limit * 5)
            results_caption = list(text_rows) + list(results_caption)
            # Photos whose detected objects include the query ("laptop").
            # Not for a pure date/camera query, where the words are filters.
            if not (pq.active and not pq.text):
                results_tags = list(results_tags) + self._object_matches(query, limit)
            # Deduplicate by file_path. Semantic hits are listed first so
            # `dict`-insertion order (preserved by unique_map.values() below)
            # keeps them ranked ahead of plain substring caption/tag matches,
            # which have no real relevance ordering of their own.
            combined = []
            unique_map = {}

            for r in results_semantic + results_caption + results_tags:
                fp = r.get("file_path")
                if not fp:
                    continue
                if fp not in unique_map:
                    unique_map[fp] = r
                else:
                    # merge metadata if needed (prefer captioned version)
                    if r.get("caption") and not unique_map[fp].get("caption"):
                        unique_map[fp] = r

            combined = list(unique_map.values())
            if place_rows:
                allowed_place = {r.get("file_path") for r in place_rows}
                combined = [r for r in combined if r.get("file_path") in allowed_place] or list(place_rows)[:limit]
            if pq.active and pq.text:
                allowed = {r.get("file_path") for r in exif_rows}
                combined = [r for r in combined if r.get("file_path") in allowed][:limit]
            if not combined:
                # Falsy on purpose: handle()'s `result or "No matching
                # media found."` / `0.85 if result else 0.3` logic relies
                # on search() returning something falsy when nothing
                # matched. Returning a non-empty "not found" sentinel
                # string here (as this used to) made that check always
                # truthy, so every zero-result search was reported back
                # to the orchestrator at 0.85 confidence — indistinguishable
                # from a real match.
                return None
            header = f"Found {len(combined)} photos"
            if pq.active and pq.summary:
                header += f" ({pq.summary})"
            lines = [header + ":"]
            for i, r in enumerate(combined, 1):
                path = r.get("file_path", "?")
                caption = r.get("caption") or "(no caption)"
                raw_tags = r.get("tags")
                try:
                    tags_list = json.loads(raw_tags) if raw_tags else []
                    tags = ", ".join(tags_list)
                # Narrowed from a bare `except:` — raw_tags is a DB column
                # that's expected to hold either JSON or nothing; the only
                # realistic failures are malformed JSON or an unexpected
                # non-string type. A bare except also silently swallows
                # KeyboardInterrupt/SystemExit, which has no business being
                # caught while formatting a search result string.
                except (json.JSONDecodeError, TypeError):
                    tags = raw_tags or ""
                lines.append(f"{i}. {path} — {caption} [{tags}]{self._kind_suffix(r)}")
            return "\n".join(lines)
        except Exception as e:
            logger.error(f"[Iris] Search error: {e}")
            return None

    # ------------------------------------------------------------------
    # Text in photos, questions about a photo, places
    # ------------------------------------------------------------------

    _NOT_CONTENT = {"photo", "photos", "picture", "pictures", "pic", "pics", "image", "images", "screenshot", "screenshots",
                    "find", "show", "me", "my", "with", "that", "says", "say", "said", "saying", "written", "word", "words",
                    "text", "the", "a", "an", "of", "where", "which", "containing", "contains", "on", "in", "from", "at"}

    def _text_matches(self, query: str, limit: int) -> list:
        """Find photos by the text in them.

        Args:
            query (str): The user's query.
            limit (int): Maximum number of items to return.

        Returns:
            list: The entries, as a list.
        """
        fn = getattr(self.db, "search_files_by_text", None)
        if fn is None:
            return []
        quoted = re.findall(r"[\"“']([^\"”']{2,60})[\"”']", query or "")
        words = quoted or [w for w in re.findall(r"[\w'-]{2,}", (query or "").lower()) if w not in self._NOT_CONTENT]
        if not words:
            return []
        try:
            return fn(" ".join(words), limit)
        except Exception:
            logger.debug("text search failed", exc_info=True)
            return []

    def _place_matches(self, query: str, limit: int) -> list:
        """Find photos by a place named in the request.

        Args:
            query (str): The user's query.
            limit (int): Maximum number of items to return.

        Returns:
            list: The entries, as a list.
        """
        fn = getattr(self.db, "distinct_places", None)
        if fn is None:
            return []
        try:
            places = fn()
        except Exception:
            return []
        q = (query or "").lower()
        for name in places:
            for part in [p.strip() for p in name.split(",")[:2] if len(p.strip()) > 2]:
                if re.search(r"\b" + re.escape(part.lower()) + r"\b", q):
                    return self.db.search_files_by_place(part, limit)
        return []

    def _target_photo(self, entities: dict, raw: str) -> "dict | None":
        """Find the photo that a request means, such as "photo 12" or "my latest photo".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            'dict | None': The photo that a request means. None when there is nothing to give.
        """
        fid = str(entities.get("file_id") or "").strip()
        if fid.isdigit():                       # the model sometimes sends "latest" or a placeholder here
            return self.db.get_file(int(fid))
        m = re.search(r"\b(?:photo|picture|image|pic|file|screenshot|video)\s*#?\s*(\d+)\b", raw, re.I)
        if m:
            return self.db.get_file(int(m.group(1)))
        m = re.search(r"([~\w:/\\.\- ()]*?[\w-]+\.(?:jpe?g|png|heic|webp|bmp|tiff?|gif))\b", raw, re.I)
        if m:
            path = Path(m.group(1).strip()).expanduser()
            if path.is_file():
                rec = None
                try:
                    rec = next((r for r in self.db.get_all_files(5000) if Path(r.get("file_path", "")).resolve() == path.resolve()), None)
                except Exception:
                    rec = None
                return rec or {"id": None, "file_path": str(path)}
            try:
                return next((r for r in self.db.get_all_files(5000) if Path(r.get("file_path", "")).name.lower() == path.name.lower()), None)
            except Exception:
                return None
        if re.search(r"\b(?:this|that|the same)\s+(?:photo|picture|image|pic|screenshot)\b", raw, re.I) and getattr(self, "_last_photo", None):
            return self._last_photo
        if re.search(r"\b(?:last|latest|newest|most recent|recent)\b", raw, re.I):
            if re.search(r"\bscreen ?shot\b", raw, re.I):
                return self.db.latest_file(name_like="screenshot") or self.db.latest_file()
            return self.db.latest_file()
        return None

    def _describe_latest(self, raw: str) -> dict:
        """Describe the newest photo, analysing just that one when it hasn't been looked at yet.

        Args:
            raw (str): The user's words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        rec = self._target_photo({}, raw)
        if not rec:
            return {"response": "I don't have any photos indexed yet. Say \"ingest my gallery\" first.", "data": {}, "confidence": 0.6}
        if not rec.get("caption") and self.analyser:
            try:
                self.analyser.analyse_file(rec["id"])
            except Exception:
                logger.exception("[Iris] describing the latest photo failed.")
            rec = self.db.get_file(rec["id"]) or rec
        name = Path(str(rec.get("file_path") or "")).name
        if not rec.get("caption"):
            return {"response": f"Your latest photo is {name}, but I couldn't describe it just now.", "data": {"file_id": rec.get("id")},
                    "confidence": 0.4}
        self._last_photo = rec
        return {"response": f"{name}: {rec['caption']}", "data": {"file_id": rec.get("id")}, "confidence": 0.9}

    def _publish_detections(self, ident: Any, path: str) -> list[str]:
        """Publish one typed event per kind of thing seen in a photo (receipt, food); parts are handled below.

        Args:
            ident (Any): The Identification.
            path (str): The photo.

        Returns:
            list[str]: The detection types (``receipt``, ``food``, ``part``).
        """
        from modules.iris import ocr as ocr_mod
        kinds = []
        if ident.text and ocr_mod.looks_like_receipt(ident.text):
            self.events.publish("receipt_detected", {"path": path, "text": ident.text[:4000]})
            kinds.append("receipt")
        if ident.category == "food":
            self.events.publish("food_detected", {"path": path, "food": ident.object[:120],
                                                  "description": ident.description[:300],
                                                  "confidence": float(ident.confidence or 0)})
            kinds.append("food")
        if ident.engineering:
            kinds.append("part")
        return kinds

    def _identify(self, entities: dict, context: dict) -> dict:
        """Identify the object in a photo (an upload, a path, "photo 12", "my latest photo"); when it's a part or
        other made object, Hephaestus works out everything about it.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.iris import identify as idf
        raw = str(entities.get("raw_query") or context.get("raw_query") or entities.get("note") or "")
        path = entities.get("image_path")
        target = {"id": None, "file_path": str(path)} if path else self._target_photo(entities, raw)
        if target is None and getattr(self, "_last_photo", None):
            target = self._last_photo
        if target is None:
            return {"response": "Which photo? Attach one with the 📎 button in chat, give its path, or say \"my latest photo\".",
                    "data": {"needs_clarification": True}, "confidence": 0.5}
        path = target.get("file_path", "")
        if not Path(path).is_file():
            return {"response": f"I can't open {path} - it may have moved.", "data": {}, "confidence": 0.4}
        self._last_photo = target
        vision = getattr(self.analyser, "vision_prompt", None) if self.analyser else None
        ident = idf.identify(path, vision, note=raw, lang=getattr(self.config, "ocr_lang", "eng"))
        text = idf.describe(ident)
        data = {"identification": ident.to_dict()}
        # Typed detections: Iris says what kind of thing it saw; the module that owns that kind decides
        # what to offer (Pluto logs receipts, Apollo logs meals, Hephaestus analyses parts).
        data["detections"] = self._publish_detections(ident, path)
        if ident.engineering:
            # Iris reports what it sees as a typed PartObservation; Hephaestus (asked through a Hecate
            # plan step, never imported) works out what it can do.
            from core.part_observation import PartObservation
            obs = PartObservation.from_identification(ident.to_dict())
            data["part_observation"] = obs.to_dict()
            self.events.publish("part_detected", obs.summary())
            res = self.actions.request("hephaestus_analyse_object",
                                       {"part_observation": obs.to_dict(), "raw_query": raw},
                                       label="work out everything about the part in the photo")
            if res and res.get("response") and not res.get("proposed"):
                text += "\n\nHephaestus worked out:\n" + res["response"]
                data["analysis"] = res.get("data") or {}
            elif res and res.get("proposed"):
                text += "\n\n" + res["response"]
            else:
                text += "\n\n(Hephaestus couldn't analyse it this time.)"
        elif ident.measurement.ok and ident.measurement.mm_per_px:
            m = ident.measurement
            text += f" It measures about {m.length_mm:g} × {m.width_mm:g} mm."
        return {"response": text, "data": data, "confidence": 0.85 if ident.model_used else 0.5}

    def _handle_text_and_places(self, op: str, entities: dict, context: dict) -> dict:
        """Handle text in photos, questions about a photo, OCR scans and place names.

        Args:
            op (str): Which operation: ``read_text``, ``ask_photo``, ``scan_text`` or ``resolve_places``.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.iris import ocr as ocr_mod
        raw = str(entities.get("raw_query") or context.get("raw_query") or "")
        vision = getattr(self.analyser, "vision_prompt", None) if self.analyser else None
        if op == "scan_text" and re.search(r"\b(?:last|latest|newest|most recent)\s+(?:photo|picture|image|pic|screenshot)\b", raw, re.I):
            op = "read_text"                # one photo was named, so read that one, not a hundred
        if op == "scan_text":
            everything = bool(re.search(r"\ball\b|\bevery\b", raw, re.I))
            todo = [r for r in self.db.files_needing_ocr(100, not everything)
                    if everything or ocr_mod.looks_textual(r.get("caption") or "", r.get("tags") or "", r.get("file_path") or "")][:100]
            if not todo:
                return {"response": "Every photo that looks like it has text has already been read.", "data": {"read": 0}, "confidence": 0.9}
            found = 0
            for r in todo:
                text, engine = ocr_mod.read_text(r["file_path"], vision, getattr(self.config, "ocr_lang", "eng"))
                self.db.set_ocr_text(r["id"], text, engine or "none")
                found += bool(text)
            engine_note = "Tesseract" if ocr_mod.tesseract_available() else ("the vision model" if vision else "nothing - install Tesseract or start the vision model")
            return {"response": f"Read {len(todo)} photo(s) with {engine_note}: {found} had text, now searchable "
                                "(\"find the screenshot that says ...\").", "data": {"read": len(todo), "with_text": found}, "confidence": 0.9}
        if op == "resolve_places":
            from modules.iris.places import Places
            places = Places(self.db, online=bool(getattr(self.config, "places_online", False)))
            if not places.available:
                return {"response": "To name places I need either `pip install reverse_geocoder` (offline, private) or "
                                    "iris.places.online: true in your config (asks OpenStreetMap, one request a second).",
                        "data": {"available": False}, "confidence": 0.8}
            rows = self.db.files_needing_place(500)
            named = 0
            for r in rows:
                name = places.name(float(r["gps_lat"]), float(r["gps_lon"]))
                if name:
                    self.db.set_location_name(r["id"], name)
                    named += 1
            top = self.db.distinct_places()[:8]
            return {"response": (f"Named the place for {named} of {len(rows)} photo(s) with GPS." if rows else "Every photo with GPS already has a place name.")
                    + (f" Places: {'; '.join(top)}. Try \"photos from {top[0].split(',')[0]}\"." if top else ""),
                    "data": {"named": named, "places": top}, "confidence": 0.9}
        target = self._target_photo(entities, raw)
        if target is None:
            return {"response": "Which photo? Give its path, its number (\"photo 12\"), or say \"my latest photo\".",
                    "data": {"needs_clarification": True}, "confidence": 0.5}
        self._last_photo = target
        path = target.get("file_path", "")
        if not Path(path).is_file():
            return {"response": f"I can't open {path} - it may have moved.", "data": {}, "confidence": 0.4}
        if op == "read_text":
            text, engine = ocr_mod.read_text(path, vision, getattr(self.config, "ocr_lang", "eng"))
            if target.get("id"):
                self.db.set_ocr_text(target["id"], text, engine or "none")
            if text and ocr_mod.looks_like_receipt(text):
                # Reading money is Pluto's: Iris only says it saw a receipt, and Pluto offers to log it.
                self.events.publish("receipt_detected", {"path": path, "text": text[:4000]})
            if not text:
                why = "" if engine else (" (no OCR available: install Tesseract, or start the vision model)" if not vision and not ocr_mod.tesseract_available() else "")
                return {"response": f"I couldn't find readable text in {Path(path).name}{why}.", "data": {"file": path}, "confidence": 0.6}
            shown = text if len(text) <= 1500 else text[:1500] + "…"
            return {"response": f"Text in {Path(path).name} (read with {engine}):\n{shown}",
                    "data": {"file": path, "text": text, "engine": engine}, "confidence": 0.9}
        question = re.sub(r"\b(?:in|on|about|from)?\s*(?:the|my|this|that)?\s*(?:last|latest|newest|most recent)?\s*"
                          r"(?:photo|picture|image|pic|screenshot)\s*#?\s*\d*\b|[~\w:/\\.\- ()]*\.(?:jpe?g|png|heic|webp|bmp|tiff?|gif)\b",
                          " ", raw, flags=re.I).strip(" ,?:") or "Describe this image."
        if vision is None:
            return {"response": "Answering questions about a photo needs the vision model (llava) running in Ollama.",
                    "data": {}, "confidence": 0.5}
        known = target.get("ocr_text") or ""
        prompt = ("Answer the question about this image precisely and briefly. If you can't tell from the image, say so."
                  + (f"\nText already read from the image (may help):\n{known[:1500]}" if known else "")
                  + f"\nQuestion: {question}")
        try:
            ans = (vision(path, prompt) or "").strip()
        except Exception:
            logger.info("photo question failed", exc_info=True)
            ans = ""
        if not ans:
            return {"response": "The vision model didn't answer; is it running?", "data": {}, "confidence": 0.4}
        return {"response": f"{Path(path).name}: {ans}", "data": {"file": path, "question": question}, "confidence": 0.85}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _kind_suffix(record: dict) -> str:
        """' (video, 0:42)' for videos; empty for everything else.

        Args:
            record (dict): The record to work on.

        Returns:
            str: The text.
        """
        if record.get("file_type") != "video":
            return ""
        length = video_mod.format_duration(record.get("duration_seconds"))
        return f" (video, {length})" if length else " (video)"

    def _describe(self, record: dict) -> str:
        """Describe a picture in one line.

        Args:
            record (dict): The record to work on.

        Returns:
            str: The text.
        """
        caption = record.get("caption") or "(no caption)"
        line = f"{record.get('file_path', '?')} — {caption}"
        if "distance" in record:
            line += f" [distance {record['distance']}]"
        return line + self._kind_suffix(record)

    def _object_matches(self, query: str, limit: int) -> list:
        """Find photos by an object in them.

        Args:
            query (str): The user's query.
            limit (int): Maximum number of items to return.

        Returns:
            list: The entries, as a list.
        """
        try:
            return self.db.search_files_by_objects(query, limit)
        except Exception as e:
            logger.warning(f"[Iris] Object search failed: {e}")
            return []

    def _person_search(self, query: str):
        """A reply for 'photos of <known person>', or None if the query doesn't
        name anyone Iris knows (so ordinary search carries on).

        Args:
            query (str): The user's query.

        Returns:
            A reply for 'photos of <known person>', or None if the query doesn't name anyone Iris
                knows (so ordinary search carries on).
        """
        try:
            hit = self.faces.person_in_query(query)
        except Exception as e:
            logger.warning(f"[Iris] Person lookup failed: {e}")
            return None
        if hit is None:
            return None
        person, rest = hit
        return self._person_files_reply(person["id"], rest)

    def _person_files_reply(self, ref, rest: str):
        """Photos containing a person, optionally narrowed to those whose
        caption/tags/objects mention a word from *rest* ("beach"). If nothing
        matches the extra words, all of the person's photos are shown, and
        the reply says so rather than quietly ignoring the words.

        Args:
            ref: The name or number of the person.
            rest (str): What is left of the request.

        Returns:
            Response dict with the reply text under ``response``.
        """
        found = self.faces.find_person_files(ref)
        if found is None:
            return None
        person, files = found
        label = self.faces.label(person)
        if not files:
            return {"response": f"I don't have any photos of {label} yet.",
                    "data": {"person": person, "files": []}, "confidence": 0.4}
        note = ""
        words = [w for w in (rest or "").split() if len(w) >= 3]
        if words:
            def hay(f):
                """What is known about a photo, as one searchable text.

                Args:
                    f: Open file handle.

                Returns:
                    What is known about a photo, as one searchable text.
                """
                return " ".join(str(f.get(k) or "") for k in ("caption", "tags", "objects")).lower()
            narrowed = [f for f in files if any(w in hay(f) for w in words)]
            if narrowed:
                files, note = narrowed, f" matching '{rest}'"
            else:
                note = f" (none matched '{rest}', so this is all of them)"
        shown = files[:10]
        lines = [f"Found {len(files)} photo(s) of {label}{note}:"]
        lines += [f"{i}. {self._describe(f)}" for i, f in enumerate(shown, 1)]
        if len(files) > len(shown):
            lines.append(f"…and {len(files) - len(shown)} more.")
        return {"response": "\n".join(lines),
                "data": {"person": person, "files": [f["id"] for f in files]}, "confidence": 0.9}

    def find_similar(self, file_id: int, limit: int = 10) -> dict:
        """Photos that look like an existing one, by comparing its CLIP
        embedding with the rest, nearest first. Never raises.

        Args:
            file_id (int): Identifier of the file.
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            dict: A dictionary with ``matches`` and ``error``.
        """
        try:
            record = self.db.get_file(file_id)
            if not record:
                return {"matches": [], "error": "I couldn't find that photo."}
            vector = self.vector_index.get_embedding(file_id)
            if vector is None and record.get("file_type") == "image":
                path = Path(record["file_path"])
                if path.exists():
                    vector = self.embedder.embed_image(path)
                    if vector is not None:
                        self.vector_index.upsert(file_id, vector)
            if vector is None:
                return {"matches": [], "error": (
                    "I don't have a semantic index entry for that one: semantic search may be "
                    "unavailable, or it hasn't been indexed yet (ask me to index your photos).")}
            limit = max(1, min(int(limit), 50))
            hits = [h for h in self.vector_index.query(vector, top_k=limit + 1) if h[0] != file_id][:limit]
            matches = []
            for fid, dist in hits:
                rec = self.db.get_file(fid)
                if rec:
                    matches.append(dict(rec, distance=round(float(dist), 3)))
            return {"matches": matches, "file_id": file_id}
        except Exception as e:
            logger.error(f"[Iris] find_similar error: {e}")
            return {"matches": [], "error": "Something went wrong looking for similar photos."}

    def reindex_embeddings(self, limit: int = 200) -> dict:
        """Give every photo and video that has no semantic-search embedding one.

        Embeddings are normally made when a file is analysed, so anything
        analysed while CLIP wasn't installed or the model couldn't load (or
        before semantic search existed) is invisible to it until this runs.
        Works in batches of *limit*; run again for more. Files that can't be
        read (HEIC, unsupported codecs) are counted as failed and retried
        next time. Never raises.

        Args:
            limit (int): Works in batches of *limit*; run again for more. Defaults to ``200``.

        Returns:
            dict: A dictionary with ``indexed``, ``failed``, ``remaining`` and ``unavailable``.
        """
        stats = {"indexed": 0, "failed": 0, "remaining": 0, "unavailable": False}
        try:
            limit = max(1, min(int(limit), 2000))
            if self.embedder.embed_text("test") is None or not self.vector_index.available:
                stats["unavailable"] = True
                return stats
            done = self.vector_index.indexed_ids()
            todo = [f for f in self.db.get_files_by_type(("image", "video"), 1_000_000)
                    if f["id"] not in done]
            batch, stats["remaining"] = todo[:limit], max(0, len(todo) - limit)
            for rec in batch:
                path = Path(rec["file_path"])
                vector = None
                try:
                    if not path.exists():
                        pass
                    elif rec.get("file_type") == "video":
                        import tempfile
                        with tempfile.TemporaryDirectory(dir=self.config.cache_dir) as tmp:
                            frames = video_mod.sample_frames(
                                path, tmp, getattr(self.config, "video_frames", 4))
                            vector = video_mod.video_embedding(self.embedder, frames)
                    else:
                        vector = self.embedder.embed_image(path)
                except Exception as e:
                    logger.warning(f"[Iris] Re-index failed for {path}: {e}")
                if vector is not None and self.vector_index.upsert(rec["id"], vector):
                    stats["indexed"] += 1
                else:
                    stats["failed"] += 1
        except Exception as e:
            logger.error(f"[Iris] reindex_embeddings error: {e}")
        return stats

    def detect_objects(self, file_id=None, seconds=None) -> dict:
        """What common objects are in a saved photo (``file_id``), or in view of
        the camera now (one frame) or over ``seconds`` seconds. A photo's
        result is saved to its ``objects`` field so it becomes searchable; camera
        frames are never saved. Never raises.

        Args:
            file_id: The number of the picture. Optional.
            seconds: How many seconds. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            reason = self.detector.unavailable_reason
            if reason:
                return {"response": f"I can't run object detection: {reason}.", "confidence": 0.3}
            if file_id is not None:
                rec = self.db.get_file(file_id)
                if not rec:
                    return {"response": "I couldn't find that photo.", "confidence": 0.3}
                if rec.get("file_type") != "image" or not Path(rec["file_path"]).exists():
                    return {"response": "I can only look for objects in photos that are still on disk.",
                            "confidence": 0.3}
                dets = [d for d in self.detector.detect(rec["file_path"])
                        if d.confidence >= getattr(self.config, "detector_confidence", 0.4)]
                self.db.update_file_objects(file_id, detection_mod.objects_json(dets))
                result = detection_mod.analyse_stream(
                    _Fixed(dets), [(0.0, None)], getattr(self.config, "detector_confidence", 0.4))
                return {"response": detection_mod.summarise(result, watched=False),
                        "data": {"file_id": file_id, "objects": result.max_count}, "confidence": 0.85}

            if not getattr(self.config, "camera_enabled", False):
                return {"response": ("The camera is switched off. Turn on iris.camera.enabled in your "
                                     "config if you want me to look through it; frames are analysed "
                                     "and thrown away, never saved."), "confidence": 0.5}
            watched = seconds is not None and seconds > 0
            span = min(float(seconds), detection_mod.MAX_WATCH_SECONDS) if watched else 0.0
            try:
                with self._camera_factory() as cam:
                    result = detection_mod.analyse_stream(
                        self.detector,
                        detection_mod.camera_frames(cam, span),
                        getattr(self.config, "detector_confidence", 0.4),
                    )
            except detection_mod.CameraUnavailable as e:
                return {"response": f"I couldn't use the camera: {e}.", "confidence": 0.3}
            return {"response": detection_mod.summarise(result, watched=watched),
                    "data": {"objects": result.max_count, "frames": result.frames,
                             "events": result.events}, "confidence": 0.85}
        except Exception as e:
            logger.error(f"[Iris] detect_objects error: {e}")
            return {"response": "Something went wrong running object detection.", "confidence": 0.2}

    def analyse(self, limit: int = 10) -> str:
        """Look at the pictures that nobody has looked at yet.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            str: The text.
        """
        if not self.analyser:
            return "IrisAnalyser is not available."
        result = self.analyser.run_batch(limit)
        analysed = result.get("analysed", 0)
        errors = result.get("errors", 0)
        return f"Analysed {analysed} photos. {errors} errors."

    def find_duplicates(self) -> list:
        """— a whole-library cleanup scan, not the at-ingest check.

        Returns:
            list: The entries, as a list.
        """
        try:
            return self.ingestor.duplicate_detector.find_all_duplicate_groups()
        except Exception as e:
            logger.error(f"[Iris] find_duplicates error: {e}")
            return []

    # Tunable distance threshold for the greedy clustering
    # below — cosine distance on CLIP embeddings; lower = tighter/more
    # albums, higher = looser/fewer albums. Chosen conservatively (tight)
    # since an over-eager cluster mixing unrelated photos is a worse
    # outcome than several small, clearly-related albums.
    _ALBUM_DISTANCE_THRESHOLD = 0.25
    _ALBUM_MIN_SIZE = 3

    def organize_into_albums(self) -> list:
        """Cluster every embedded photo into albums by visual similarity,
        replacing any previous auto-generated albums —
        this re-clusters from scratch each call rather than incrementally
        updating, since adding one new photo can legitimately change
        which cluster several existing photos best belong to.

        Uses the SAME events/event_files tables Athena's... no, Iris's
        own schema already had (unused until now) rather than inventing
        a parallel "albums" concept.

        Returns:
            list: The entries, as a list.
        """
        try:
            embeddings = self.vector_index.get_all_embeddings()
        except Exception as e:
            logger.error(f"[Iris] organize_into_albums: embedding fetch failed: {e}")
            return []
        if len(embeddings) < self._ALBUM_MIN_SIZE:
            return []

        clusters = self._cluster_by_distance(embeddings, self._ALBUM_DISTANCE_THRESHOLD)
        clusters = [c for c in clusters if len(c) >= self._ALBUM_MIN_SIZE]
        if not clusters:
            return []

        try:
            self.db.clear_all_events()
        except Exception as e:
            logger.error(f"[Iris] organize_into_albums: could not clear old albums: {e}")
            return []

        albums = []
        for i, file_ids in enumerate(clusters, start=1):
            try:
                event_id = self.db.create_event(f"Album {i}")
                self.db.add_files_to_event(event_id, file_ids)
                albums.append({"id": event_id, "name": f"Album {i}", "files": file_ids})
            except Exception as e:
                logger.error(f"[Iris] organize_into_albums: failed to create album {i}: {e}")
        return albums

    @staticmethod
    def _cluster_by_distance(
        embeddings: list, threshold: float
    ) -> list:
        """Greedy single-linkage-style clustering: for each not-yet-assigned
        embedding, gather every other not-yet-assigned embedding within
        `threshold` cosine distance. O(n^2) — fine for a personal photo
        library, the same trade-off DuplicateDetector's full-library scan
        makes. A dedicated clustering library (scikit-learn) was
        deliberately not added as a new dependency for this.

        Args:
            embeddings (list): Embedding vectors.
            threshold (float): Threshold to compare against.

        Returns:
            list: Greedy single-linkage-style clustering: for each not-yet-assigned embedding,
                gather every other not-yet-assigned embedding within `threshold` cosine distance.
        """
        import math

        def cosine_distance(a, b):
            """How different two vectors are.

            Args:
                a: The first list of numbers.
                b: The second list of numbers.

            Returns:
                How different two vectors are.
            """
            dot = sum(x * y for x, y in zip(a, b))
            norm_a = math.sqrt(sum(x * x for x in a))
            norm_b = math.sqrt(sum(y * y for y in b))
            if norm_a == 0 or norm_b == 0:
                return 1.0
            return 1.0 - (dot / (norm_a * norm_b))

        assigned: set = set()
        clusters: list = []
        for i, (file_id, vector) in enumerate(embeddings):
            if file_id in assigned:
                continue
            cluster = [file_id]
            assigned.add(file_id)
            for other_id, other_vector in embeddings[i + 1:]:
                if other_id in assigned:
                    continue
                if cosine_distance(vector, other_vector) <= threshold:
                    cluster.append(other_id)
                    assigned.add(other_id)
            clusters.append(cluster)
        return clusters

    def describe_change(self, file_id_a: int, file_id_b: int) -> dict:
        """"What changed between these two photos" — one
        vision-LLM call given BOTH images together, not two independent
        single-photo captions diffed after the fact (which would lose any
        direct before/after comparison the model itself could make).

        Args:
            file_id_a (int): The number of the first picture.
            file_id_b (int): The number of the second picture.

        Returns:
            dict: The text.
        """
        if self.analyser is None:
            return {"description": "", "error": "vision analysis is not configured"}

        file_a = self.db.get_file(file_id_a)
        file_b = self.db.get_file(file_id_b)
        if not file_a or not file_b:
            return {"description": "", "error": "one or both photos weren't found"}

        try:
            path_a = Path(file_a["file_path"])
            path_b = Path(file_b["file_path"])
            if not path_a.exists() or not path_b.exists():
                return {"description": "", "error": "one or both photos are missing on disk"}
            image_a, _ = _load_image_base64(path_a)
            image_b, _ = _load_image_base64(path_b)
        except Exception as e:
            logger.error(f"[Iris] describe_change: image load failed: {e}")
            return {"description": "", "error": "couldn't load those images"}

        prompt = (
            "These are two photos, the first labelled BEFORE and the second "
            "AFTER. Describe what changed between them — what's different, "
            "what's new, what's missing. Be specific and concise."
        )
        description = self.analyser._send_to_ollama([image_a, image_b], prompt)
        return {
            "description": description.strip(),
            "file_id_a": file_id_a,
            "file_id_b": file_id_b,
        }

    def check_circuit(self, file_id=None) -> dict:
        """"Does anything look wrong on this breadboard": one
        vision-model call on one indexed photo (the one given, else the most
        recently ingested image) with ``_CIRCUIT_PROMPT``.

        Only photos Iris has indexed can be checked, so a spoken request can't
        point the model at an arbitrary file. Returns ``{"verdict", "findings",
        "file_id"}`` or ``{"error": ...}``.

        Args:
            file_id: Identifier of the file. Optional.

        Returns:
            dict: A dictionary with the details.
        """
        if self.analyser is None:
            return {"error": "vision analysis is not configured"}
        try:
            if file_id is None:
                record = next(
                    (r for r in self.db.get_all_files(limit=50) if r.get("file_type") == "image"), None)
            else:
                record = self.db.get_file(int(file_id))
        except Exception as e:
            logger.error(f"[Iris] check_circuit: lookup failed: {e}")
            return {"error": "I couldn't look that photo up"}
        if not record:
            return {"error": "I couldn't find a photo to check. Ingest it first, or tell me its number"}
        if record.get("file_type") != "image":
            return {"error": "That isn't a photo, so I can't check it"}
        path = Path(record["file_path"])
        if not path.exists():
            return {"error": "That photo is missing on disk"}
        try:
            image, _ = _load_image_base64(path)
        except Exception as e:
            logger.error(f"[Iris] check_circuit: image load failed: {e}")
            return {"error": "I couldn't load that image"}
        reply = self.analyser._send_to_ollama(image, _CIRCUIT_PROMPT)
        if not reply:
            return {"error": "The vision model didn't answer"}
        parsed = parse_circuit_reply(reply)
        parsed["file_id"] = record["id"]
        return parsed

    @staticmethod
    def _circuit_reply(result: dict) -> dict:
        """Turn a ``check_circuit`` result into the spoken reply.

        Args:
            result (dict): Result to inspect.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if result.get("error"):
            return {"response": result["error"] + ".", "data": result, "confidence": 0.2}
        verdict, findings, fid = result["verdict"], result["findings"], result["file_id"]
        if verdict == "LOOKS_OK":
            text = f"Nothing looks obviously wrong in photo {fid}. {_CIRCUIT_NOTE}"
            confidence = 0.7
        elif verdict == "POSSIBLE_PROBLEMS":
            lines = [f"Possible problems in photo {fid}:"] + [f"{i}. {f}" for i, f in enumerate(findings, 1)]
            if not findings:
                lines.append("(the model flagged a problem but didn't say what)")
            lines.append(_CIRCUIT_NOTE)
            text, confidence = "\n".join(lines), 0.7
        elif verdict == "CANNOT_TELL":
            why = f" {findings[0]}." if findings else ""
            text = ("I can't tell from photo " + str(fid) + "." + why +
                    " A close, bright shot from straight above works best.")
            confidence = 0.5
        else:
            text = "The vision model's answer wasn't something I could read reliably, so I won't guess. Try again."
            confidence = 0.2
        return {"response": text, "data": result, "confidence": confidence}

    def stats(self) -> dict:
        """Count the photos: all, described and waiting.

        Returns:
            dict: A dictionary with ``total_files``, ``processed`` and ``pending``.
        """
        try:
            return {
                "total_files": self.db.file_count(),
                "processed": self.db.processed_count(),
                "pending": self.db.pending_count(),
            }
        except Exception as e:
            logger.error(f"[Iris] Stats error: {e}")
            return {"total_files": 0, "processed": 0, "pending": 0}

    def status(self) -> str:
        """Say how many photos are known and described.

        Returns:
            str: The finished text.
        """
        try:
            s = self.stats()
            return f"Iris has {s['total_files']} photos indexed, {s['processed']} analysed, {s['pending']} pending."
        except Exception as e:
            logger.error(f"[Iris] Status error: {e}")
            return "Iris status unavailable."


class _Fixed:
    """A detector that returns a fixed list: lets a photo's detections go
    through the same summary code as a camera stream.
    """

    def __init__(self, detections):
        """Initialise the ``_Fixed``.

        Args:
            detections: The things that were seen.
        """
        self._d = detections

    def detect(self, _frame):
        """Give the same things every time; used in tests.

        Args:
            _frame: The interrupted code; not used.

        Returns:
            The same things every time.
        """
        return self._d


def _as_int(value, default):
    """Read a whole number; the default when it isn't one.

    Args:
        value: The value to work on.
        default: Value to fall back to.

    Returns:
        A whole number.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default):
    """Read a number; the default when it isn't one.

    Args:
        value: The value to work on.
        default: Value to fall back to.

    Returns:
        A number.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
