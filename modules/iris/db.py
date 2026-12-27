"""
modules/iris/db.py

Plain sqlite3 DB for Iris image/video/audio management.
"""
import re
import sqlite3
import threading
from typing import Optional, List, Dict, Any, Tuple
from core.safe_sqlite import SafeConnection

class IrisDB:
        """Iris DB."""
        def search_files_by_tags(self, query: str, limit: int = 10) -> list:
            """Find photos by a tag.

            Args:
                query (str): The user's query.
                limit (int): Maximum number of items to return. Defaults to ``10``.

            Returns:
                list: The entries, as a list.
            """
            cur = self._conn.execute(
                "SELECT * FROM files WHERE tags LIKE ? AND processed = 1 ORDER BY ingested_at DESC LIMIT ?",
                (f"%{query}%", limit)
            )
            return [dict(row) for row in cur.fetchall()]
        def __init__(self, db_path: str):
            """Initialise the ``IrisDB``.

            Args:
                db_path (str): Path of the SQLite database file.
            """
            self._lock = threading.Lock()
            self._conn = sqlite3.connect(db_path, check_same_thread=False, factory=SafeConnection)
            self._conn.row_factory = sqlite3.Row
            with self._conn:
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

        def _init_schema(self):
            """Create the tables that don't exist yet."""
            with self._conn:
                self._conn.executescript('''
    CREATE TABLE IF NOT EXISTS files (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_path TEXT UNIQUE NOT NULL,
        file_hash TEXT NOT NULL,
        perceptual_hash TEXT,
        file_size INTEGER,
        file_type TEXT,
        mime_type TEXT,
        ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        analyzed_at TIMESTAMP,
        processed BOOLEAN DEFAULT 0,
        analysis_status TEXT DEFAULT 'pending',
        caption TEXT,
        tags TEXT,
        objects TEXT,
        mood TEXT,
        is_sensitive BOOLEAN DEFAULT 0,
        blur_score REAL,
        error TEXT,
        date_taken TIMESTAMP,
        gps_lat REAL,
        gps_lon REAL,
        camera_make TEXT,
        camera_model TEXT,
        caption_source TEXT DEFAULT 'ai'
    );
    CREATE INDEX IF NOT EXISTS idx_files_file_hash ON files(file_hash);
    CREATE INDEX IF NOT EXISTS idx_files_processed ON files(processed);
    CREATE INDEX IF NOT EXISTS idx_files_perceptual_hash ON files(perceptual_hash)
        WHERE perceptual_hash IS NOT NULL;

    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        start_time TIMESTAMP,
        end_time TIMESTAMP,
        location_name TEXT,
        file_count INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS event_files (
        event_id INTEGER REFERENCES events(id),
        file_id INTEGER REFERENCES files(id),
        PRIMARY KEY (event_id, file_id)
    );

    CREATE TABLE IF NOT EXISTS processing_queue (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_id INTEGER REFERENCES files(id),
        task_type TEXT DEFAULT 'analyze',
        status TEXT DEFAULT 'pending',
        priority INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        started_at TIMESTAMP,
        completed_at TIMESTAMP,
        error TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_queue_status ON processing_queue(status);

    CREATE TABLE IF NOT EXISTS ingestion_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at TIMESTAMP,
        finished_at TIMESTAMP,
        ingested INTEGER DEFAULT 0,
        duplicates INTEGER DEFAULT 0,
        errors INTEGER DEFAULT 0,
        total_size INTEGER DEFAULT 0
    );

    -- Face grouping. Embeddings are biometric data: they live only in
    -- this file, and delete_all_face_data() removes them. Opt-in feature; the
    -- tables stay empty unless iris.faces.enabled is set.
    CREATE TABLE IF NOT EXISTS people (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_id INTEGER NOT NULL REFERENCES files(id),
        person_id INTEGER REFERENCES people(id),
        box TEXT,
        score REAL,
        embedding TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
    CREATE INDEX IF NOT EXISTS idx_faces_file ON faces(file_id);
    CREATE TABLE IF NOT EXISTS face_scans (
        file_id INTEGER PRIMARY KEY REFERENCES files(id),
        scanned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        face_count INTEGER DEFAULT 0,
        error TEXT
    );
    ''')
                # Migration: add analysis_status to pre-existing DBs (CREATE TABLE
                # IF NOT EXISTS above only applies to brand-new databases).
                try:
                    self._conn.execute(
                        "ALTER TABLE files ADD COLUMN analysis_status TEXT DEFAULT 'pending'"
                    )
                except sqlite3.OperationalError:
                    pass  # column already exists

                # Migration: EXIF columns and a caption_source
                # marker — same idempotent pattern, needed for
                # any database that predates these columns being added to
                # the CREATE TABLE above.
                for column, coltype in (
                    ("date_taken", "TIMESTAMP"),
                    ("gps_lat", "REAL"),
                    ("gps_lon", "REAL"),
                    ("camera_make", "TEXT"),
                    ("camera_model", "TEXT"),
                    # 'ai' (default, set by IrisAnalyser) or 'user' (set by
                    # correct_caption) — lets a future re-analysis pass
                    # skip files a person has already manually corrected,
                    # instead of silently overwriting their correction.
                    ("caption_source", "TEXT DEFAULT 'ai'"),
                    # Length of a video, in seconds (NULL for photos)
                    ("duration_seconds", "REAL"),
                    # Text read from the image (OCR), and a place name from its GPS
                    ("ocr_text", "TEXT"),
                    ("ocr_engine", "TEXT"),
                    ("location_name", "TEXT"),
                ):
                    try:
                        self._conn.execute(f"ALTER TABLE files ADD COLUMN {column} {coltype}")
                    except sqlite3.OperationalError:
                        pass  # column already exists

                # Only safe to create now — on a pre-existing database, the
                # migration loop just above is what actually added
                # date_taken; creating this index inside the earlier
                # CREATE TABLE IF NOT EXISTS executescript (a no-op against
                # an existing table) would fail with "no such column" on
                # any database that predates this column.
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_files_date_taken "
                    "ON files(date_taken) WHERE date_taken IS NOT NULL"
                )

        # --- Files ---
        def file_exists(self, file_path: str) -> bool:
            """Whether a file is already known.

            Args:
                file_path (str): Path of the file to work on.

            Returns:
                bool: True if a file is already known, otherwise False.
            """
            cur = self._conn.execute("SELECT 1 FROM files WHERE file_path = ?", (file_path,))
            return cur.fetchone() is not None

        def file_exists_by_hash(self, file_hash: str) -> bool:
            """Whether the same picture is already known under any name.

            Args:
                file_hash (str): The fingerprint of the file's content.

            Returns:
                bool: True if the same picture is already known under any name, otherwise False.
            """
            cur = self._conn.execute("SELECT 1 FROM files WHERE file_hash = ?", (file_hash,))
            return cur.fetchone() is not None

        def get_perceptual_hashes(self) -> List[Tuple[int, str, str]]:
            """Return (id, file_path, perceptual_hash) for every ingested file
            that has a stored perceptual hash. Used for near-duplicate (not
            just exact-hash) detection — sqlite has no native Hamming-distance
            operator, so the comparison itself happens in Python (see
            DuplicateDetector.find_duplicates in ingestion.py); this just
            gives it the candidate set to compare against.

            Returns:
                List[Tuple[int, str, str]]: (id, file_path, perceptual_hash) for every ingested file
                    that has a stored perceptual hash.
            """
            cur = self._conn.execute(
                "SELECT id, file_path, perceptual_hash FROM files WHERE perceptual_hash IS NOT NULL"
            )
            return [(row["id"], row["file_path"], row["perceptual_hash"]) for row in cur.fetchall()]

        def insert_file(self, file_path, file_hash, perceptual_hash, file_size, file_type, mime_type) -> int:
            """Add a file.

            Args:
                file_path: Path of the file to work on.
                file_hash: The fingerprint of the file's content.
                perceptual_hash: The picture's fingerprint, by which similar pictures are found.
                file_size: The size in bytes.
                file_type: The kind of file, such as picture or video.
                mime_type: The kind of file, such as ``image/jpeg``.

            Returns:
                int: The number of the new entry.
            """
            with self._lock, self._conn:
                cur = self._conn.execute(
                    """
                    INSERT INTO files (file_path, file_hash, perceptual_hash, file_size, file_type, mime_type)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (file_path, file_hash, perceptual_hash, file_size, file_type, mime_type)
                )
                return cur.lastrowid

        def update_file_analysis(self, file_id, caption, tags, objects, mood, is_sensitive, blur_score) -> None:
            """Save what was seen in a photo.

            Args:
                file_id: Identifier of the file.
                caption: What the picture shows.
                tags: Tags to attach.
                objects: The things in the picture.
                mood: The mood of the picture.
                is_sensitive: Whether the picture is private.
                blur_score: How sharp the picture is; low means blurred.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    """
                    UPDATE files SET caption=?, tags=?, objects=?, mood=?, is_sensitive=?, blur_score=?, analyzed_at=CURRENT_TIMESTAMP
                    WHERE id=?
                    """,
                    (caption, tags, objects, mood, is_sensitive, blur_score, file_id)
                )

        def mark_file_processed(self, file_id: int) -> None:
            """Mark a photo as described.

            Args:
                file_id (int): Identifier of the file.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE files SET processed=1, analysis_status='processed' WHERE id=?",
                    (file_id,)
                )

        def mark_file_error(self, file_id: int, error_msg: str) -> None:
            """Mark a file as errored (not processed) so it can be retried later.

            Args:
                file_id (int): Identifier of the file.
                error_msg (str): What went wrong.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE files SET analysis_status='error', error=? WHERE id=?",
                    (error_msg, file_id)
                )

        def get_file(self, file_id: int) -> Optional[dict]:
            """Read one photo's record.

            Args:
                file_id (int): Identifier of the file.

            Returns:
                Optional[dict]: One photo's record.
            """
            cur = self._conn.execute("SELECT * FROM files WHERE id=?", (file_id,))
            row = cur.fetchone()
            return dict(row) if row else None

        def get_all_files(self, limit: int = 100) -> List[dict]:
            """The photos that came last.

            Args:
                limit (int): Maximum number of items to return. Defaults to ``100``.

            Returns:
                List[dict]: The photos that came last.
            """
            cur = self._conn.execute("SELECT * FROM files ORDER BY ingested_at DESC LIMIT ?", (limit,))
            return [dict(row) for row in cur.fetchall()]

        # -- text in photos and place names -------------------------------------------------------------------
        def _ensure_place_cache(self) -> None:
            """Make the table for names of places, if it is missing."""
            with self._lock, self._conn:
                self._conn.execute("CREATE TABLE IF NOT EXISTS place_cache (lat REAL, lon REAL, name TEXT, "
                                   "PRIMARY KEY (lat, lon))")

        def get_place_cache(self, lat: float, lon: float):
            """The name that was found for a place before.

            Args:
                lat (float): Latitude in degrees.
                lon (float): Longitude in degrees.

            Returns:
                The name that was found for a place before.
            """
            self._ensure_place_cache()
            row = self._conn.execute("SELECT name FROM place_cache WHERE lat=? AND lon=?", (lat, lon)).fetchone()
            return row[0] if row else None

        def set_place_cache(self, lat: float, lon: float, name: str) -> None:
            """Remember the name of a place.

            Args:
                lat (float): Latitude in degrees.
                lon (float): Longitude in degrees.
                name (str): Name to use.
            """
            self._ensure_place_cache()
            with self._lock, self._conn:
                self._conn.execute("INSERT OR REPLACE INTO place_cache VALUES (?,?,?)", (lat, lon, name))

        def set_ocr_text(self, file_id: int, text: str, engine: str) -> None:
            """Save the text that was read in a photo.

            Args:
                file_id (int): Identifier of the file.
                text (str): The text to work on.
                engine (str): The engine under test or in use.
            """
            with self._lock, self._conn:
                self._conn.execute("UPDATE files SET ocr_text=?, ocr_engine=? WHERE id=?", (text or "", engine or "", file_id))

        def set_location_name(self, file_id: int, name: str) -> None:
            """Save where a photo was taken.

            Args:
                file_id (int): Identifier of the file.
                name (str): Name to use.
            """
            with self._lock, self._conn:
                self._conn.execute("UPDATE files SET location_name=? WHERE id=?", (name, file_id))

        def files_needing_ocr(self, limit: int = 200, textual_only: bool = True) -> List[dict]:
            """Photos whose text hasn't been read.

            Args:
                limit (int): Maximum number of items to return. Defaults to ``200``.
                textual_only (bool): Whether only pictures that seem to show text count. Defaults to
                    ``True``.

            Returns:
                List[dict]: Photos whose text hasn't been read.
            """
            cur = self._conn.execute(
                "SELECT * FROM files WHERE ocr_engine IS NULL AND (file_type IS NULL OR file_type != 'video') "
                "ORDER BY ingested_at DESC LIMIT ?", (limit * (5 if textual_only else 1),))
            return [dict(r) for r in cur.fetchall()]

        def files_needing_place(self, limit: int = 500) -> List[dict]:
            """Photos with coordinates but no name of a place.

            Args:
                limit (int): Maximum number of items to return. Defaults to ``500``.

            Returns:
                List[dict]: Photos with coordinates but no name of a place.
            """
            cur = self._conn.execute("SELECT * FROM files WHERE gps_lat IS NOT NULL AND gps_lon IS NOT NULL "
                                     "AND location_name IS NULL LIMIT ?", (limit,))
            return [dict(r) for r in cur.fetchall()]

        def search_files_by_text(self, query: str, limit: int = 10) -> List[dict]:
            """Photos whose OCR text contains every word of *query* (any order).

            Args:
                query (str): The words to look for.
                limit (int): Maximum number of items to return. Defaults to ``10``.

            Returns:
                List[dict]: Photos whose OCR text contains every word of *query* (any order).
            """
            words = [w for w in re.findall(r"[\w'-]{2,}", query or "")][:6]
            if not words:
                return []
            clause = " AND ".join("ocr_text LIKE ?" for _ in words)
            cur = self._conn.execute(f"SELECT * FROM files WHERE ocr_text IS NOT NULL AND {clause} "
                                     "ORDER BY ingested_at DESC LIMIT ?", (*[f"%{w}%" for w in words], limit))
            return [dict(r) for r in cur.fetchall()]

        def distinct_places(self) -> List[str]:
            """All places at which photos were taken.

            Returns:
                List[str]: All places at which photos were taken.
            """
            cur = self._conn.execute("SELECT DISTINCT location_name FROM files WHERE location_name IS NOT NULL")
            return [r[0] for r in cur.fetchall() if r[0]]

        def search_files_by_place(self, place: str, limit: int = 50) -> List[dict]:
            """Find photos by place.

            Args:
                place (str): The place it was taken.
                limit (int): Maximum number of items to return. Defaults to ``50``.

            Returns:
                List[dict]: The entries, each a ``dict``.
            """
            cur = self._conn.execute("SELECT * FROM files WHERE location_name LIKE ? ORDER BY date_taken DESC LIMIT ?",
                                     (f"%{place}%", limit))
            return [dict(r) for r in cur.fetchall()]

        def latest_file(self, images_only: bool = True, name_like: str = "") -> Optional[dict]:
            """The latest photo, perhaps with a certain name.

            Args:
                images_only (bool): Whether to leave out videos. Defaults to ``True``.
                name_like (str): Only files whose path contains this. Defaults to ``''``.

            Returns:
                Optional[dict]: The latest photo, perhaps with a certain name.
            """
            q = "SELECT * FROM files WHERE file_path LIKE ? " + \
                ("AND (file_type IS NULL OR file_type != 'video') " if images_only else "") + \
                "ORDER BY COALESCE(date_taken, ingested_at) DESC, id DESC LIMIT 1"
            row = self._conn.execute(q, (f"%{name_like}%",)).fetchone()
            return dict(row) if row else None

        def search_files_by_caption(self, query: str, limit: int = 10) -> List[dict]:
            """Find photos by their description.

            Args:
                query (str): The user's query.
                limit (int): Maximum number of items to return. Defaults to ``10``.

            Returns:
                List[dict]: The entries, each a ``dict``.
            """
            cur = self._conn.execute("SELECT * FROM files WHERE caption LIKE ? ORDER BY ingested_at DESC LIMIT ?", (f"%{query}%", limit))
            return [dict(row) for row in cur.fetchall()]

        def update_file_exif(
            self, file_id: int, date_taken=None, gps_lat=None, gps_lon=None,
            camera_make=None, camera_model=None,
        ) -> None:
            """— called once per file during ingestion/analysis.

            Args:
                file_id (int): Identifier of the file.
                date_taken: When the picture was taken. Optional.
                gps_lat: How far north the picture was taken. Optional.
                gps_lon: How far east the picture was taken. Optional.
                camera_make: Who made the camera. Optional.
                camera_model: The camera's model. Optional.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    """
                    UPDATE files SET date_taken=?, gps_lat=?, gps_lon=?,
                                      camera_make=?, camera_model=?
                    WHERE id=?
                    """,
                    (date_taken, gps_lat, gps_lon, camera_make, camera_model, file_id),
                )

        def search_files_by_exif(
            self, date_from=None, date_to=None, camera=None, has_location=None,
            limit: int = 50,
        ) -> List[dict]:
            """Any combination of filters may be given; all
            supplied filters are ANDed together. `camera` matches against
            either camera_make or camera_model (substring, case-insensitive
            via LIKE's default collation).

            Args:
                date_from: Only from this day on. Optional.
                date_to: Only up to this day. Optional.
                camera: Only pictures from this camera. Optional.
                has_location: Only pictures with a place, or only those without. Optional.
                limit (int): Maximum number of items to return. Defaults to ``50``.

            Returns:
                List[dict]: Any combination of filters may be given; all supplied filters are ANDed
                    together.
            """
            clauses: List[str] = []
            params: List[Any] = []
            if date_from:
                clauses.append("date_taken >= ?")
                params.append(date_from)
            if date_to:
                clauses.append("date_taken <= ?")
                params.append(date_to)
            if camera:
                clauses.append("(camera_make LIKE ? OR camera_model LIKE ?)")
                params.extend([f"%{camera}%", f"%{camera}%"])
            if has_location is True:
                clauses.append("gps_lat IS NOT NULL AND gps_lon IS NOT NULL")
            elif has_location is False:
                clauses.append("(gps_lat IS NULL OR gps_lon IS NULL)")

            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            cur = self._conn.execute(
                f"SELECT * FROM files {where} ORDER BY date_taken DESC LIMIT ?",
                (*params, limit),
            )
            return [dict(row) for row in cur.fetchall()]

        # --- Manual corrections ---
        def correct_caption(
            self, file_id: int, caption: Optional[str] = None, tags: Optional[str] = None,
        ) -> bool:
            """Overwrite an AI-generated caption/tags with a user correction,
            marking caption_source='user' so a future re-analysis pass
            (should one ever be added) knows not to silently clobber it.
            At least one of caption/tags must be given. Returns False if
            the file doesn't exist.

            Args:
                file_id (int): Identifier of the file.
                caption (Optional[str]): What the picture shows. Optional.
                tags (Optional[str]): Tags to attach. Optional.

            Returns:
                bool: True for yes, False for no.
            """
            if caption is None and tags is None:
                return False
            if not self.get_file(file_id):
                return False
            sets = ["caption_source = 'user'"]
            params: List[Any] = []
            if caption is not None:
                sets.append("caption = ?")
                params.append(caption)
            if tags is not None:
                sets.append("tags = ?")
                params.append(tags)
            params.append(file_id)
            with self._lock, self._conn:
                self._conn.execute(
                    f"UPDATE files SET {', '.join(sets)} WHERE id = ?", params
                )
            return True

        # --- Whole-library duplicate scan ---
        def get_all_file_hashes(self) -> List[Tuple[int, str, str]]:
            """(id, file_path, file_hash) for every ingested file — the
            candidate set for an EXACT-hash whole-library duplicate scan,
            as distinct from get_perceptual_hashes' near-duplicate one.

            Returns:
                List[Tuple[int, str, str]]: The entries, each a ``Tuple``.
            """
            cur = self._conn.execute("SELECT id, file_path, file_hash FROM files")
            return [(row["id"], row["file_path"], row["file_hash"]) for row in cur.fetchall()]

        # --- Storage budget ---
        def get_total_ingested_bytes(self) -> int:
            """The size of all known files together.

            Returns:
                int: The size of all known files together.
            """
            cur = self._conn.execute("SELECT COALESCE(SUM(file_size), 0) FROM files")
            return cur.fetchone()[0]

        # --- Albums / events ---
        def create_event(self, name: str) -> int:
            """Build a event.

            Args:
                name (str): Name to use.

            Returns:
                int: The number of the new entry.
            """
            with self._lock, self._conn:
                cur = self._conn.execute(
                    "INSERT INTO events (name, file_count) VALUES (?, 0)", (name,)
                )
                return cur.lastrowid

        def add_files_to_event(self, event_id: int, file_ids: List[int]) -> None:
            """Put photos into an event.

            Args:
                event_id (int): Identifier of the event.
                file_ids (List[int]): The numbers of the files.
            """
            if not file_ids:
                return
            with self._lock, self._conn:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO event_files (event_id, file_id) VALUES (?, ?)",
                    [(event_id, fid) for fid in file_ids],
                )
                self._conn.execute(
                    "UPDATE events SET file_count = "
                    "(SELECT COUNT(*) FROM event_files WHERE event_id = ?) WHERE id = ?",
                    (event_id, event_id),
                )

        def get_events(self, limit: int = 50) -> List[dict]:
            """The latest events.

            Args:
                limit (int): Maximum number of items to return. Defaults to ``50``.

            Returns:
                List[dict]: The latest events.
            """
            cur = self._conn.execute(
                "SELECT * FROM events ORDER BY created_at DESC LIMIT ?", (limit,)
            )
            return [dict(row) for row in cur.fetchall()]

        def get_files_in_event(self, event_id: int) -> List[dict]:
            """The photos of an event.

            Args:
                event_id (int): Identifier of the event.

            Returns:
                List[dict]: The photos of an event.
            """
            cur = self._conn.execute(
                """
                SELECT f.* FROM files f
                JOIN event_files ef ON ef.file_id = f.id
                WHERE ef.event_id = ?
                """,
                (event_id,),
            )
            return [dict(row) for row in cur.fetchall()]

        def clear_all_events(self) -> None:
            """Wipe existing album groupings before a fresh re-cluster (organize_into_albums re-runs from scratch each time, not incrementally).
            """
            with self._lock, self._conn:
                self._conn.execute("DELETE FROM event_files")
                self._conn.execute("DELETE FROM events")


        # --- Video and object metadata (re-index) ---
        def update_video_info(self, file_id: int, duration_seconds: Optional[float]) -> None:
            """Save the length of a video.

            Args:
                file_id (int): Identifier of the file.
                duration_seconds (Optional[float]): How long the video is, in seconds.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE files SET duration_seconds=? WHERE id=?", (duration_seconds, file_id)
                )

        def get_files_by_type(self, file_types, limit: int = 1000) -> List[dict]:
            """Files of the given type(s), oldest first (stable order for re-indexing).

            Args:
                file_types: The kind of file, such as picture or video.
                limit (int): Maximum number of items to return. Defaults to ``1000``.

            Returns:
                List[dict]: Files of the given type(s), oldest first (stable order for re-indexing).
            """
            types = list(file_types)
            if not types:
                return []
            marks = ",".join("?" for _ in types)
            cur = self._conn.execute(
                f"SELECT * FROM files WHERE file_type IN ({marks}) ORDER BY id LIMIT ?",
                (*types, limit),
            )
            return [dict(row) for row in cur.fetchall()]

        def update_file_objects(self, file_id: int, objects_json: str) -> None:
            """Save the objects that were found in a photo.

            Args:
                file_id (int): Identifier of the file.
                objects_json (str): The things in the picture, as JSON.
            """
            with self._lock, self._conn:
                self._conn.execute("UPDATE files SET objects=? WHERE id=?", (objects_json, file_id))

        def search_files_by_objects(self, query: str, limit: int = 10) -> List[dict]:
            """Files whose detected-objects field mentions *query* (a quoted JSON key,
            so 'cup' doesn't match 'cupboard').

            Args:
                query (str): The words to look for.
                limit (int): Maximum number of items to return. Defaults to ``10``.

            Returns:
                List[dict]: Files whose detected-objects field mentions *query* (a quoted JSON key,
                    so 'cup' doesn't match 'cupboard').
            """
            q = (query or "").strip().lower()
            if not q:
                return []
            cur = self._conn.execute(
                "SELECT * FROM files WHERE objects LIKE ? ORDER BY ingested_at DESC LIMIT ?",
                (f'%"{q}"%', limit),
            )
            return [dict(row) for row in cur.fetchall()]

        # --- Faces and people ---
        def get_unscanned_images(self, limit: int = 100) -> List[dict]:
            """Photos that haven't been searched for faces.

            Args:
                limit (int): Maximum number of items to return. Defaults to ``100``.

            Returns:
                List[dict]: Photos that haven't been searched for faces.
            """
            cur = self._conn.execute(
                "SELECT id, file_path FROM files WHERE file_type='image' "
                "AND id NOT IN (SELECT file_id FROM face_scans) ORDER BY id LIMIT ?",
                (limit,),
            )
            return [dict(row) for row in cur.fetchall()]

        def count_unscanned_images(self) -> int:
            """Count the photos that haven't been searched for faces.

            Returns:
                int: The computed unscanned images.
            """
            cur = self._conn.execute(
                "SELECT COUNT(*) FROM files WHERE file_type='image' "
                "AND id NOT IN (SELECT file_id FROM face_scans)"
            )
            return cur.fetchone()[0]

        def record_face_scan(self, file_id: int, face_count: int, error: Optional[str] = None) -> None:
            """Note that a photo was searched for faces.

            Args:
                file_id (int): Identifier of the file.
                face_count (int): How many faces were found.
                error (Optional[str]): What went wrong. Optional.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT OR REPLACE INTO face_scans (file_id, face_count, error) VALUES (?, ?, ?)",
                    (file_id, face_count, error),
                )

        def add_face(self, file_id: int, box_json: str, score: float, embedding_json: str) -> int:
            """Save a face with its place and vector.

            Args:
                file_id (int): Identifier of the file.
                box_json (str): Where the face is in the picture, as JSON.
                score (float): How sure the model is that it is a face.
                embedding_json (str): The figures by which the face is recognised, as JSON.

            Returns:
                int: The number of the new entry.
            """
            with self._lock, self._conn:
                cur = self._conn.execute(
                    "INSERT INTO faces (file_id, box, score, embedding) VALUES (?, ?, ?, ?)",
                    (file_id, box_json, score, embedding_json),
                )
                return cur.lastrowid

        def get_faces(self, unassigned_only: bool = False) -> List[dict]:
            """All faces, or only those without a person.

            Args:
                unassigned_only (bool): Whether only faces without a person count. Defaults to
                    ``False``.

            Returns:
                List[dict]: All faces, or only those without a person.
            """
            where = "WHERE person_id IS NULL" if unassigned_only else ""
            cur = self._conn.execute(
                f"SELECT id, file_id, person_id, box, score, embedding FROM faces {where} ORDER BY id"
            )
            return [dict(row) for row in cur.fetchall()]

        def set_face_person(self, face_ids: List[int], person_id: Optional[int]) -> None:
            """Give faces to a person.

            Args:
                face_ids (List[int]): The numbers of the faces.
                person_id (Optional[int]): Identifier of the person.
            """
            if not face_ids:
                return
            with self._lock, self._conn:
                self._conn.executemany(
                    "UPDATE faces SET person_id=? WHERE id=?", [(person_id, i) for i in face_ids]
                )

        def create_person(self, name: Optional[str] = None) -> int:
            """Build a person.

            Args:
                name (Optional[str]): Name to use. Optional.

            Returns:
                int: The number of the new entry.
            """
            with self._lock, self._conn:
                cur = self._conn.execute("INSERT INTO people (name) VALUES (?)", (name,))
                return cur.lastrowid

        def rename_person(self, person_id: int, name: Optional[str]) -> None:
            """Name a person.

            Args:
                person_id (int): Identifier of the person.
                name (Optional[str]): Name to use.
            """
            with self._lock, self._conn:
                self._conn.execute("UPDATE people SET name=? WHERE id=?", (name, person_id))

        def get_people(self) -> List[dict]:
            """Everybody who was found, with the number of photos.

            Returns:
                List[dict]: Everybody who was found, with the number of photos.
            """
            cur = self._conn.execute(
                """
                SELECT p.id AS id, p.name AS name,
                       COUNT(f.id) AS face_count,
                       COUNT(DISTINCT f.file_id) AS photo_count
                FROM people p LEFT JOIN faces f ON f.person_id = p.id
                GROUP BY p.id ORDER BY photo_count DESC, p.id
                """
            )
            return [dict(row) for row in cur.fetchall()]

        def merge_people(self, from_id: int, into_id: int) -> None:
            """Join two entries of the same person.

            Args:
                from_id (int): Identifier of the from.
                into_id (int): Identifier of the into.
            """
            if from_id == into_id:
                return
            with self._lock, self._conn:
                self._conn.execute("UPDATE faces SET person_id=? WHERE person_id=?", (into_id, from_id))
                self._conn.execute("DELETE FROM people WHERE id=?", (from_id,))

        def get_files_for_person(self, person_id: int) -> List[dict]:
            """The photos of a person.

            Args:
                person_id (int): Identifier of the person.

            Returns:
                List[dict]: The photos of a person.
            """
            cur = self._conn.execute(
                """
                SELECT DISTINCT fl.* FROM files fl
                JOIN faces fa ON fa.file_id = fl.id
                WHERE fa.person_id = ?
                ORDER BY COALESCE(fl.date_taken, fl.ingested_at) DESC
                """,
                (person_id,),
            )
            return [dict(row) for row in cur.fetchall()]

        def delete_all_face_data(self) -> dict:
            """Remove every face, person and scan record. Returns what was removed.

            Returns:
                dict: A dictionary with ``faces``, ``people`` and ``scans``.
            """
            with self._lock, self._conn:
                counts = {
                    "faces": self._conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0],
                    "people": self._conn.execute("SELECT COUNT(*) FROM people").fetchone()[0],
                    "scans": self._conn.execute("SELECT COUNT(*) FROM face_scans").fetchone()[0],
                }
                self._conn.execute("DELETE FROM faces")
                self._conn.execute("DELETE FROM people")
                self._conn.execute("DELETE FROM face_scans")
            return counts

        def enqueue(self, file_id: int, task_type: str = 'analyze', priority: int = 0) -> None:
            """Note work to do on a picture later.

            Args:
                file_id (int): Identifier of the file.
                task_type (str): What should be done. Defaults to ``'analyze'``.
                priority (int): What is done first; higher comes first. Defaults to ``0``.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    """
                    INSERT INTO processing_queue (file_id, task_type, priority)
                    VALUES (?, ?, ?)
                    """,
                    (file_id, task_type, priority)
                )

        def get_next_queued(self) -> Optional[dict]:
            """The next photo that waits to be described.

            Returns:
                Optional[dict]: The next photo that waits to be described.
            """
            cur = self._conn.execute(
                "SELECT * FROM processing_queue WHERE status='pending' ORDER BY priority DESC, created_at ASC LIMIT 1"
            )
            row = cur.fetchone()
            return dict(row) if row else None

        def mark_queue_processing(self, queue_id: int) -> None:
            """Note that a photo is being described.

            Args:
                queue_id (int): Identifier of the queue.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE processing_queue SET status='processing', started_at=CURRENT_TIMESTAMP WHERE id=?",
                    (queue_id,)
                )

        def mark_queue_done(self, queue_id: int) -> None:
            """Note that a photo is done.

            Args:
                queue_id (int): Identifier of the queue.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE processing_queue SET status='done', completed_at=CURRENT_TIMESTAMP WHERE id=?",
                    (queue_id,)
                )

        def mark_queue_failed(self, queue_id: int, error: str) -> None:
            """Note that a photo couldn't be described, and why.

            Args:
                queue_id (int): Identifier of the queue.
                error (str): What went wrong.
            """
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE processing_queue SET status='failed', error=? WHERE id=?",
                    (error, queue_id)
                )

        def pending_count(self) -> int:
            """Count the photos that wait.

            Returns:
                int: How many photos that wait.
            """
            cur = self._conn.execute("SELECT COUNT(*) FROM processing_queue WHERE status='pending'")
            return cur.fetchone()[0]

        # --- Stats ---
        def file_count(self) -> int:
            """Count the known files.

            Returns:
                int: How many known files.
            """
            cur = self._conn.execute("SELECT COUNT(*) FROM files")
            return cur.fetchone()[0]

        def processed_count(self) -> int:
            """Count the described files.

            Returns:
                int: How many described files.
            """
            cur = self._conn.execute("SELECT COUNT(*) FROM files WHERE processed=1")
            return cur.fetchone()[0]