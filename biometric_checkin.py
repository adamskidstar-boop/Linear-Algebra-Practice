from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


BIOMETRIC_DB_PATH = Path("biometric_checkin.db")
ENROLLMENT_IMAGE_DIR = Path("biometric_enrollment_images")
DEFAULT_CAMERA_NAME = "front-desk-kiosk"
MATCH_THRESHOLD = 0.9
DUPLICATE_COOLDOWN_SECONDS = 45
SUPPORTED_USER_STATUSES = {"active", "disabled"}


@dataclass(frozen=True)
class User:
    id: str
    full_name: str
    student_identifier: str
    status: str
    consent_timestamp: str
    created_at: str


@dataclass(frozen=True)
class EnrollmentSample:
    id: str
    user_id: str
    embedding_vector: list[float]
    capture_timestamp: str
    quality_score: float
    image_path: str


@dataclass(frozen=True)
class CheckInEvent:
    id: str
    user_id: str | None
    timestamp: str
    result: str
    confidence_score: float
    camera_id: str
    session_id: str
    latency_ms: float
    suppress_duplicate: bool
    matched_user_name: str | None = None


@dataclass(frozen=True)
class SystemConfig:
    match_threshold: float = MATCH_THRESHOLD
    duplicate_checkin_cooldown_seconds: int = DUPLICATE_COOLDOWN_SECONDS
    active_camera_name: str = DEFAULT_CAMERA_NAME


@dataclass(frozen=True)
class UserProfile:
    full_name: str
    student_identifier: str
    consent_timestamp: str
    status: str = "active"


def now_utc_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def get_connection(db_path: Path | str = BIOMETRIC_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_biometric_db(db_path: Path | str = BIOMETRIC_DB_PATH) -> None:
    with closing(get_connection(db_path)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                student_identifier TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL,
                consent_timestamp TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS enrollment_samples (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                embedding_vector TEXT NOT NULL,
                capture_timestamp TEXT NOT NULL,
                quality_score REAL NOT NULL,
                image_path TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS checkin_events (
                id TEXT PRIMARY KEY,
                user_id TEXT,
                timestamp TEXT NOT NULL,
                result TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                camera_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                latency_ms REAL NOT NULL DEFAULT 0,
                suppress_duplicate INTEGER NOT NULL DEFAULT 0,
                matched_user_name TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS system_config (
                config_key TEXT PRIMARY KEY,
                config_value TEXT NOT NULL
            )
            """
        )
        defaults = asdict(SystemConfig())
        for key, value in defaults.items():
            connection.execute(
                """
                INSERT INTO system_config (config_key, config_value)
                VALUES (?, ?)
                ON CONFLICT(config_key) DO NOTHING
                """,
                (key, json.dumps(value)),
            )
        connection.commit()


def ensure_storage_dirs(image_dir: Path | str = ENROLLMENT_IMAGE_DIR) -> Path:
    path = Path(image_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_system_config(db_path: Path | str = BIOMETRIC_DB_PATH) -> SystemConfig:
    initialize_biometric_db(db_path)
    with closing(get_connection(db_path)) as connection:
        rows = connection.execute("SELECT config_key, config_value FROM system_config").fetchall()
    payload = {row["config_key"]: json.loads(row["config_value"]) for row in rows}
    return SystemConfig(**payload)


def save_system_config(config: SystemConfig, db_path: Path | str = BIOMETRIC_DB_PATH) -> None:
    initialize_biometric_db(db_path)
    with closing(get_connection(db_path)) as connection:
        for key, value in asdict(config).items():
            connection.execute(
                """
                INSERT INTO system_config (config_key, config_value)
                VALUES (?, ?)
                ON CONFLICT(config_key) DO UPDATE SET config_value = excluded.config_value
                """,
                (key, json.dumps(value)),
            )
        connection.commit()


def _row_to_user(row: sqlite3.Row) -> User:
    return User(
        id=row["id"],
        full_name=row["full_name"],
        student_identifier=row["student_identifier"],
        status=row["status"],
        consent_timestamp=row["consent_timestamp"],
        created_at=row["created_at"],
    )


def _row_to_sample(row: sqlite3.Row) -> EnrollmentSample:
    return EnrollmentSample(
        id=row["id"],
        user_id=row["user_id"],
        embedding_vector=json.loads(row["embedding_vector"]),
        capture_timestamp=row["capture_timestamp"],
        quality_score=float(row["quality_score"]),
        image_path=row["image_path"],
    )


def _row_to_event(row: sqlite3.Row) -> CheckInEvent:
    return CheckInEvent(
        id=row["id"],
        user_id=row["user_id"],
        timestamp=row["timestamp"],
        result=row["result"],
        confidence_score=float(row["confidence_score"]),
        camera_id=row["camera_id"],
        session_id=row["session_id"],
        latency_ms=float(row["latency_ms"]),
        suppress_duplicate=bool(row["suppress_duplicate"]),
        matched_user_name=row["matched_user_name"],
    )


def list_users(db_path: Path | str = BIOMETRIC_DB_PATH) -> list[User]:
    initialize_biometric_db(db_path)
    with closing(get_connection(db_path)) as connection:
        rows = connection.execute(
            "SELECT * FROM users ORDER BY created_at DESC, full_name ASC"
        ).fetchall()
    return [_row_to_user(row) for row in rows]


def list_enrollment_samples(
    user_id: str | None = None,
    db_path: Path | str = BIOMETRIC_DB_PATH,
) -> list[EnrollmentSample]:
    initialize_biometric_db(db_path)
    with closing(get_connection(db_path)) as connection:
        if user_id:
            rows = connection.execute(
                "SELECT * FROM enrollment_samples WHERE user_id = ? ORDER BY capture_timestamp DESC",
                (user_id,),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM enrollment_samples ORDER BY capture_timestamp DESC"
            ).fetchall()
    return [_row_to_sample(row) for row in rows]


def list_checkin_events(
    limit: int = 100,
    db_path: Path | str = BIOMETRIC_DB_PATH,
) -> list[CheckInEvent]:
    initialize_biometric_db(db_path)
    with closing(get_connection(db_path)) as connection:
        rows = connection.execute(
            "SELECT * FROM checkin_events ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_row_to_event(row) for row in rows]


def set_user_status(
    user_id: str,
    status: str,
    db_path: Path | str = BIOMETRIC_DB_PATH,
) -> None:
    if status not in SUPPORTED_USER_STATUSES:
        raise ValueError(f"Unsupported status: {status}")
    initialize_biometric_db(db_path)
    with closing(get_connection(db_path)) as connection:
        connection.execute("UPDATE users SET status = ? WHERE id = ?", (status, user_id))
        connection.commit()


def open_image(frame: bytes | Image.Image | np.ndarray) -> Image.Image:
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if isinstance(frame, np.ndarray):
        array = frame
        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)
        return Image.fromarray(array.astype(np.uint8)).convert("RGB")
    if isinstance(frame, (bytes, bytearray)):
        from io import BytesIO

        with BytesIO(frame) as buffer:
            with Image.open(buffer) as image:
                return image.convert("RGB")
    raise TypeError("Unsupported frame type.")


def _central_crop(image: Image.Image, crop_ratio: float = 0.78) -> Image.Image:
    width, height = image.size
    crop_width = max(int(width * crop_ratio), 1)
    crop_height = max(int(height * crop_ratio), 1)
    left = max((width - crop_width) // 2, 0)
    top = max((height - crop_height) // 2, 0)
    return image.crop((left, top, left + crop_width, top + crop_height))


def compute_quality_score(image: Image.Image) -> float:
    grayscale = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    contrast = float(grayscale.std())
    brightness = float(grayscale.mean())
    centered_brightness = 1.0 - min(abs(brightness - 0.55) / 0.55, 1.0)
    return round(max(0.0, min(1.0, contrast * 1.6 + centered_brightness * 0.18)), 4)


def extract_embedding(frame: bytes | Image.Image | np.ndarray) -> tuple[list[float], float]:
    image = open_image(frame)
    cropped = _central_crop(image)
    resized = cropped.resize((32, 32))
    array = np.asarray(resized, dtype=np.float32) / 255.0
    grayscale = array.mean(axis=2)
    gx = np.abs(np.diff(grayscale, axis=1, prepend=grayscale[:, :1]))
    gy = np.abs(np.diff(grayscale, axis=0, prepend=grayscale[:1, :]))
    feature_stack = np.concatenate(
        [
            grayscale.flatten(),
            gx.flatten(),
            gy.flatten(),
            array.mean(axis=(0, 1)),
            array.std(axis=(0, 1)),
        ]
    )
    norm = float(np.linalg.norm(feature_stack))
    embedding = feature_stack if norm == 0 else feature_stack / norm
    quality = compute_quality_score(cropped)
    return embedding.astype(float).tolist(), quality


def compute_match_confidence(left: list[float], right: list[float]) -> float:
    left_array = np.asarray(left, dtype=np.float32)
    right_array = np.asarray(right, dtype=np.float32)
    if left_array.shape != right_array.shape or left_array.size == 0:
        return 0.0
    mean_absolute_distance = float(np.mean(np.abs(left_array - right_array)))
    return max(0.0, min(1.0, 1.0 - (mean_absolute_distance * 60.0)))


def _save_enrollment_image(
    image: Image.Image,
    user_id: str,
    sample_id: str,
    image_dir: Path | str = ENROLLMENT_IMAGE_DIR,
) -> str:
    storage_dir = ensure_storage_dirs(image_dir) / user_id
    storage_dir.mkdir(parents=True, exist_ok=True)
    image_path = storage_dir / f"{sample_id}.png"
    image.save(image_path, format="PNG")
    return str(image_path)


def enroll_user(
    user_profile: UserProfile,
    captured_frames: list[bytes | Image.Image | np.ndarray],
    db_path: Path | str = BIOMETRIC_DB_PATH,
    image_dir: Path | str = ENROLLMENT_IMAGE_DIR,
) -> dict[str, Any]:
    initialize_biometric_db(db_path)
    if not captured_frames:
        raise ValueError("At least one enrollment image is required.")
    if user_profile.status not in SUPPORTED_USER_STATUSES:
        raise ValueError(f"Unsupported user status: {user_profile.status}")

    accepted_samples: list[EnrollmentSample] = []
    rejected_count = 0
    threshold_quality = 0.35
    user_id = str(uuid.uuid4())
    created_at = now_utc_iso()

    with closing(get_connection(db_path)) as connection:
        existing = connection.execute(
            "SELECT id FROM users WHERE student_identifier = ?",
            (user_profile.student_identifier,),
        ).fetchone()
        if existing is not None:
            raise ValueError("Student identifier already exists.")

        for frame in captured_frames:
            image = open_image(frame)
            embedding, quality_score = extract_embedding(image)
            if quality_score < threshold_quality:
                rejected_count += 1
                continue
            sample_id = str(uuid.uuid4())
            image_path = _save_enrollment_image(image, user_id, sample_id, image_dir)
            accepted_samples.append(
                EnrollmentSample(
                    id=sample_id,
                    user_id=user_id,
                    embedding_vector=embedding,
                    capture_timestamp=now_utc_iso(),
                    quality_score=quality_score,
                    image_path=image_path,
                )
            )

        if not accepted_samples:
            raise ValueError("No enrollment image passed the quality threshold.")

        connection.execute(
            """
            INSERT INTO users (id, full_name, student_identifier, status, consent_timestamp, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                user_profile.full_name,
                user_profile.student_identifier,
                user_profile.status,
                user_profile.consent_timestamp,
                created_at,
            ),
        )
        for sample in accepted_samples:
            connection.execute(
                """
                INSERT INTO enrollment_samples (
                    id, user_id, embedding_vector, capture_timestamp, quality_score, image_path
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    sample.id,
                    sample.user_id,
                    json.dumps(sample.embedding_vector),
                    sample.capture_timestamp,
                    sample.quality_score,
                    sample.image_path,
                ),
            )
        connection.commit()

    return {
        "user": User(
            id=user_id,
            full_name=user_profile.full_name,
            student_identifier=user_profile.student_identifier,
            status=user_profile.status,
            consent_timestamp=user_profile.consent_timestamp,
            created_at=created_at,
        ),
        "accepted_sample_count": len(accepted_samples),
        "rejected_sample_count": rejected_count,
        "average_quality_score": round(
            float(np.mean([sample.quality_score for sample in accepted_samples])), 4
        ),
        "engine": "pixelprint-fallback",
    }


def _active_samples_with_users(
    db_path: Path | str = BIOMETRIC_DB_PATH,
) -> list[tuple[EnrollmentSample, User]]:
    initialize_biometric_db(db_path)
    with closing(get_connection(db_path)) as connection:
        rows = connection.execute(
            """
            SELECT
                enrollment_samples.*,
                users.full_name,
                users.student_identifier,
                users.status,
                users.consent_timestamp,
                users.created_at
            FROM enrollment_samples
            JOIN users ON users.id = enrollment_samples.user_id
            WHERE users.status = 'active'
            """
        ).fetchall()
    pairs = []
    for row in rows:
        sample = _row_to_sample(row)
        user = User(
            id=row["user_id"],
            full_name=row["full_name"],
            student_identifier=row["student_identifier"],
            status=row["status"],
            consent_timestamp=row["consent_timestamp"],
            created_at=row["created_at"],
        )
        pairs.append((sample, user))
    return pairs


def recognize_frame(
    frame: bytes | Image.Image | np.ndarray,
    db_path: Path | str = BIOMETRIC_DB_PATH,
    system_config: SystemConfig | None = None,
    camera_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    initialize_biometric_db(db_path)
    config = system_config or load_system_config(db_path)
    started = time.perf_counter()
    probe_embedding, quality_score = extract_embedding(frame)
    sample_pairs = _active_samples_with_users(db_path)

    best_similarity = 0.0
    best_user: User | None = None
    for sample, user in sample_pairs:
        confidence = compute_match_confidence(probe_embedding, sample.embedding_vector)
        if confidence > best_similarity:
            best_similarity = confidence
            best_user = user

    is_match = best_user is not None and best_similarity >= config.match_threshold
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "matched_user": best_user,
        "confidence_score": round(best_similarity, 4),
        "quality_score": quality_score,
        "result": "match" if is_match else "no_match",
        "camera_id": camera_id or config.active_camera_name,
        "session_id": session_id or str(uuid.uuid4()),
        "latency_ms": latency_ms,
        "match_threshold": config.match_threshold,
        "engine": "pixelprint-fallback",
        "embedding_vector": probe_embedding,
    }


def record_checkin(
    recognition_result: dict[str, Any],
    db_path: Path | str = BIOMETRIC_DB_PATH,
    system_config: SystemConfig | None = None,
) -> CheckInEvent:
    initialize_biometric_db(db_path)
    config = system_config or load_system_config(db_path)
    event_id = str(uuid.uuid4())
    event_timestamp = now_utc_iso()
    matched_user: User | None = recognition_result.get("matched_user")
    result = recognition_result["result"]
    suppress_duplicate = False

    if matched_user is not None and result == "match":
        cutoff = datetime.fromisoformat(event_timestamp) - timedelta(
            seconds=config.duplicate_checkin_cooldown_seconds
        )
        with closing(get_connection(db_path)) as connection:
            recent_row = connection.execute(
                """
                SELECT timestamp
                FROM checkin_events
                WHERE user_id = ? AND result = 'match'
                ORDER BY timestamp DESC
                LIMIT 1
                """,
                (matched_user.id,),
            ).fetchone()
        if recent_row is not None and datetime.fromisoformat(recent_row["timestamp"]) >= cutoff:
            suppress_duplicate = True

    event = CheckInEvent(
        id=event_id,
        user_id=matched_user.id if matched_user is not None else None,
        timestamp=event_timestamp,
        result=result,
        confidence_score=float(recognition_result["confidence_score"]),
        camera_id=str(recognition_result["camera_id"]),
        session_id=str(recognition_result["session_id"]),
        latency_ms=float(recognition_result["latency_ms"]),
        suppress_duplicate=suppress_duplicate,
        matched_user_name=matched_user.full_name if matched_user is not None else None,
    )

    with closing(get_connection(db_path)) as connection:
        connection.execute(
            """
            INSERT INTO checkin_events (
                id, user_id, timestamp, result, confidence_score, camera_id, session_id,
                latency_ms, suppress_duplicate, matched_user_name
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.id,
                event.user_id,
                event.timestamp,
                event.result,
                event.confidence_score,
                event.camera_id,
                event.session_id,
                event.latency_ms,
                int(event.suppress_duplicate),
                event.matched_user_name,
            ),
        )
        connection.commit()
    return event


def fetch_metrics(
    window_days: int = 14,
    db_path: Path | str = BIOMETRIC_DB_PATH,
) -> dict[str, Any]:
    initialize_biometric_db(db_path)
    window_start = (datetime.now(UTC) - timedelta(days=window_days)).replace(microsecond=0).isoformat()
    with closing(get_connection(db_path)) as connection:
        total_users = connection.execute("SELECT COUNT(*) AS count FROM users").fetchone()["count"]
        active_users = connection.execute(
            "SELECT COUNT(*) AS count FROM users WHERE status = 'active'"
        ).fetchone()["count"]
        total_samples = connection.execute(
            "SELECT COUNT(*) AS count FROM enrollment_samples"
        ).fetchone()["count"]
        rows = connection.execute(
            "SELECT * FROM checkin_events WHERE timestamp >= ? ORDER BY timestamp DESC",
            (window_start,),
        ).fetchall()

    events = [_row_to_event(row) for row in rows]
    matched_events = [event for event in events if event.result == "match"]
    non_duplicate_matches = [event for event in matched_events if not event.suppress_duplicate]
    median_latency_ms = (
        round(float(np.median([event.latency_ms for event in events])), 2) if events else 0.0
    )
    success_rate = round(len(matched_events) / len(events), 4) if events else 0.0
    duplicate_suppression_count = sum(1 for event in matched_events if event.suppress_duplicate)

    return {
        "window_days": window_days,
        "total_users": total_users,
        "active_users": active_users,
        "total_samples": total_samples,
        "total_events": len(events),
        "matched_events": len(matched_events),
        "successful_unique_checkins": len(non_duplicate_matches),
        "no_match_events": sum(1 for event in events if event.result == "no_match"),
        "duplicate_suppression_count": duplicate_suppression_count,
        "median_latency_ms": median_latency_ms,
        "success_rate": success_rate,
        "recent_events": events[:10],
    }
