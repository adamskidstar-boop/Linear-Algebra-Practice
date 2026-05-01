from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests


RECOVERY_DB_PATH = Path("athlete_recovery.db")
SYNC_SETTINGS_PATH = Path("athlete_sync_settings.json")
DEFAULT_SYNC_INBOX = Path("sync_inbox")
DEFAULT_APPLE_HEALTH_CSV = DEFAULT_SYNC_INBOX / "apple_health_daily.csv"
DEFAULT_STRAVA_JSON = DEFAULT_SYNC_INBOX / "strava_activities.json"
STRAVA_API_URL = "https://www.strava.com/api/v3/athlete/activities"
INTENSITY_ORDER = ["low", "moderate", "high"]
INTENSITY_SCORES = {"low": 1, "moderate": 2, "high": 3}
MIN_INSIGHT_RECORDS = 7
ROLLING_WINDOW = 7


@dataclass(frozen=True)
class DailyRecoveryRecord:
    date: str
    sleep_hours: float | None = None
    resting_hr: int | None = None
    workout_minutes: int | None = None
    workout_intensity: str | None = None
    sleep_source: str = "manual"
    resting_hr_source: str = "manual"
    workout_source: str = "manual"
    sleep_locked: bool = False
    resting_hr_locked: bool = False
    workout_locked: bool = False
    sleep_last_synced_at: str | None = None
    resting_hr_last_synced_at: str | None = None
    workout_last_synced_at: str | None = None
    sync_run_id: str | None = None
    workout_intensity_inferred: bool = False
    updated_at: str | None = None


@dataclass(frozen=True)
class AppleHealthDailyPayload:
    date: str
    sleep_hours: float | None
    resting_hr: int | None
    source_timestamp: str | None = None


@dataclass(frozen=True)
class StravaWorkoutDailyPayload:
    date: str
    workout_minutes: int | None
    workout_intensity: str | None
    source_timestamp: str | None = None
    workout_intensity_inferred: bool = False


@dataclass(frozen=True)
class SyncSettings:
    apple_health_csv_path: str = str(DEFAULT_APPLE_HEALTH_CSV)
    strava_json_path: str = str(DEFAULT_STRAVA_JSON)
    strava_access_token: str = ""
    strava_api_enabled: bool = False
    auto_sync_enabled: bool = True
    lookback_days: int = 14
    sync_hour_local: int = 6


def now_utc_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def get_connection(db_path: Path | str = RECOVERY_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    row = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table_name,),
    ).fetchone()
    return row is not None


def _columns_for_table(connection: sqlite3.Connection, table_name: str) -> dict[str, sqlite3.Row]:
    return {
        row["name"]: row
        for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    }


def _create_daily_entries_table(connection: sqlite3.Connection, table_name: str) -> None:
    connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            entry_date TEXT PRIMARY KEY,
            sleep_hours REAL,
            resting_hr INTEGER,
            workout_minutes INTEGER,
            workout_intensity TEXT CHECK (workout_intensity IN ('low', 'moderate', 'high')),
            sleep_source TEXT NOT NULL DEFAULT 'manual',
            resting_hr_source TEXT NOT NULL DEFAULT 'manual',
            workout_source TEXT NOT NULL DEFAULT 'manual',
            sleep_locked INTEGER NOT NULL DEFAULT 0,
            resting_hr_locked INTEGER NOT NULL DEFAULT 0,
            workout_locked INTEGER NOT NULL DEFAULT 0,
            sleep_last_synced_at TEXT,
            resting_hr_last_synced_at TEXT,
            workout_last_synced_at TEXT,
            sync_run_id TEXT,
            workout_intensity_inferred INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def _migrate_daily_entries_table(connection: sqlite3.Connection) -> None:
    if not _table_exists(connection, "daily_recovery_entries"):
        _create_daily_entries_table(connection, "daily_recovery_entries")
        return

    columns = _columns_for_table(connection, "daily_recovery_entries")
    needs_migration = (
        "sleep_source" not in columns
        or columns["sleep_hours"]["notnull"] == 1
        or columns["resting_hr"]["notnull"] == 1
        or columns["workout_minutes"]["notnull"] == 1
        or columns["workout_intensity"]["notnull"] == 1
    )
    if not needs_migration:
        return

    _create_daily_entries_table(connection, "daily_recovery_entries_migrated")
    connection.execute(
        """
        INSERT INTO daily_recovery_entries_migrated (
            entry_date,
            sleep_hours,
            resting_hr,
            workout_minutes,
            workout_intensity,
            sleep_source,
            resting_hr_source,
            workout_source,
            sleep_locked,
            resting_hr_locked,
            workout_locked,
            updated_at
        )
        SELECT
            entry_date,
            sleep_hours,
            resting_hr,
            workout_minutes,
            workout_intensity,
            'manual',
            'manual',
            'manual',
            1,
            1,
            1,
            CURRENT_TIMESTAMP
        FROM daily_recovery_entries
        """
    )
    connection.execute("DROP TABLE daily_recovery_entries")
    connection.execute("ALTER TABLE daily_recovery_entries_migrated RENAME TO daily_recovery_entries")


def _create_sync_runs_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS sync_runs (
            sync_run_id TEXT PRIMARY KEY,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            status TEXT NOT NULL,
            apple_health_status TEXT NOT NULL DEFAULT 'pending',
            strava_status TEXT NOT NULL DEFAULT 'pending',
            apple_records_imported INTEGER NOT NULL DEFAULT 0,
            strava_records_imported INTEGER NOT NULL DEFAULT 0,
            message TEXT NOT NULL DEFAULT ''
        )
        """
    )


def initialize_recovery_db(db_path: Path | str = RECOVERY_DB_PATH) -> None:
    with get_connection(db_path) as connection:
        _migrate_daily_entries_table(connection)
        _create_sync_runs_table(connection)
        connection.commit()


def load_sync_settings(settings_path: Path | str = SYNC_SETTINGS_PATH) -> SyncSettings:
    path = Path(settings_path)
    if not path.exists():
        return SyncSettings()
    payload = json.loads(path.read_text(encoding="utf-8"))
    return SyncSettings(**payload)


def save_sync_settings(
    settings: SyncSettings,
    settings_path: Path | str = SYNC_SETTINGS_PATH,
) -> None:
    path = Path(settings_path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")


def _row_to_record(row: sqlite3.Row | None) -> DailyRecoveryRecord | None:
    if row is None:
        return None
    return DailyRecoveryRecord(
        date=row["entry_date"],
        sleep_hours=float(row["sleep_hours"]) if row["sleep_hours"] is not None else None,
        resting_hr=int(row["resting_hr"]) if row["resting_hr"] is not None else None,
        workout_minutes=int(row["workout_minutes"]) if row["workout_minutes"] is not None else None,
        workout_intensity=row["workout_intensity"],
        sleep_source=row["sleep_source"],
        resting_hr_source=row["resting_hr_source"],
        workout_source=row["workout_source"],
        sleep_locked=bool(row["sleep_locked"]),
        resting_hr_locked=bool(row["resting_hr_locked"]),
        workout_locked=bool(row["workout_locked"]),
        sleep_last_synced_at=row["sleep_last_synced_at"],
        resting_hr_last_synced_at=row["resting_hr_last_synced_at"],
        workout_last_synced_at=row["workout_last_synced_at"],
        sync_run_id=row["sync_run_id"],
        workout_intensity_inferred=bool(row["workout_intensity_inferred"]),
        updated_at=row["updated_at"],
    )


def fetch_daily_record(
    entry_date: str,
    db_path: Path | str = RECOVERY_DB_PATH,
) -> DailyRecoveryRecord | None:
    initialize_recovery_db(db_path)
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM daily_recovery_entries WHERE entry_date = ?",
            (entry_date,),
        ).fetchone()
    return _row_to_record(row)


def _upsert_record_dict(payload: dict[str, Any], db_path: Path | str = RECOVERY_DB_PATH) -> None:
    initialize_recovery_db(db_path)
    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO daily_recovery_entries (
                entry_date,
                sleep_hours,
                resting_hr,
                workout_minutes,
                workout_intensity,
                sleep_source,
                resting_hr_source,
                workout_source,
                sleep_locked,
                resting_hr_locked,
                workout_locked,
                sleep_last_synced_at,
                resting_hr_last_synced_at,
                workout_last_synced_at,
                sync_run_id,
                workout_intensity_inferred,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entry_date) DO UPDATE SET
                sleep_hours=excluded.sleep_hours,
                resting_hr=excluded.resting_hr,
                workout_minutes=excluded.workout_minutes,
                workout_intensity=excluded.workout_intensity,
                sleep_source=excluded.sleep_source,
                resting_hr_source=excluded.resting_hr_source,
                workout_source=excluded.workout_source,
                sleep_locked=excluded.sleep_locked,
                resting_hr_locked=excluded.resting_hr_locked,
                workout_locked=excluded.workout_locked,
                sleep_last_synced_at=excluded.sleep_last_synced_at,
                resting_hr_last_synced_at=excluded.resting_hr_last_synced_at,
                workout_last_synced_at=excluded.workout_last_synced_at,
                sync_run_id=excluded.sync_run_id,
                workout_intensity_inferred=excluded.workout_intensity_inferred,
                updated_at=excluded.updated_at
            """,
            (
                payload["entry_date"],
                payload["sleep_hours"],
                payload["resting_hr"],
                payload["workout_minutes"],
                payload["workout_intensity"],
                payload["sleep_source"],
                payload["resting_hr_source"],
                payload["workout_source"],
                int(payload["sleep_locked"]),
                int(payload["resting_hr_locked"]),
                int(payload["workout_locked"]),
                payload["sleep_last_synced_at"],
                payload["resting_hr_last_synced_at"],
                payload["workout_last_synced_at"],
                payload["sync_run_id"],
                int(payload["workout_intensity_inferred"]),
                payload["updated_at"],
            ),
        )
        connection.commit()


def upsert_daily_record(
    record: DailyRecoveryRecord,
    db_path: Path | str = RECOVERY_DB_PATH,
) -> None:
    existing = fetch_daily_record(record.date, db_path)
    payload = {
        "entry_date": record.date,
        "sleep_hours": record.sleep_hours,
        "resting_hr": record.resting_hr,
        "workout_minutes": record.workout_minutes,
        "workout_intensity": record.workout_intensity,
        "sleep_source": record.sleep_source or "manual",
        "resting_hr_source": record.resting_hr_source or "manual",
        "workout_source": record.workout_source or "manual",
        "sleep_locked": record.sleep_locked or True,
        "resting_hr_locked": record.resting_hr_locked or True,
        "workout_locked": record.workout_locked or True,
        "sleep_last_synced_at": record.sleep_last_synced_at,
        "resting_hr_last_synced_at": record.resting_hr_last_synced_at,
        "workout_last_synced_at": record.workout_last_synced_at,
        "sync_run_id": record.sync_run_id,
        "workout_intensity_inferred": record.workout_intensity_inferred,
        "updated_at": now_utc_iso(),
    }
    if existing is not None:
        payload["sleep_last_synced_at"] = record.sleep_last_synced_at or existing.sleep_last_synced_at
        payload["resting_hr_last_synced_at"] = (
            record.resting_hr_last_synced_at or existing.resting_hr_last_synced_at
        )
        payload["workout_last_synced_at"] = record.workout_last_synced_at or existing.workout_last_synced_at
        payload["sync_run_id"] = record.sync_run_id or existing.sync_run_id
    _upsert_record_dict(payload, db_path)


def fetch_daily_records(
    db_path: Path | str = RECOVERY_DB_PATH,
) -> list[DailyRecoveryRecord]:
    initialize_recovery_db(db_path)
    with get_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM daily_recovery_entries ORDER BY entry_date ASC"
        ).fetchall()
    return [_row_to_record(row) for row in rows if _row_to_record(row) is not None]


def records_to_frame(records: list[DailyRecoveryRecord]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(
            columns=[
                "date",
                "sleep_hours",
                "resting_hr",
                "workout_minutes",
                "workout_intensity",
                "sleep_source",
                "resting_hr_source",
                "workout_source",
                "sleep_locked",
                "resting_hr_locked",
                "workout_locked",
                "sleep_last_synced_at",
                "resting_hr_last_synced_at",
                "workout_last_synced_at",
                "sync_run_id",
                "workout_intensity_inferred",
                "updated_at",
            ]
        )

    frame = pd.DataFrame(asdict(record) for record in records)
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").reset_index(drop=True)
    frame["workout_intensity"] = pd.Categorical(
        frame["workout_intensity"],
        categories=INTENSITY_ORDER,
        ordered=True,
    )
    frame["workout_intensity_score"] = frame["workout_intensity"].map(INTENSITY_SCORES)
    frame["resting_hr_rolling_avg"] = (
        frame["resting_hr"].rolling(window=ROLLING_WINDOW, min_periods=1).mean().round(2)
    )
    frame["sleep_hours_rolling_avg"] = (
        frame["sleep_hours"].rolling(window=ROLLING_WINDOW, min_periods=1).mean().round(2)
    )
    return frame


def _safe_correlation(series_a: pd.Series, series_b: pd.Series) -> float | None:
    valid = pd.concat([series_a, series_b], axis=1).dropna()
    if len(valid) < 3:
        return None
    left = valid.iloc[:, 0]
    right = valid.iloc[:, 1]
    if left.nunique() < 2 or right.nunique() < 2:
        return None
    value = float(np.corrcoef(left.astype(float), right.astype(float))[0, 1])
    if np.isnan(value):
        return None
    return value


def _sleep_bucket(hours: float) -> str:
    if hours < 6:
        return "<6h"
    if hours < 7:
        return "6-7h"
    if hours < 8:
        return "7-8h"
    return "8h+"


def _minutes_bucket(minutes: float) -> str:
    if minutes < 30:
        return "<30 min"
    if minutes < 60:
        return "30-59 min"
    if minutes < 90:
        return "60-89 min"
    return "90+ min"


def build_grouped_summaries(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if frame.empty:
        return {
            "sleep": pd.DataFrame(columns=["sleep_bucket", "days", "avg_resting_hr"]),
            "minutes": pd.DataFrame(columns=["minutes_bucket", "days", "avg_resting_hr"]),
            "intensity": pd.DataFrame(columns=["workout_intensity", "days", "avg_resting_hr"]),
        }

    sleep_frame = frame.dropna(subset=["sleep_hours", "resting_hr"]).assign(
        sleep_bucket=frame.dropna(subset=["sleep_hours", "resting_hr"])["sleep_hours"].map(_sleep_bucket)
    )
    minutes_frame = frame.dropna(subset=["workout_minutes", "resting_hr"]).assign(
        minutes_bucket=frame.dropna(subset=["workout_minutes", "resting_hr"])["workout_minutes"].map(
            _minutes_bucket
        )
    )
    intensity_frame = frame.dropna(subset=["workout_intensity", "resting_hr"])

    sleep_summary = (
        sleep_frame.groupby("sleep_bucket", observed=False)
        .agg(days=("date", "count"), avg_resting_hr=("resting_hr", "mean"))
        .reset_index()
    )
    minutes_summary = (
        minutes_frame.groupby("minutes_bucket", observed=False)
        .agg(days=("date", "count"), avg_resting_hr=("resting_hr", "mean"))
        .reset_index()
    )
    intensity_summary = (
        intensity_frame.groupby("workout_intensity", observed=False)
        .agg(days=("date", "count"), avg_resting_hr=("resting_hr", "mean"))
        .reset_index()
    )

    for summary in (sleep_summary, minutes_summary, intensity_summary):
        if not summary.empty:
            summary["avg_resting_hr"] = summary["avg_resting_hr"].round(2)

    return {
        "sleep": sleep_summary,
        "minutes": minutes_summary,
        "intensity": intensity_summary,
    }


def _format_direction(correlation: float) -> str:
    return "lower" if correlation < 0 else "higher"


def _strength_label(correlation: float) -> str:
    magnitude = abs(correlation)
    if magnitude >= 0.6:
        return "strong"
    if magnitude >= 0.35:
        return "moderate"
    return "light"


def generate_insight_cards(frame: pd.DataFrame) -> list[str]:
    analysis_frame = frame.dropna(subset=["resting_hr"])
    if len(analysis_frame) < MIN_INSIGHT_RECORDS:
        return [
            "Keep logging or syncing daily entries. Insights become more trustworthy after at least 7 days with resting heart rate data."
        ]

    correlations = [
        ("sleep_hours", "sleep duration"),
        ("workout_minutes", "workout minutes"),
        ("workout_intensity_score", "workout intensity"),
    ]

    scored_patterns: list[tuple[float, str]] = []
    for column, label in correlations:
        correlation = _safe_correlation(analysis_frame[column], analysis_frame["resting_hr"])
        if correlation is None:
            continue
        scored_patterns.append(
            (
                abs(correlation),
                f"{_strength_label(correlation).capitalize()} evidence in your data suggests "
                f"{label} is associated with {_format_direction(correlation)} resting heart rate "
                f"(correlation {correlation:.2f}).",
            )
        )

    summaries = build_grouped_summaries(analysis_frame)
    sleep_summary = summaries["sleep"]
    if not sleep_summary.empty and sleep_summary["days"].max() >= 2:
        best_sleep_row = sleep_summary.sort_values(
            ["avg_resting_hr", "sleep_bucket"],
            ascending=[True, True],
        ).iloc[0]
        scored_patterns.append(
            (
                0.2,
                f"In your logged days, the {best_sleep_row['sleep_bucket']} sleep range has the lowest average resting heart rate "
                f"at {best_sleep_row['avg_resting_hr']:.2f} bpm.",
            )
        )

    intensity_summary = summaries["intensity"]
    if not intensity_summary.empty and intensity_summary["days"].max() >= 2:
        best_intensity_row = intensity_summary.sort_values(
            ["avg_resting_hr", "workout_intensity"],
            ascending=[True, True],
        ).iloc[0]
        scored_patterns.append(
            (
                0.15,
                f"Among your intensity levels, {best_intensity_row['workout_intensity']} days currently line up with the lowest average resting heart rate "
                f"at {best_intensity_row['avg_resting_hr']:.2f} bpm.",
            )
        )

    if not scored_patterns:
        return [
            "You have enough entries to start exploring trends, but the app does not yet see a stable association between your inputs and resting heart rate."
        ]

    ranked = sorted(scored_patterns, key=lambda item: item[0], reverse=True)
    return [message for _, message in ranked[:3]]


def latest_summary_metrics(frame: pd.DataFrame) -> dict[str, str]:
    if frame.empty:
        return {
            "entries": "0",
            "latest_resting_hr": "N/A",
            "avg_sleep": "N/A",
            "avg_workout_minutes": "N/A",
        }

    latest_with_hr = frame.dropna(subset=["resting_hr"])
    latest_hr = "N/A"
    if not latest_with_hr.empty:
        latest_hr = f"{int(latest_with_hr.iloc[-1]['resting_hr'])} bpm"
    return {
        "entries": str(len(frame)),
        "latest_resting_hr": latest_hr,
        "avg_sleep": f"{frame['sleep_hours'].dropna().mean():.1f} h" if frame["sleep_hours"].dropna().size else "N/A",
        "avg_workout_minutes": (
            f"{frame['workout_minutes'].dropna().mean():.0f} min"
            if frame["workout_minutes"].dropna().size
            else "N/A"
        ),
    }


def _format_delta(current_value: float | None, baseline_value: float | None, suffix: str) -> str:
    if current_value is None or baseline_value is None:
        return "Not enough data"
    delta = current_value - baseline_value
    if abs(delta) < 0.05:
        return f"About even vs baseline ({baseline_value:.1f}{suffix})"
    direction = "up" if delta > 0 else "down"
    return f"{direction} {abs(delta):.1f}{suffix} vs baseline ({baseline_value:.1f}{suffix})"


def compute_recent_baseline_metrics(frame: pd.DataFrame) -> list[dict[str, str]]:
    if frame.empty:
        return []

    recent = frame.tail(7)
    baseline = frame

    def mean_or_none(series: pd.Series) -> float | None:
        values = series.dropna()
        if values.empty:
            return None
        return float(values.mean())

    recent_resting_hr = mean_or_none(recent["resting_hr"])
    baseline_resting_hr = mean_or_none(baseline["resting_hr"])
    recent_sleep = mean_or_none(recent["sleep_hours"])
    baseline_sleep = mean_or_none(baseline["sleep_hours"])
    recent_minutes = mean_or_none(recent["workout_minutes"])
    baseline_minutes = mean_or_none(baseline["workout_minutes"])
    recent_consistency = float(recent["resting_hr"].dropna().std(ddof=0)) if recent["resting_hr"].dropna().size >= 2 else None
    baseline_consistency = (
        float(baseline["resting_hr"].dropna().std(ddof=0)) if baseline["resting_hr"].dropna().size >= 2 else None
    )

    metrics: list[dict[str, str]] = []
    metrics.append(
        {
            "label": "Recent Resting HR",
            "value": f"{recent_resting_hr:.1f} bpm" if recent_resting_hr is not None else "N/A",
            "comparison": _format_delta(recent_resting_hr, baseline_resting_hr, " bpm"),
        }
    )
    metrics.append(
        {
            "label": "Recent Sleep",
            "value": f"{recent_sleep:.1f} h" if recent_sleep is not None else "N/A",
            "comparison": _format_delta(recent_sleep, baseline_sleep, " h"),
        }
    )
    metrics.append(
        {
            "label": "Recent Workout Load",
            "value": f"{recent_minutes:.0f} min" if recent_minutes is not None else "N/A",
            "comparison": _format_delta(recent_minutes, baseline_minutes, " min"),
        }
    )
    metrics.append(
        {
            "label": "Recovery Consistency",
            "value": f"{recent_consistency:.1f} bpm sd" if recent_consistency is not None else "N/A",
            "comparison": _format_delta(recent_consistency, baseline_consistency, " bpm"),
        }
    )
    return metrics


def summarize_best_zones(frame: pd.DataFrame) -> list[dict[str, str]]:
    summaries = build_grouped_summaries(frame)
    zone_cards: list[dict[str, str]] = []
    mapping = [
        ("sleep", "sleep_bucket", "Sleep"),
        ("minutes", "minutes_bucket", "Workout Minutes"),
        ("intensity", "workout_intensity", "Workout Intensity"),
    ]
    for summary_name, column_name, label in mapping:
        summary = summaries[summary_name]
        if summary.empty:
            continue
        eligible = summary[summary["days"] >= 2]
        if eligible.empty:
            continue
        best_row = eligible.sort_values(["avg_resting_hr", column_name], ascending=[True, True]).iloc[0]
        zone_cards.append(
            {
                "label": label,
                "zone": str(best_row[column_name]),
                "description": (
                    f"Your lowest average resting heart rate appears in the {best_row[column_name]} range "
                    f"at {best_row['avg_resting_hr']:.2f} bpm across {int(best_row['days'])} logged days."
                ),
            }
        )
    return zone_cards


def _confidence_label(usable_days: int, magnitude: float) -> str:
    if usable_days >= 14 and magnitude >= 0.45:
        return "High confidence"
    if usable_days >= 9 and magnitude >= 0.25:
        return "Medium confidence"
    return "Early signal"


def build_factor_rankings(frame: pd.DataFrame) -> list[dict[str, str | float]]:
    if frame.empty:
        return []

    factor_specs = [
        ("sleep_hours", "Sleep", "more sleep"),
        ("workout_minutes", "Workout Minutes", "workout volume"),
        ("workout_intensity_score", "Workout Intensity", "workout intensity"),
    ]

    rankings: list[dict[str, str | float]] = []
    for column, label, phrase in factor_specs:
        valid = frame[[column, "resting_hr"]].dropna()
        correlation = _safe_correlation(valid[column], valid["resting_hr"]) if not valid.empty else None
        if correlation is None:
            continue
        direction = "lower" if correlation < 0 else "higher"
        magnitude = abs(correlation)
        rankings.append(
            {
                "factor": label,
                "strength": magnitude,
                "strength_label": _strength_label(correlation).capitalize(),
                "direction": direction,
                "confidence": _confidence_label(len(valid), magnitude),
                "explanation": (
                    f"In your current data, {phrase} is associated with {direction} resting heart rate "
                    f"(correlation {correlation:.2f})."
                ),
            }
        )

    return sorted(rankings, key=lambda item: float(item["strength"]), reverse=True)


def build_recovery_report(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        return {
            "headline": "Start logging or uploading data to unlock your recovery report.",
            "data_strength": "No recovery data yet.",
            "factor_rankings": [],
            "recent_baseline_metrics": [],
            "best_zones": [],
            "takeaways": [],
        }

    restful_days = frame["resting_hr"].dropna().size
    if restful_days < MIN_INSIGHT_RECORDS:
        return {
            "headline": "Your report is warming up.",
            "data_strength": (
                f"You currently have {restful_days} day(s) with resting heart rate data. "
                "The report becomes much more useful after at least 7 such days."
            ),
            "factor_rankings": build_factor_rankings(frame),
            "recent_baseline_metrics": compute_recent_baseline_metrics(frame),
            "best_zones": summarize_best_zones(frame),
            "takeaways": [
                "Keep adding entries so the app can separate short-term noise from stronger recovery patterns."
            ],
        }

    rankings = build_factor_rankings(frame)
    best_zones = summarize_best_zones(frame)
    recent_metrics = compute_recent_baseline_metrics(frame)

    takeaways: list[str] = []
    if rankings:
        top = rankings[0]
        takeaways.append(
            f"{top['factor']} is the strongest signal right now. {top['explanation']}"
        )
    if best_zones:
        takeaways.append(best_zones[0]["description"])
    if recent_metrics:
        takeaways.append(
            f"Over your last 7 days, {recent_metrics[0]['label'].lower()} has been {recent_metrics[0]['comparison'].lower()}."
        )

    headline = "Your recovery report is based on your own recent trends and longer-term baseline."
    data_strength = (
        f"{restful_days} logged day(s) with resting heart rate data. "
        "Interpret these patterns as practical signals, not proof of causation."
    )
    return {
        "headline": headline,
        "data_strength": data_strength,
        "factor_rankings": rankings,
        "recent_baseline_metrics": recent_metrics,
        "best_zones": best_zones,
        "takeaways": takeaways,
    }


def load_apple_health_payloads(csv_path: Path | str) -> list[AppleHealthDailyPayload]:
    path = Path(csv_path)
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    expected_columns = {"date", "sleep_hours", "resting_hr"}
    if not expected_columns.issubset(frame.columns):
        raise ValueError("Apple Health CSV must include date, sleep_hours, and resting_hr columns.")

    payloads: list[AppleHealthDailyPayload] = []
    for row in frame.to_dict(orient="records"):
        payloads.append(
            AppleHealthDailyPayload(
                date=str(row["date"]),
                sleep_hours=float(row["sleep_hours"]) if pd.notna(row["sleep_hours"]) else None,
                resting_hr=int(row["resting_hr"]) if pd.notna(row["resting_hr"]) else None,
                source_timestamp=str(row.get("source_timestamp")) if row.get("source_timestamp") else None,
            )
        )
    return payloads


def _normalize_strava_activity_timestamp(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    return datetime.fromisoformat(normalized)


def _duration_minutes(activity: dict[str, Any]) -> int:
    for key in ("moving_time", "elapsed_time"):
        value = activity.get(key)
        if value is None:
            continue
        numeric = int(float(value))
        if numeric > 600:
            return round(numeric / 60)
        return numeric
    return 0


def _derive_intensity(activity: dict[str, Any], minutes: int) -> tuple[str, bool]:
    average_heartrate = activity.get("average_heartrate")
    suffer_score = activity.get("suffer_score")
    if average_heartrate is not None:
        average_heartrate = float(average_heartrate)
        if average_heartrate >= 160:
            return "high", False
        if average_heartrate >= 135:
            return "moderate", False
        return "low", False
    if suffer_score is not None:
        suffer_score = float(suffer_score)
        if suffer_score >= 80:
            return "high", False
        if suffer_score >= 40:
            return "moderate", False
        return "low", False
    if minutes >= 90:
        return "high", True
    if minutes >= 40:
        return "moderate", True
    return "low", True


def load_strava_payloads_from_json(json_path: Path | str) -> list[StravaWorkoutDailyPayload]:
    path = Path(json_path)
    if not path.exists():
        return []
    activities = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(activities, list):
        raise ValueError("Strava bridge JSON must contain a list of activities.")

    grouped: dict[str, dict[str, Any]] = {}
    for activity in activities:
        start_value = activity.get("start_date_local") or activity.get("start_date")
        if not start_value:
            continue
        start_dt = _normalize_strava_activity_timestamp(str(start_value))
        recovery_date = (start_dt.date() + timedelta(days=1)).isoformat()
        minutes = _duration_minutes(activity)
        intensity, inferred = _derive_intensity(activity, minutes)

        current = grouped.setdefault(
            recovery_date,
            {
                "workout_minutes": 0,
                "workout_intensity": "low",
                "workout_intensity_inferred": True,
                "source_timestamp": start_dt.replace(microsecond=0).isoformat(),
            },
        )
        current["workout_minutes"] += minutes
        if INTENSITY_SCORES[intensity] > INTENSITY_SCORES[current["workout_intensity"]]:
            current["workout_intensity"] = intensity
            current["workout_intensity_inferred"] = inferred
        else:
            current["workout_intensity_inferred"] = (
                current["workout_intensity_inferred"] and inferred
            )
        current["source_timestamp"] = max(current["source_timestamp"], start_dt.replace(microsecond=0).isoformat())

    return [
        StravaWorkoutDailyPayload(
            date=entry_date,
            workout_minutes=values["workout_minutes"],
            workout_intensity=values["workout_intensity"],
            source_timestamp=values["source_timestamp"],
            workout_intensity_inferred=values["workout_intensity_inferred"],
        )
        for entry_date, values in sorted(grouped.items())
    ]


def load_strava_payloads_from_api(
    access_token: str,
    *,
    lookback_days: int,
) -> list[StravaWorkoutDailyPayload]:
    after = int((datetime.now(UTC) - timedelta(days=lookback_days)).timestamp())
    response = requests.get(
        STRAVA_API_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        params={"after": after, "per_page": 200},
        timeout=20,
    )
    response.raise_for_status()
    return load_strava_payloads_from_json_content(response.json())


def load_strava_payloads_from_json_content(
    activities: list[dict[str, Any]],
) -> list[StravaWorkoutDailyPayload]:
    temp_path = DEFAULT_SYNC_INBOX / "__temp_strava_payloads.json"
    return load_strava_payloads_from_objects(activities)


def load_strava_payloads_from_objects(
    activities: list[dict[str, Any]],
) -> list[StravaWorkoutDailyPayload]:
    if not isinstance(activities, list):
        raise ValueError("Strava activities payload must be a list.")
    grouped: dict[str, dict[str, Any]] = {}
    for activity in activities:
        start_value = activity.get("start_date_local") or activity.get("start_date")
        if not start_value:
            continue
        start_dt = _normalize_strava_activity_timestamp(str(start_value))
        recovery_date = (start_dt.date() + timedelta(days=1)).isoformat()
        minutes = _duration_minutes(activity)
        intensity, inferred = _derive_intensity(activity, minutes)
        current = grouped.setdefault(
            recovery_date,
            {
                "workout_minutes": 0,
                "workout_intensity": "low",
                "workout_intensity_inferred": True,
                "source_timestamp": start_dt.replace(microsecond=0).isoformat(),
            },
        )
        current["workout_minutes"] += minutes
        if INTENSITY_SCORES[intensity] > INTENSITY_SCORES[current["workout_intensity"]]:
            current["workout_intensity"] = intensity
            current["workout_intensity_inferred"] = inferred
        else:
            current["workout_intensity_inferred"] = (
                current["workout_intensity_inferred"] and inferred
            )
        current["source_timestamp"] = max(current["source_timestamp"], start_dt.replace(microsecond=0).isoformat())

    return [
        StravaWorkoutDailyPayload(
            date=entry_date,
            workout_minutes=values["workout_minutes"],
            workout_intensity=values["workout_intensity"],
            source_timestamp=values["source_timestamp"],
            workout_intensity_inferred=values["workout_intensity_inferred"],
        )
        for entry_date, values in sorted(grouped.items())
    ]


def _empty_payload(entry_date: str) -> dict[str, Any]:
    return {
        "entry_date": entry_date,
        "sleep_hours": None,
        "resting_hr": None,
        "workout_minutes": None,
        "workout_intensity": None,
        "sleep_source": "manual",
        "resting_hr_source": "manual",
        "workout_source": "manual",
        "sleep_locked": False,
        "resting_hr_locked": False,
        "workout_locked": False,
        "sleep_last_synced_at": None,
        "resting_hr_last_synced_at": None,
        "workout_last_synced_at": None,
        "sync_run_id": None,
        "workout_intensity_inferred": False,
        "updated_at": now_utc_iso(),
    }


def _record_to_payload(record: DailyRecoveryRecord) -> dict[str, Any]:
    return {
        "entry_date": record.date,
        "sleep_hours": record.sleep_hours,
        "resting_hr": record.resting_hr,
        "workout_minutes": record.workout_minutes,
        "workout_intensity": record.workout_intensity,
        "sleep_source": record.sleep_source,
        "resting_hr_source": record.resting_hr_source,
        "workout_source": record.workout_source,
        "sleep_locked": record.sleep_locked,
        "resting_hr_locked": record.resting_hr_locked,
        "workout_locked": record.workout_locked,
        "sleep_last_synced_at": record.sleep_last_synced_at,
        "resting_hr_last_synced_at": record.resting_hr_last_synced_at,
        "workout_last_synced_at": record.workout_last_synced_at,
        "sync_run_id": record.sync_run_id,
        "workout_intensity_inferred": record.workout_intensity_inferred,
        "updated_at": record.updated_at or now_utc_iso(),
    }


def _merge_apple_payload(
    payload: AppleHealthDailyPayload,
    *,
    sync_run_id: str,
    synced_at: str,
    db_path: Path | str,
) -> None:
    existing = fetch_daily_record(payload.date, db_path)
    record_payload = _record_to_payload(existing) if existing else _empty_payload(payload.date)
    if not record_payload["sleep_locked"] and payload.sleep_hours is not None:
        record_payload["sleep_hours"] = payload.sleep_hours
        record_payload["sleep_source"] = "apple_health"
        record_payload["sleep_last_synced_at"] = payload.source_timestamp or synced_at
    if not record_payload["resting_hr_locked"] and payload.resting_hr is not None:
        record_payload["resting_hr"] = payload.resting_hr
        record_payload["resting_hr_source"] = "apple_health"
        record_payload["resting_hr_last_synced_at"] = payload.source_timestamp or synced_at
    record_payload["sync_run_id"] = sync_run_id
    record_payload["updated_at"] = synced_at
    _upsert_record_dict(record_payload, db_path)


def _merge_strava_payload(
    payload: StravaWorkoutDailyPayload,
    *,
    sync_run_id: str,
    synced_at: str,
    db_path: Path | str,
) -> None:
    existing = fetch_daily_record(payload.date, db_path)
    record_payload = _record_to_payload(existing) if existing else _empty_payload(payload.date)
    if not record_payload["workout_locked"] and payload.workout_minutes is not None:
        record_payload["workout_minutes"] = payload.workout_minutes
        record_payload["workout_intensity"] = payload.workout_intensity
        record_payload["workout_source"] = "strava"
        record_payload["workout_last_synced_at"] = payload.source_timestamp or synced_at
        record_payload["workout_intensity_inferred"] = payload.workout_intensity_inferred
    record_payload["sync_run_id"] = sync_run_id
    record_payload["updated_at"] = synced_at
    _upsert_record_dict(record_payload, db_path)


def _create_sync_run(db_path: Path | str = RECOVERY_DB_PATH) -> str:
    initialize_recovery_db(db_path)
    sync_run_id = str(uuid.uuid4())
    with get_connection(db_path) as connection:
        connection.execute(
            """
            INSERT INTO sync_runs (sync_run_id, started_at, status)
            VALUES (?, ?, 'running')
            """,
            (sync_run_id, now_utc_iso()),
        )
        connection.commit()
    return sync_run_id


def _finish_sync_run(
    sync_run_id: str,
    *,
    status: str,
    apple_health_status: str,
    strava_status: str,
    apple_records_imported: int,
    strava_records_imported: int,
    message: str,
    db_path: Path | str = RECOVERY_DB_PATH,
) -> None:
    with get_connection(db_path) as connection:
        connection.execute(
            """
            UPDATE sync_runs
            SET completed_at = ?,
                status = ?,
                apple_health_status = ?,
                strava_status = ?,
                apple_records_imported = ?,
                strava_records_imported = ?,
                message = ?
            WHERE sync_run_id = ?
            """,
            (
                now_utc_iso(),
                status,
                apple_health_status,
                strava_status,
                apple_records_imported,
                strava_records_imported,
                message,
                sync_run_id,
            ),
        )
        connection.commit()


def fetch_sync_runs(
    db_path: Path | str = RECOVERY_DB_PATH,
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    initialize_recovery_db(db_path)
    with get_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM sync_runs
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def latest_sync_run(db_path: Path | str = RECOVERY_DB_PATH) -> dict[str, Any] | None:
    runs = fetch_sync_runs(db_path, limit=1)
    return runs[0] if runs else None


def _status_from_source_results(apple_status: str, strava_status: str) -> str:
    statuses = {apple_status, strava_status}
    if statuses == {"success"}:
        return "success"
    if "failed" in statuses and "success" in statuses:
        return "partial"
    if statuses == {"missing"}:
        return "skipped"
    if "failed" in statuses:
        return "failed"
    if "success" in statuses:
        return "partial"
    return "skipped"


def run_daily_sync(
    settings: SyncSettings | None = None,
    db_path: Path | str = RECOVERY_DB_PATH,
) -> dict[str, Any]:
    initialize_recovery_db(db_path)
    settings = settings or load_sync_settings()
    sync_run_id = _create_sync_run(db_path)
    synced_at = now_utc_iso()

    apple_status = "missing"
    strava_status = "missing"
    apple_count = 0
    strava_count = 0
    messages: list[str] = []

    try:
        apple_payloads = load_apple_health_payloads(settings.apple_health_csv_path)
        if apple_payloads:
            apple_status = "success"
            for payload in apple_payloads:
                _merge_apple_payload(payload, sync_run_id=sync_run_id, synced_at=synced_at, db_path=db_path)
            apple_count = len(apple_payloads)
        else:
            messages.append("No Apple Health bridge file was found or it was empty.")
    except Exception as exc:
        apple_status = "failed"
        messages.append(f"Apple Health sync failed: {exc}")

    try:
        if settings.strava_api_enabled and settings.strava_access_token:
            strava_payloads = load_strava_payloads_from_objects(
                requests.get(
                    STRAVA_API_URL,
                    headers={"Authorization": f"Bearer {settings.strava_access_token}"},
                    params={
                        "after": int((datetime.now(UTC) - timedelta(days=settings.lookback_days)).timestamp()),
                        "per_page": 200,
                    },
                    timeout=20,
                ).json()
            )
        else:
            strava_payloads = load_strava_payloads_from_json(settings.strava_json_path)

        if strava_payloads:
            strava_status = "success"
            for payload in strava_payloads:
                _merge_strava_payload(payload, sync_run_id=sync_run_id, synced_at=synced_at, db_path=db_path)
            strava_count = len(strava_payloads)
        else:
            messages.append("No Strava bridge data was found.")
    except Exception as exc:
        strava_status = "failed"
        messages.append(f"Strava sync failed: {exc}")

    overall_status = _status_from_source_results(apple_status, strava_status)
    if not messages and overall_status == "success":
        messages.append("Daily sync completed successfully.")

    _finish_sync_run(
        sync_run_id,
        status=overall_status,
        apple_health_status=apple_status,
        strava_status=strava_status,
        apple_records_imported=apple_count,
        strava_records_imported=strava_count,
        message=" ".join(messages),
        db_path=db_path,
    )
    latest = latest_sync_run(db_path) or {}
    return latest


def maybe_run_auto_sync(
    settings: SyncSettings | None = None,
    db_path: Path | str = RECOVERY_DB_PATH,
) -> dict[str, Any] | None:
    settings = settings or load_sync_settings()
    if not settings.auto_sync_enabled:
        return None

    latest = latest_sync_run(db_path)
    today_iso = date.today().isoformat()
    if latest and latest.get("started_at", "").startswith(today_iso):
        return latest

    apple_exists = Path(settings.apple_health_csv_path).exists()
    strava_exists = Path(settings.strava_json_path).exists()
    if not apple_exists and not strava_exists and not (
        settings.strava_api_enabled and settings.strava_access_token
    ):
        return latest
    return run_daily_sync(settings=settings, db_path=db_path)
