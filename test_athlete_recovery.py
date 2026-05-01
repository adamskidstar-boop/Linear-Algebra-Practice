from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from athlete_recovery import (
    AppleHealthDailyPayload,
    build_factor_rankings,
    build_recovery_report,
    compute_recent_baseline_metrics,
    DailyRecoveryRecord,
    StravaWorkoutDailyPayload,
    SyncSettings,
    build_grouped_summaries,
    fetch_daily_record,
    fetch_daily_records,
    fetch_sync_runs,
    generate_insight_cards,
    initialize_recovery_db,
    load_apple_health_payloads,
    load_strava_payloads_from_json,
    records_to_frame,
    run_daily_sync,
    save_sync_settings,
    summarize_best_zones,
    upsert_daily_record,
)


class AthleteRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.db_path = self.temp_path / "recovery.db"
        self.settings_path = self.temp_path / "settings.json"
        initialize_recovery_db(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_apple_csv(self) -> Path:
        path = self.temp_path / "apple_health_daily.csv"
        path.write_text(
            "date,sleep_hours,resting_hr,source_timestamp\n"
            "2026-04-05,8.0,48,2026-04-05T06:00:00-04:00\n"
            "2026-04-06,7.5,50,2026-04-06T06:10:00-04:00\n",
            encoding="utf-8",
        )
        return path

    def _write_strava_json(self) -> Path:
        path = self.temp_path / "strava_activities.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "start_date_local": "2026-04-04T15:45:00-04:00",
                        "moving_time": 3600,
                        "average_heartrate": 148,
                    },
                    {
                        "start_date_local": "2026-04-05T14:20:00-04:00",
                        "moving_time": 2700,
                        "suffer_score": 32,
                    },
                ]
            ),
            encoding="utf-8",
        )
        return path

    def test_upsert_daily_record_updates_existing_date(self) -> None:
        upsert_daily_record(
            DailyRecoveryRecord(
                date="2026-04-01",
                sleep_hours=7.0,
                resting_hr=52,
                workout_minutes=45,
                workout_intensity="moderate",
            ),
            self.db_path,
        )
        upsert_daily_record(
            DailyRecoveryRecord(
                date="2026-04-01",
                sleep_hours=8.5,
                resting_hr=49,
                workout_minutes=30,
                workout_intensity="low",
            ),
            self.db_path,
        )

        record = fetch_daily_record("2026-04-01", self.db_path)

        self.assertIsNotNone(record)
        self.assertEqual(record.sleep_hours, 8.5)
        self.assertEqual(record.resting_hr, 49)
        self.assertEqual(record.workout_intensity, "low")
        self.assertTrue(record.sleep_locked)

    def test_records_persist_and_sort_by_date(self) -> None:
        upsert_daily_record(
            DailyRecoveryRecord("2026-04-03", 7.5, 51, 70, "high"),
            self.db_path,
        )
        upsert_daily_record(
            DailyRecoveryRecord("2026-04-01", 8.0, 48, 40, "low"),
            self.db_path,
        )

        records = fetch_daily_records(self.db_path)

        self.assertEqual([record.date for record in records], ["2026-04-01", "2026-04-03"])

    def test_grouped_summaries_include_expected_buckets(self) -> None:
        records = [
            DailyRecoveryRecord("2026-04-01", 5.5, 56, 20, "low"),
            DailyRecoveryRecord("2026-04-02", 6.5, 53, 45, "moderate"),
            DailyRecoveryRecord("2026-04-03", 7.5, 50, 75, "high"),
            DailyRecoveryRecord("2026-04-04", 8.5, 48, 95, "low"),
        ]
        frame = records_to_frame(records)

        summaries = build_grouped_summaries(frame)

        self.assertEqual(set(summaries["sleep"]["sleep_bucket"]), {"<6h", "6-7h", "7-8h", "8h+"})
        self.assertEqual(
            set(summaries["minutes"]["minutes_bucket"]),
            {"<30 min", "30-59 min", "60-89 min", "90+ min"},
        )
        self.assertEqual(
            set(str(item) for item in summaries["intensity"]["workout_intensity"]),
            {"low", "moderate", "high"},
        )

    def test_generate_insight_cards_waits_for_enough_data(self) -> None:
        frame = records_to_frame(
            [
                DailyRecoveryRecord("2026-04-01", 7.0, 55, 30, "low"),
                DailyRecoveryRecord("2026-04-02", 7.5, 54, 35, "moderate"),
            ]
        )

        insights = generate_insight_cards(frame)

        self.assertEqual(len(insights), 1)
        self.assertIn("at least 7 days", insights[0])

    def test_generate_insight_cards_use_association_language(self) -> None:
        records = [
            DailyRecoveryRecord("2026-04-01", 6.0, 58, 25, "high"),
            DailyRecoveryRecord("2026-04-02", 6.5, 56, 30, "high"),
            DailyRecoveryRecord("2026-04-03", 7.0, 54, 35, "moderate"),
            DailyRecoveryRecord("2026-04-04", 7.5, 52, 40, "moderate"),
            DailyRecoveryRecord("2026-04-05", 8.0, 50, 45, "low"),
            DailyRecoveryRecord("2026-04-06", 8.5, 48, 50, "low"),
            DailyRecoveryRecord("2026-04-07", 9.0, 47, 55, "low"),
        ]

        insights = generate_insight_cards(records_to_frame(records))

        self.assertTrue(any("associated with" in insight for insight in insights))
        self.assertFalse(any("causes" in insight for insight in insights))

    def test_apple_health_csv_loader_reads_daily_payloads(self) -> None:
        csv_path = self._write_apple_csv()

        payloads = load_apple_health_payloads(csv_path)

        self.assertEqual(
            payloads,
            [
                AppleHealthDailyPayload("2026-04-05", 8.0, 48, "2026-04-05T06:00:00-04:00"),
                AppleHealthDailyPayload("2026-04-06", 7.5, 50, "2026-04-06T06:10:00-04:00"),
            ],
        )

    def test_strava_json_loader_rolls_workout_into_following_day(self) -> None:
        json_path = self._write_strava_json()

        payloads = load_strava_payloads_from_json(json_path)

        self.assertEqual(
            payloads,
            [
                StravaWorkoutDailyPayload(
                    "2026-04-05",
                    60,
                    "moderate",
                    "2026-04-04T15:45:00-04:00",
                    False,
                ),
                StravaWorkoutDailyPayload(
                    "2026-04-06",
                    45,
                    "low",
                    "2026-04-05T14:20:00-04:00",
                    False,
                ),
            ],
        )

    def test_run_daily_sync_imports_both_sources_and_tracks_status(self) -> None:
        apple_path = self._write_apple_csv()
        strava_path = self._write_strava_json()
        settings = SyncSettings(
            apple_health_csv_path=str(apple_path),
            strava_json_path=str(strava_path),
            auto_sync_enabled=False,
        )

        result = run_daily_sync(settings, self.db_path)

        self.assertEqual(result["status"], "success")
        record = fetch_daily_record("2026-04-05", self.db_path)
        self.assertEqual(record.sleep_hours, 8.0)
        self.assertEqual(record.resting_hr, 48)
        self.assertEqual(record.workout_minutes, 60)
        self.assertEqual(record.workout_source, "strava")
        self.assertEqual(record.sleep_source, "apple_health")

        runs = fetch_sync_runs(self.db_path)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["apple_records_imported"], 2)
        self.assertEqual(runs[0]["strava_records_imported"], 2)

    def test_repeated_sync_is_idempotent(self) -> None:
        apple_path = self._write_apple_csv()
        strava_path = self._write_strava_json()
        settings = SyncSettings(
            apple_health_csv_path=str(apple_path),
            strava_json_path=str(strava_path),
            auto_sync_enabled=False,
        )

        run_daily_sync(settings, self.db_path)
        run_daily_sync(settings, self.db_path)

        records = fetch_daily_records(self.db_path)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].date, "2026-04-05")
        self.assertEqual(records[1].date, "2026-04-06")

    def test_manual_override_survives_future_sync(self) -> None:
        upsert_daily_record(
            DailyRecoveryRecord(
                date="2026-04-05",
                sleep_hours=9.0,
                resting_hr=44,
                workout_minutes=25,
                workout_intensity="low",
                sleep_locked=True,
                resting_hr_locked=True,
                workout_locked=True,
            ),
            self.db_path,
        )
        apple_path = self._write_apple_csv()
        strava_path = self._write_strava_json()
        settings = SyncSettings(
            apple_health_csv_path=str(apple_path),
            strava_json_path=str(strava_path),
            auto_sync_enabled=False,
        )

        run_daily_sync(settings, self.db_path)

        record = fetch_daily_record("2026-04-05", self.db_path)
        self.assertEqual(record.sleep_hours, 9.0)
        self.assertEqual(record.resting_hr, 44)
        self.assertEqual(record.workout_minutes, 25)

    def test_partial_failure_is_recorded_without_breaking_sync_runs(self) -> None:
        apple_path = self._write_apple_csv()
        settings = SyncSettings(
            apple_health_csv_path=str(apple_path),
            strava_json_path=str(self.temp_path / "missing.json"),
            auto_sync_enabled=False,
        )

        result = run_daily_sync(settings, self.db_path)

        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["apple_health_status"], "success")
        self.assertEqual(result["strava_status"], "missing")

    def test_factor_rankings_prioritize_stronger_relationships(self) -> None:
        records = [
            DailyRecoveryRecord("2026-04-01", 6.0, 59, 30, "high"),
            DailyRecoveryRecord("2026-04-02", 6.5, 57, 35, "high"),
            DailyRecoveryRecord("2026-04-03", 7.0, 55, 40, "moderate"),
            DailyRecoveryRecord("2026-04-04", 7.5, 53, 42, "moderate"),
            DailyRecoveryRecord("2026-04-05", 8.0, 51, 43, "low"),
            DailyRecoveryRecord("2026-04-06", 8.5, 49, 44, "low"),
            DailyRecoveryRecord("2026-04-07", 9.0, 47, 45, "low"),
        ]

        rankings = build_factor_rankings(records_to_frame(records))

        self.assertGreaterEqual(len(rankings), 2)
        self.assertEqual(rankings[0]["factor"], "Sleep")
        self.assertIn("associated with lower resting heart rate", rankings[0]["explanation"])

    def test_recent_baseline_metrics_compare_recent_week_to_history(self) -> None:
        records = [
            DailyRecoveryRecord("2026-04-01", 7.0, 56, 50, "moderate"),
            DailyRecoveryRecord("2026-04-02", 7.2, 55, 48, "moderate"),
            DailyRecoveryRecord("2026-04-03", 7.4, 54, 46, "moderate"),
            DailyRecoveryRecord("2026-04-04", 7.6, 53, 44, "moderate"),
            DailyRecoveryRecord("2026-04-05", 7.8, 52, 42, "low"),
            DailyRecoveryRecord("2026-04-06", 8.0, 51, 40, "low"),
            DailyRecoveryRecord("2026-04-07", 8.2, 50, 38, "low"),
            DailyRecoveryRecord("2026-04-08", 8.4, 49, 36, "low"),
        ]

        metrics = compute_recent_baseline_metrics(records_to_frame(records))

        self.assertEqual(len(metrics), 4)
        self.assertEqual(metrics[0]["label"], "Recent Resting HR")
        self.assertIn("vs baseline", metrics[0]["comparison"])

    def test_best_zones_return_supporting_ranges(self) -> None:
        records = [
            DailyRecoveryRecord("2026-04-01", 6.0, 58, 20, "high"),
            DailyRecoveryRecord("2026-04-02", 6.2, 57, 22, "high"),
            DailyRecoveryRecord("2026-04-03", 8.1, 49, 45, "moderate"),
            DailyRecoveryRecord("2026-04-04", 8.3, 48, 50, "moderate"),
            DailyRecoveryRecord("2026-04-05", 8.4, 47, 48, "low"),
            DailyRecoveryRecord("2026-04-06", 8.5, 46, 46, "low"),
        ]

        zones = summarize_best_zones(records_to_frame(records))

        self.assertEqual(len(zones), 3)
        self.assertEqual(zones[0]["label"], "Sleep")
        self.assertIn("lowest average resting heart rate", zones[0]["description"])

    def test_recovery_report_softens_language_for_small_datasets(self) -> None:
        records = [
            DailyRecoveryRecord("2026-04-01", 7.0, 55, 30, "low"),
            DailyRecoveryRecord("2026-04-02", 7.5, 54, 35, "moderate"),
            DailyRecoveryRecord("2026-04-03", 8.0, 53, 40, "moderate"),
        ]

        report = build_recovery_report(records_to_frame(records))

        self.assertEqual(report["headline"], "Your report is warming up.")
        self.assertIn("at least 7", report["data_strength"])


if __name__ == "__main__":
    unittest.main()
