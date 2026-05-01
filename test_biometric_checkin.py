from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from biometric_checkin import (
    SystemConfig,
    UserProfile,
    enroll_user,
    fetch_metrics,
    initialize_biometric_db,
    list_checkin_events,
    list_users,
    load_system_config,
    record_checkin,
    recognize_frame,
    save_system_config,
    set_user_status,
)


def make_pattern_image(seed: int, accent: int) -> bytes:
    size = 96
    base = np.zeros((size, size, 3), dtype=np.uint8)
    grid_x, grid_y = np.meshgrid(np.arange(size), np.arange(size))
    base[..., 0] = (grid_x * (seed + 3) + 35) % 255
    base[..., 1] = (grid_y * (seed + 5) + 70) % 255
    base[..., 2] = ((grid_x + grid_y) * (seed + 7) + 90) % 255
    start = 24 + accent
    end = 72 + accent
    base[start:end, 30:66, :] = [220, 210, 200]
    base[36 + accent : 42 + accent, 38:46, :] = 30
    base[36 + accent : 42 + accent, 52:60, :] = 30
    base[56 + accent : 62 + accent, 40:58, :] = 45

    image = Image.fromarray(base, mode="RGB")
    from io import BytesIO

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class BiometricCheckInTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)
        self.db_path = self.temp_path / "biometric.db"
        self.image_dir = self.temp_path / "images"
        initialize_biometric_db(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_user_can_be_enrolled_from_multiple_images(self) -> None:
        result = enroll_user(
            UserProfile(
                full_name="Avery Carter",
                student_identifier="S1001",
                consent_timestamp="2026-04-05T18:00:00+00:00",
            ),
            [make_pattern_image(4, 0), make_pattern_image(4, 2)],
            self.db_path,
            self.image_dir,
        )

        self.assertEqual(result["accepted_sample_count"], 2)
        self.assertEqual(len(list_users(self.db_path)), 1)

    def test_duplicate_user_identifier_is_rejected(self) -> None:
        enroll_user(
            UserProfile(
                full_name="Avery Carter",
                student_identifier="S1001",
                consent_timestamp="2026-04-05T18:00:00+00:00",
            ),
            [make_pattern_image(4, 0)],
            self.db_path,
            self.image_dir,
        )

        with self.assertRaisesRegex(ValueError, "already exists"):
            enroll_user(
                UserProfile(
                    full_name="Jordan Lee",
                    student_identifier="S1001",
                    consent_timestamp="2026-04-05T18:10:00+00:00",
                ),
                [make_pattern_image(9, 1)],
                self.db_path,
                self.image_dir,
            )

    def test_low_quality_images_fail_cleanly(self) -> None:
        blank = Image.new("RGB", (96, 96), color=(120, 120, 120))
        from io import BytesIO

        buffer = BytesIO()
        blank.save(buffer, format="PNG")
        with self.assertRaisesRegex(ValueError, "quality threshold"):
            enroll_user(
                UserProfile(
                    full_name="Avery Carter",
                    student_identifier="S1001",
                    consent_timestamp="2026-04-05T18:00:00+00:00",
                ),
                [buffer.getvalue()],
                self.db_path,
                self.image_dir,
            )

    def test_enrolled_user_matches_and_unknown_face_is_rejected(self) -> None:
        enroll_user(
            UserProfile(
                full_name="Avery Carter",
                student_identifier="S1001",
                consent_timestamp="2026-04-05T18:00:00+00:00",
            ),
            [make_pattern_image(4, 0), make_pattern_image(4, 1)],
            self.db_path,
            self.image_dir,
        )
        save_system_config(
            SystemConfig(match_threshold=0.9, duplicate_checkin_cooldown_seconds=45, active_camera_name="kiosk"),
            self.db_path,
        )

        match_result = recognize_frame(make_pattern_image(4, 2), self.db_path)
        no_match_result = recognize_frame(make_pattern_image(12, 0), self.db_path)

        self.assertEqual(match_result["result"], "match")
        self.assertEqual(match_result["matched_user"].full_name, "Avery Carter")
        self.assertEqual(no_match_result["result"], "no_match")

    def test_duplicate_checkins_are_suppressed_inside_cooldown(self) -> None:
        enroll_user(
            UserProfile(
                full_name="Avery Carter",
                student_identifier="S1001",
                consent_timestamp="2026-04-05T18:00:00+00:00",
            ),
            [make_pattern_image(4, 0)],
            self.db_path,
            self.image_dir,
        )
        save_system_config(
            SystemConfig(match_threshold=0.9, duplicate_checkin_cooldown_seconds=120, active_camera_name="kiosk"),
            self.db_path,
        )

        first = record_checkin(recognize_frame(make_pattern_image(4, 0), self.db_path), self.db_path)
        second = record_checkin(recognize_frame(make_pattern_image(4, 0), self.db_path), self.db_path)

        self.assertFalse(first.suppress_duplicate)
        self.assertTrue(second.suppress_duplicate)

    def test_metrics_reflect_trial_activity(self) -> None:
        enroll_user(
            UserProfile(
                full_name="Avery Carter",
                student_identifier="S1001",
                consent_timestamp="2026-04-05T18:00:00+00:00",
            ),
            [make_pattern_image(4, 0)],
            self.db_path,
            self.image_dir,
        )
        save_system_config(
            SystemConfig(match_threshold=0.9, duplicate_checkin_cooldown_seconds=30, active_camera_name="kiosk"),
            self.db_path,
        )

        record_checkin(recognize_frame(make_pattern_image(4, 1), self.db_path), self.db_path)
        record_checkin(recognize_frame(make_pattern_image(12, 0), self.db_path), self.db_path)
        metrics = fetch_metrics(30, self.db_path)

        self.assertEqual(metrics["total_users"], 1)
        self.assertEqual(metrics["total_events"], 2)
        self.assertEqual(metrics["matched_events"], 1)
        self.assertEqual(metrics["no_match_events"], 1)
        self.assertGreaterEqual(metrics["median_latency_ms"], 0.0)

    def test_disabling_user_prevents_future_matches(self) -> None:
        result = enroll_user(
            UserProfile(
                full_name="Avery Carter",
                student_identifier="S1001",
                consent_timestamp="2026-04-05T18:00:00+00:00",
            ),
            [make_pattern_image(4, 0)],
            self.db_path,
            self.image_dir,
        )
        set_user_status(result["user"].id, "disabled", self.db_path)

        recognition_result = recognize_frame(make_pattern_image(4, 0), self.db_path)

        self.assertEqual(recognition_result["result"], "no_match")

    def test_system_config_round_trip_and_event_listing(self) -> None:
        save_system_config(
            SystemConfig(match_threshold=0.88, duplicate_checkin_cooldown_seconds=60, active_camera_name="north-entry"),
            self.db_path,
        )
        config = load_system_config(self.db_path)

        self.assertEqual(config.active_camera_name, "north-entry")
        self.assertEqual(config.duplicate_checkin_cooldown_seconds, 60)
        self.assertEqual(list_checkin_events(5, self.db_path), [])


if __name__ == "__main__":
    unittest.main()
