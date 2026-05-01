from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from biometric_checkin import (
    BIOMETRIC_DB_PATH,
    ENROLLMENT_IMAGE_DIR,
    SystemConfig,
    UserProfile,
    enroll_user,
    fetch_metrics,
    initialize_biometric_db,
    list_checkin_events,
    list_enrollment_samples,
    list_users,
    load_system_config,
    record_checkin,
    recognize_frame,
    save_system_config,
    set_user_status,
)


APP_CSS = """
<style>
    .stApp {
        background:
            radial-gradient(circle at 0% 0%, rgba(23, 92, 165, 0.14), transparent 22%),
            radial-gradient(circle at 100% 0%, rgba(31, 138, 112, 0.14), transparent 25%),
            linear-gradient(180deg, #eef4f7 0%, #f8fbfc 100%);
        color: #18324a;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f2740 0%, #163756 100%);
    }
    [data-testid="stSidebar"] * {
        color: #f7fbff;
    }
    .hero-card, .surface-card, .status-card {
        border-radius: 22px;
        border: 1px solid rgba(20, 51, 74, 0.09);
        background: rgba(255, 255, 255, 0.92);
        box-shadow: 0 18px 40px rgba(18, 42, 60, 0.08);
    }
    .hero-card {
        padding: 1.5rem;
        margin-bottom: 1rem;
        background: linear-gradient(135deg, rgba(17, 52, 82, 0.97), rgba(24, 96, 126, 0.94));
        color: #f6fbff;
    }
    .hero-card h1, .hero-card p {
        color: #f6fbff;
        margin: 0;
    }
    .hero-eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-size: 0.72rem;
        opacity: 0.78;
        margin-bottom: 0.65rem;
    }
    .surface-card {
        padding: 1.1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .status-card {
        padding: 0.95rem 1rem;
        margin-bottom: 0.8rem;
    }
    .metric-label {
        color: #4a6379;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 0.74rem;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        color: #0f2940;
        font-size: 1.85rem;
        font-weight: 700;
    }
</style>
"""


def main() -> None:
    st.set_page_config(
        page_title="Biometric Gym Check-In Prototype",
        page_icon="🎯",
        layout="wide",
    )
    initialize_biometric_db(BIOMETRIC_DB_PATH)
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">Controlled Demo Prototype</div>
            <h1>Biometric Gym Check-In Prototype</h1>
            <p>Resume-grade facial recognition kiosk and admin console for invited test users.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    view = st.sidebar.radio(
        "View",
        options=["Kiosk", "Admin Dashboard", "Enrollment", "Users", "System Settings", "Project Notes"],
        index=0,
    )
    st.sidebar.caption(f"Local database: `{BIOMETRIC_DB_PATH}`")
    st.sidebar.caption(f"Enrollment captures: `{ENROLLMENT_IMAGE_DIR}`")

    if view == "Kiosk":
        render_kiosk()
    elif view == "Admin Dashboard":
        render_dashboard()
    elif view == "Enrollment":
        render_enrollment()
    elif view == "Users":
        render_users()
    elif view == "System Settings":
        render_system_settings()
    else:
        render_notes()


def render_kiosk() -> None:
    st.subheader("Kiosk Check-In")
    st.write("Capture a live frame, score it against enrolled users, and log the attempt immediately.")

    camera_id = st.text_input("Camera name", value=load_system_config(BIOMETRIC_DB_PATH).active_camera_name)
    frame = st.camera_input("Capture check-in frame")
    if frame is None:
        st.info("Waiting for a kiosk capture.")
        return

    if st.button("Run recognition", type="primary", use_container_width=True):
        result = recognize_frame(frame.getvalue(), BIOMETRIC_DB_PATH, camera_id=camera_id)
        event = record_checkin(result, BIOMETRIC_DB_PATH)
        render_recognition_result(result, event)


def render_recognition_result(result: dict[str, Any], event) -> None:
    matched_user = result["matched_user"]
    if matched_user is not None and result["result"] == "match":
        if event.suppress_duplicate:
            st.warning(
                f"{matched_user.full_name} matched at {result['confidence_score']:.3f}, "
                "but the check-in was flagged as a duplicate inside the cooldown window."
            )
        else:
            st.success(
                f"Access granted to {matched_user.full_name} at confidence {result['confidence_score']:.3f}."
            )
    else:
        st.error(
            f"No enrolled user matched this frame. Confidence peaked at {result['confidence_score']:.3f}."
        )

    metric_columns = st.columns(4)
    metric_columns[0].metric("Result", result["result"])
    metric_columns[1].metric("Confidence", f"{result['confidence_score']:.3f}")
    metric_columns[2].metric("Quality", f"{result['quality_score']:.3f}")
    metric_columns[3].metric("Latency", f"{result['latency_ms']:.1f} ms")
    st.caption("Recognition engine: pixelprint-fallback in this workspace. Swap in stronger CV libraries later.")


def render_dashboard() -> None:
    st.subheader("Admin Dashboard")
    metrics = fetch_metrics(14, BIOMETRIC_DB_PATH)

    top = st.columns(4)
    top[0].metric("Active users", metrics["active_users"])
    top[1].metric("Enrollment samples", metrics["total_samples"])
    top[2].metric("Median latency", f"{metrics['median_latency_ms']:.1f} ms")
    top[3].metric("Match rate", f"{metrics['success_rate'] * 100:.1f}%")

    second = st.columns(4)
    second[0].metric("Total events", metrics["total_events"])
    second[1].metric("Unique successes", metrics["successful_unique_checkins"])
    second[2].metric("No matches", metrics["no_match_events"])
    second[3].metric("Duplicates suppressed", metrics["duplicate_suppression_count"])

    events = list_checkin_events(50, BIOMETRIC_DB_PATH)
    if events:
        frame = pd.DataFrame(
            [
                {
                    "timestamp": event.timestamp,
                    "name": event.matched_user_name or "Unknown",
                    "result": event.result,
                    "confidence": round(event.confidence_score, 4),
                    "latency_ms": round(event.latency_ms, 2),
                    "duplicate": event.suppress_duplicate,
                    "camera": event.camera_id,
                }
                for event in events
            ]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
    else:
        st.info("No check-in events yet.")


def render_enrollment() -> None:
    st.subheader("User Enrollment")
    st.write("Enroll invited test users with a name, student identifier, consent confirmation, and multiple captures.")

    with st.form("enrollment_form"):
        full_name = st.text_input("Full name")
        student_identifier = st.text_input("Student identifier")
        consent = st.checkbox("I confirmed the user consented to prototype biometric enrollment.")
        submitted = st.form_submit_button("Create user profile")

    if submitted:
        if not full_name.strip() or not student_identifier.strip():
            st.error("Name and student identifier are required.")
        elif not consent:
            st.error("Consent confirmation is required.")
        else:
            st.session_state["pending_enrollment_profile"] = {
                "full_name": full_name.strip(),
                "student_identifier": student_identifier.strip(),
                "consent_timestamp": datetime.now(UTC).replace(microsecond=0).isoformat(),
            }
            st.success("Profile saved. Add at least one camera capture or uploaded image below, then finish enrollment.")

    profile = st.session_state.get("pending_enrollment_profile")
    if not profile:
        st.info("Create a profile first, then capture enrollment samples.")
        return

    st.markdown(
        f"""
        <div class="surface-card">
            <strong>Pending user:</strong> {profile['full_name']} ({profile['student_identifier']})
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Upload optional enrollment images",
        accept_multiple_files=True,
        type=["png", "jpg", "jpeg"],
    )
    camera_capture = st.camera_input("Capture a live enrollment image")

    captured_frames: list[bytes] = []
    if uploaded_files:
        captured_frames.extend(file.read() for file in uploaded_files)
    if camera_capture is not None:
        captured_frames.append(camera_capture.getvalue())

    st.caption("Tip: enroll with 2-4 clear captures from slightly different angles for more reliable matching.")

    if st.button("Finalize enrollment", type="primary", use_container_width=True):
        if not captured_frames:
            st.error("Add at least one enrollment image before finalizing.")
            return
        try:
            result = enroll_user(
                UserProfile(**profile),
                captured_frames,
                BIOMETRIC_DB_PATH,
                ENROLLMENT_IMAGE_DIR,
            )
        except ValueError as exc:
            st.error(str(exc))
            return

        st.success(
            f"Enrolled {result['user'].full_name} with {result['accepted_sample_count']} accepted sample(s)."
        )
        st.write(
            {
                "average_quality_score": result["average_quality_score"],
                "rejected_samples": result["rejected_sample_count"],
                "engine": result["engine"],
            }
        )
        st.session_state.pop("pending_enrollment_profile", None)


def render_users() -> None:
    st.subheader("Users")
    users = list_users(BIOMETRIC_DB_PATH)
    if not users:
        st.info("No users enrolled yet.")
        return

    rows = []
    for user in users:
        sample_count = len(list_enrollment_samples(user.id, BIOMETRIC_DB_PATH))
        rows.append(
            {
                "id": user.id,
                "name": user.full_name,
                "student_identifier": user.student_identifier,
                "status": user.status,
                "consent_timestamp": user.consent_timestamp,
                "samples": sample_count,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    selected_user_id = st.selectbox(
        "Select user to change status",
        options=[user.id for user in users],
        format_func=lambda user_id: next(user.full_name for user in users if user.id == user_id),
    )
    new_status = st.radio("Status", options=["active", "disabled"], horizontal=True)
    if st.button("Update user status", use_container_width=True):
        set_user_status(selected_user_id, new_status, BIOMETRIC_DB_PATH)
        st.success("User status updated.")


def render_system_settings() -> None:
    st.subheader("System Settings")
    config = load_system_config(BIOMETRIC_DB_PATH)

    with st.form("system_settings_form"):
        match_threshold = st.slider(
            "Match threshold",
            min_value=0.5,
            max_value=0.999,
            value=float(config.match_threshold),
            step=0.001,
        )
        duplicate_cooldown = st.slider(
            "Duplicate check-in cooldown (seconds)",
            min_value=5,
            max_value=180,
            value=int(config.duplicate_checkin_cooldown_seconds),
            step=5,
        )
        camera_name = st.text_input("Active camera name", value=config.active_camera_name)
        submitted = st.form_submit_button("Save system settings")

    if submitted:
        save_system_config(
            SystemConfig(
                match_threshold=float(match_threshold),
                duplicate_checkin_cooldown_seconds=int(duplicate_cooldown),
                active_camera_name=camera_name.strip() or config.active_camera_name,
            ),
            BIOMETRIC_DB_PATH,
        )
        st.success("System settings updated.")


def render_notes() -> None:
    st.subheader("Project Notes")
    st.markdown(
        """
        - This is a controlled prototype for invited test users, not a production campus access system.
        - The current workspace implementation uses a fallback image-embedding engine built with `numpy` and `Pillow`.
        - No liveness detection is included in v1.
        - Authentication is face-only in v1 by design, and that limitation should be called out in presentations.
        - Raw enrollment captures are stored locally for debugging and demo review.
        """
    )
    st.caption(
        f"Use `streamlit run {Path(__file__).name}` to launch the biometric app locally."
    )


if __name__ == "__main__":
    main()
