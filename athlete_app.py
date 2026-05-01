from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from athlete_recovery import (
    DEFAULT_APPLE_HEALTH_CSV,
    DEFAULT_STRAVA_JSON,
    DailyRecoveryRecord,
    RECOVERY_DB_PATH,
    SyncSettings,
    build_factor_rankings,
    build_grouped_summaries,
    build_recovery_report,
    compute_recent_baseline_metrics,
    fetch_daily_records,
    fetch_sync_runs,
    generate_insight_cards,
    initialize_recovery_db,
    latest_summary_metrics,
    latest_sync_run,
    load_sync_settings,
    maybe_run_auto_sync,
    records_to_frame,
    run_daily_sync,
    save_sync_settings,
    summarize_best_zones,
    upsert_daily_record,
)


APP_CSS = """
<style>
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(52, 152, 219, 0.18), transparent 28%),
            radial-gradient(circle at top right, rgba(241, 196, 15, 0.18), transparent 24%),
            linear-gradient(180deg, #f4f7fb 0%, #eef4f6 100%);
        color: #16324f;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #12314a 0%, #0b2235 100%);
    }
    [data-testid="stSidebar"] * {
        color: #f6fbff;
    }
    .hero-card, .section-card, .metric-card, .insight-card, .zone-card {
        border-radius: 22px;
        border: 1px solid rgba(18, 49, 74, 0.10);
        background: rgba(255, 255, 255, 0.90);
        box-shadow: 0 18px 40px rgba(17, 38, 58, 0.08);
    }
    .hero-card {
        padding: 1.5rem 1.6rem;
        margin-bottom: 1rem;
        background: linear-gradient(135deg, rgba(16, 60, 92, 0.96), rgba(34, 98, 143, 0.92));
        color: #f7fbff;
    }
    .hero-card h2, .hero-card p {
        color: #f7fbff;
        margin: 0;
    }
    .hero-card .eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-size: 0.72rem;
        opacity: 0.72;
        margin-bottom: 0.6rem;
    }
    .section-card {
        padding: 1.15rem 1.2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        padding: 1rem 1.1rem;
        min-height: 132px;
    }
    .metric-label {
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #4d6881;
        font-size: 0.74rem;
        margin-bottom: 0.45rem;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #102b45;
        margin-bottom: 0.3rem;
    }
    .metric-comparison {
        color: #516a82;
        font-size: 0.92rem;
        line-height: 1.45;
    }
    .rank-label {
        display: inline-block;
        border-radius: 999px;
        background: rgba(18, 49, 74, 0.08);
        color: #12314a;
        padding: 0.18rem 0.6rem;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin-bottom: 0.55rem;
    }
    .insight-card {
        padding: 1rem 1.1rem;
        margin-bottom: 0.8rem;
    }
    .insight-card h4 {
        margin: 0 0 0.3rem 0;
        color: #102b45;
    }
    .insight-card p {
        margin: 0.15rem 0;
        color: #445d73;
    }
    .zone-card {
        padding: 0.95rem 1rem;
        margin-bottom: 0.7rem;
    }
    .small-note {
        color: #587087;
        font-size: 0.9rem;
    }
</style>
"""


def render_sidebar() -> str:
    st.sidebar.title("Athlete Recovery Tracker")
    st.sidebar.caption(f"Data is stored locally in `{RECOVERY_DB_PATH}` on this laptop.")
    return st.sidebar.radio(
        "View",
        options=["Recovery Report", "Insights", "Daily Entry", "History", "Sync Status", "Data Sources"],
        index=0,
    )


def render_empty_state() -> None:
    st.info(
        "Start by syncing or adding a few daily entries. Once you have data, the app will show trends, factor rankings, and recovery takeaways."
    )


def _run_auto_sync_once_per_session() -> None:
    if st.session_state.get("athlete_auto_sync_checked"):
        return
    maybe_run_auto_sync()
    st.session_state["athlete_auto_sync_checked"] = True


def render_daily_entry_view() -> None:
    st.subheader("Daily Entry")
    st.write(
        "Use this as a manual override or fallback. Manual entries lock that day so future imports will not overwrite your values."
    )

    existing_records = {record.date: record for record in fetch_daily_records()}
    selected_date = st.date_input("Recovery day", value=date.today(), max_value=date.today())
    existing_record = existing_records.get(selected_date.isoformat())

    with st.form("daily_recovery_entry_form"):
        sleep_hours = st.number_input(
            "Last night's sleep hours",
            min_value=0.0,
            max_value=24.0,
            value=float(existing_record.sleep_hours) if existing_record and existing_record.sleep_hours is not None else 8.0,
            step=0.25,
        )
        resting_hr = st.number_input(
            "This morning's resting heart rate",
            min_value=20,
            max_value=150,
            value=int(existing_record.resting_hr) if existing_record and existing_record.resting_hr is not None else 55,
            step=1,
        )
        workout_minutes = st.number_input(
            "Yesterday's workout minutes",
            min_value=0,
            max_value=600,
            value=(
                int(existing_record.workout_minutes)
                if existing_record and existing_record.workout_minutes is not None
                else 60
            ),
            step=5,
        )
        default_intensity = (
            existing_record.workout_intensity
            if existing_record and existing_record.workout_intensity is not None
            else "moderate"
        )
        workout_intensity = st.selectbox(
            "Yesterday's workout intensity",
            options=["low", "moderate", "high"],
            index=["low", "moderate", "high"].index(default_intensity),
        )
        submitted = st.form_submit_button("Save manual override", use_container_width=True)

    if submitted:
        upsert_daily_record(
            DailyRecoveryRecord(
                date=selected_date.isoformat(),
                sleep_hours=float(sleep_hours),
                resting_hr=int(resting_hr),
                workout_minutes=int(workout_minutes),
                workout_intensity=workout_intensity,
                sleep_source="manual",
                resting_hr_source="manual",
                workout_source="manual",
                sleep_locked=True,
                resting_hr_locked=True,
                workout_locked=True,
            )
        )
        st.success(f"Saved manual override for {selected_date.isoformat()}.")
        st.session_state["athlete_auto_sync_checked"] = False
        st.rerun()

    if existing_record:
        st.caption(
            "This date already exists. Saving here updates the row and preserves it as a manual override."
        )


def render_history_view(frame: pd.DataFrame) -> None:
    st.subheader("History")
    if frame.empty:
        render_empty_state()
        return

    sort_order = st.radio(
        "Sort order",
        options=["Newest first", "Oldest first"],
        horizontal=True,
    )
    history_frame = frame.copy()
    history_frame["date"] = history_frame["date"].dt.date
    if sort_order == "Newest first":
        history_frame = history_frame.sort_values("date", ascending=False)

    display_frame = history_frame[
        [
            "date",
            "sleep_hours",
            "resting_hr",
            "workout_minutes",
            "workout_intensity",
            "sleep_source",
            "resting_hr_source",
            "workout_source",
            "sync_run_id",
        ]
    ].rename(
        columns={
            "date": "Date",
            "sleep_hours": "Sleep (hours)",
            "resting_hr": "Resting HR",
            "workout_minutes": "Workout Minutes",
            "workout_intensity": "Workout Intensity",
            "sleep_source": "Sleep Source",
            "resting_hr_source": "RHR Source",
            "workout_source": "Workout Source",
            "sync_run_id": "Last Sync Run",
        }
    )
    st.dataframe(display_frame, use_container_width=True, hide_index=True)


def render_summary_metrics(frame: pd.DataFrame) -> None:
    metrics = latest_summary_metrics(frame)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Entries", metrics["entries"])
    col2.metric("Latest Resting HR", metrics["latest_resting_hr"])
    col3.metric("Average Sleep", metrics["avg_sleep"])
    col4.metric("Average Workout", metrics["avg_workout_minutes"])


def render_factor_ranking_cards(frame: pd.DataFrame) -> None:
    rankings = build_factor_rankings(frame)
    st.markdown("### Factor Ranking")
    if not rankings:
        st.info("Not enough varied data yet to rank your recovery factors.")
        return

    cols = st.columns(len(rankings))
    for idx, ranking in enumerate(rankings):
        with cols[idx]:
            st.markdown(
                f"""
                <div class="insight-card">
                    <div class="rank-label">#{idx + 1} {ranking['strength_label']}</div>
                    <h4>{ranking['factor']}</h4>
                    <p><strong>Confidence:</strong> {ranking['confidence']}</p>
                    <p>{ranking['explanation']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_recent_baseline_cards(frame: pd.DataFrame) -> None:
    metrics = compute_recent_baseline_metrics(frame)
    st.markdown("### Recent vs Baseline")
    if not metrics:
        st.info("Add more data to compare your latest week against your overall baseline.")
        return
    cols = st.columns(len(metrics))
    for idx, metric in enumerate(metrics):
        with cols[idx]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{metric['label']}</div>
                    <div class="metric-value">{metric['value']}</div>
                    <div class="metric-comparison">{metric['comparison']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_best_zone_cards(frame: pd.DataFrame) -> None:
    best_zones = summarize_best_zones(frame)
    st.markdown("### Best Zones")
    if not best_zones:
        st.info("Once you have a few repeated patterns, the app will highlight your strongest ranges here.")
        return
    cols = st.columns(len(best_zones))
    for idx, zone in enumerate(best_zones):
        with cols[idx]:
            st.markdown(
                f"""
                <div class="zone-card">
                    <div class="metric-label">{zone['label']}</div>
                    <div class="metric-value">{zone['zone']}</div>
                    <div class="metric-comparison">{zone['description']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_takeaways(report: dict) -> None:
    st.markdown("### Current Takeaways")
    for takeaway in report["takeaways"]:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="small-note">{takeaway}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_recovery_overview_charts(frame: pd.DataFrame) -> None:
    st.markdown("### Recovery Overview")
    if frame.empty:
        render_empty_state()
        return

    trend_frame = frame.set_index("date")[
        [
            "resting_hr",
            "resting_hr_rolling_avg",
            "sleep_hours",
            "sleep_hours_rolling_avg",
            "workout_minutes",
        ]
    ]
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("**Resting Heart Rate Trend**")
        st.line_chart(trend_frame[["resting_hr", "resting_hr_rolling_avg"]], use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("**Sleep Trend**")
        st.line_chart(trend_frame[["sleep_hours", "sleep_hours_rolling_avg"]], use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    left, right = st.columns([1.15, 1.1])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("**Workout Minutes**")
        st.bar_chart(trend_frame[["workout_minutes"]], use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        summaries = build_grouped_summaries(frame)
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("**Average Resting HR by Sleep Range**")
        if not summaries["sleep"].empty:
            st.bar_chart(
                summaries["sleep"].set_index("sleep_bucket")[["avg_resting_hr"]],
                use_container_width=True,
            )
        else:
            st.info("More sleep data will unlock this comparison.")
        st.markdown("</div>", unsafe_allow_html=True)


def render_recovery_report_view(frame: pd.DataFrame) -> None:
    report = build_recovery_report(frame)
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="eyebrow">Recovery Report</div>
            <h2>What seems to help your recovery most right now?</h2>
            <p style="margin-top:0.7rem;">{report['headline']}</p>
            <p style="margin-top:0.6rem; opacity:0.82;">{report['data_strength']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if frame.empty:
        render_empty_state()
        return

    render_recent_baseline_cards(frame)
    render_factor_ranking_cards(frame)
    render_best_zone_cards(frame)
    render_takeaways(report)
    render_recovery_overview_charts(frame)


def render_insights_view(frame: pd.DataFrame) -> None:
    st.subheader("Insights")
    if frame.empty:
        render_empty_state()
        return

    render_summary_metrics(frame)
    st.markdown("### Insight Feed")
    for insight in generate_insight_cards(frame):
        st.markdown(
            f"""
            <div class="insight-card">
                <p>{insight}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(
        "These patterns are descriptive associations from your own log, not medical advice or proof of causation."
    )
    render_recovery_overview_charts(frame)


def render_sync_status_view() -> None:
    st.subheader("Sync Status")
    latest = latest_sync_run()
    if latest is None:
        st.info("No sync has run yet. Configure your data sources and run your first sync.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Overall Status", latest["status"].capitalize())
        col2.metric("Apple Health", latest["apple_health_status"].capitalize())
        col3.metric("Strava", latest["strava_status"].capitalize())
        st.caption(f"Started: {latest['started_at']}")
        if latest.get("completed_at"):
            st.caption(f"Completed: {latest['completed_at']}")
        if latest.get("message"):
            st.write(latest["message"])

    if st.button("Run sync now", use_container_width=True):
        result = run_daily_sync()
        st.session_state["athlete_auto_sync_checked"] = True
        st.success(f"Sync finished with status: {result.get('status', 'unknown')}.")
        st.rerun()

    recent_runs = fetch_sync_runs(limit=8)
    if recent_runs:
        st.markdown("### Recent Sync Runs")
        runs_frame = pd.DataFrame(recent_runs)[
            [
                "started_at",
                "status",
                "apple_health_status",
                "strava_status",
                "apple_records_imported",
                "strava_records_imported",
                "message",
            ]
        ].rename(
            columns={
                "started_at": "Started At",
                "status": "Overall",
                "apple_health_status": "Apple Health",
                "strava_status": "Strava",
                "apple_records_imported": "Apple Rows",
                "strava_records_imported": "Strava Rows",
                "message": "Message",
            }
        )
        st.dataframe(runs_frame, use_container_width=True, hide_index=True)


def render_data_sources_view() -> None:
    st.subheader("Data Sources")
    settings = load_sync_settings()

    with st.form("sync_settings_form"):
        apple_health_csv_path = st.text_input(
            "Apple Health bridge CSV path",
            value=settings.apple_health_csv_path,
            help="This CSV should come from your phone export workflow and include date, sleep_hours, and resting_hr.",
        )
        strava_json_path = st.text_input(
            "Strava bridge JSON path",
            value=settings.strava_json_path,
            help="This JSON should contain a list of recent Strava activities.",
        )
        strava_api_enabled = st.checkbox(
            "Use Strava API token instead of JSON bridge",
            value=settings.strava_api_enabled,
        )
        strava_access_token = st.text_input(
            "Strava access token",
            value=settings.strava_access_token,
            type="password",
            help="Optional. Leave blank if you are using the JSON bridge file instead.",
        )
        auto_sync_enabled = st.checkbox(
            "Run auto-sync when the app opens",
            value=settings.auto_sync_enabled,
        )
        lookback_days = st.number_input(
            "Sync lookback window (days)",
            min_value=1,
            max_value=60,
            value=int(settings.lookback_days),
            step=1,
        )
        sync_hour_local = st.number_input(
            "Target morning sync hour",
            min_value=0,
            max_value=23,
            value=int(settings.sync_hour_local),
            step=1,
        )
        submitted = st.form_submit_button("Save data source settings", use_container_width=True)

    if submitted:
        save_sync_settings(
            SyncSettings(
                apple_health_csv_path=apple_health_csv_path,
                strava_json_path=strava_json_path,
                strava_access_token=strava_access_token,
                strava_api_enabled=strava_api_enabled,
                auto_sync_enabled=auto_sync_enabled,
                lookback_days=int(lookback_days),
                sync_hour_local=int(sync_hour_local),
            )
        )
        st.success("Saved sync settings.")
        st.session_state["athlete_auto_sync_checked"] = False
        st.rerun()

    st.markdown("### Manual Upload Formats")
    st.write(
        "The current app works best when you manually place normalized Apple Health and Strava bridge files where the app expects them. This keeps the workflow reliable without needing a live phone connection."
    )
    st.code(
        "date,sleep_hours,resting_hr,source_timestamp\n"
        "2026-04-05,8.1,47,2026-04-05T06:10:00-04:00\n"
        "2026-04-06,7.6,49,2026-04-06T06:05:00-04:00",
        language="csv",
    )
    st.code(
        '[\n'
        '  {"start_date_local": "2026-04-04T15:45:00-04:00", "moving_time": 3600, "average_heartrate": 148},\n'
        '  {"start_date_local": "2026-04-05T14:20:00-04:00", "moving_time": 2700, "suffer_score": 32}\n'
        "]",
        language="json",
    )
    st.markdown("### Current Bridge Paths")
    col1, col2 = st.columns(2)
    col1.write(f"Apple bridge exists: {Path(settings.apple_health_csv_path).exists()}")
    col2.write(
        f"Strava bridge exists: {Path(settings.strava_json_path).exists() or bool(settings.strava_access_token)}"
    )
    st.caption(
        f"Recommended defaults are `{DEFAULT_APPLE_HEALTH_CSV}` and `{DEFAULT_STRAVA_JSON}`."
    )


def main() -> None:
    st.set_page_config(page_title="Athlete Recovery Tracker", page_icon="Pulse", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    initialize_recovery_db()
    _run_auto_sync_once_per_session()

    st.title("Athlete Recovery Tracker")
    st.caption(
        "A modern athlete dashboard for spotting what seems to support lower resting heart rate over time."
    )

    current_view = render_sidebar()
    frame = records_to_frame(fetch_daily_records())

    if current_view == "Recovery Report":
        render_recovery_report_view(frame)
    elif current_view == "Insights":
        render_insights_view(frame)
    elif current_view == "Daily Entry":
        render_daily_entry_view()
        if frame.empty:
            render_empty_state()
        else:
            render_summary_metrics(frame)
    elif current_view == "History":
        render_history_view(frame)
    elif current_view == "Sync Status":
        render_sync_status_view()
    else:
        render_data_sources_view()


if __name__ == "__main__":
    main()
