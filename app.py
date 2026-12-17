"""Streamlit frontend for Project ECHO candidate registration."""

import html
import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Callable

import streamlit as st

import ai
import db
from backend import (
    CandidateNotFoundError,
    generate_candidate_report,
    submit_chat_question,
)
from document_processor import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ProcessingResult,
    process_candidate_documents,
)


PROJECT_ROOT = Path(__file__).parent
UPLOADS_DIRECTORY = PROJECT_ROOT / "uploads"
ALLOWED_EXTENSIONS = {".pdf", ".txt"}
DOCUMENT_CATEGORIES = (
    "Resume",
    "Portfolio",
    "Certificates",
    "Project Documents",
)
MAX_UPLOAD_BYTES = 5 * 1024 * 1024


def load_candidates() -> list[dict] | None:
    """Load candidates, reporting database errors to the user."""
    try:
        return db.get_all_candidates()
    except db.DatabaseError as error:
        st.error(f"Could not load candidates: {error}")
        return None


def validate_upload(filename: str, size_bytes: int) -> str | None:
    """Return a validation message, or None when a file is allowed."""
    normalized_name = filename.replace("\\", "/")
    extension = Path(normalized_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        return "Only PDF and TXT files are supported."
    if size_bytes <= 0:
        return "The selected file is empty."
    if size_bytes > MAX_UPLOAD_BYTES:
        return "The file exceeds the 5 MiB per-file limit."
    return None


def remove_partial_upload(path: Path) -> str | None:
    """Remove a file if saving its database record failed."""
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        return f" Could not remove the incomplete file: {error}"
    return None


def apply_dashboard_theme() -> None:
    """Apply the shared visual style for the recruitment workspace."""
    st.markdown(
        """
        <style>
        :root {
            --echo-ink: #172b4d;
            --echo-muted: #63748b;
            --echo-teal: #087f8c;
            --echo-border: #e2e8f0;
            --echo-surface: #ffffff;
        }
        .stApp {
            background: #f5f7fb;
            color: var(--echo-ink);
        }
        body {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        [data-testid="stHeader"] {
            background: rgba(245, 247, 251, 0.88);
        }
        [data-testid="stSidebar"] {
            background: #11243a;
            border-right: 1px solid #203650;
        }
        [data-testid="stSidebar"] * {
            color: #e7eef7;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            border-radius: 9px;
            padding: 0.42rem 0.55rem;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: #203650;
        }
        [data-testid="stSidebar"] hr {
            border-color: #31465f;
        }
        .echo-brand {
            padding: 0.5rem 0 1.15rem;
        }
        .echo-brand-mark {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 2.25rem;
            height: 2.25rem;
            margin-right: 0.55rem;
            border-radius: 0.7rem;
            background: #0e8490;
            color: white;
            font-weight: 800;
            vertical-align: middle;
        }
        .echo-brand-name {
            color: white;
            font-size: 1.15rem;
            font-weight: 750;
            vertical-align: middle;
        }
        .echo-brand-caption {
            color: #a9bbce;
            font-size: 0.78rem;
            margin: 0.45rem 0 0;
        }
        .echo-page-heading {
            margin: 0.25rem 0 1.4rem;
            padding: 1.55rem 1.7rem;
            border: 1px solid #203d5c;
            border-radius: 18px;
            background: linear-gradient(118deg, #10243b 0%, #1c4265 100%);
            box-shadow: 0 10px 24px rgba(17, 36, 58, 0.12);
        }
        .echo-eyebrow {
            color: #85d8d8;
            font-size: 0.73rem;
            font-weight: 750;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            margin-bottom: 0.28rem;
        }
        .echo-page-heading h1 {
            color: #ffffff;
            font-size: clamp(1.7rem, 3vw, 2.35rem);
            font-weight: 760;
            letter-spacing: -0.035em;
            line-height: 1.15;
            margin: 0;
        }
        .echo-page-heading p {
            color: #c9d7e5;
            font-size: 1rem;
            margin: 0.45rem 0 0;
            max-width: 760px;
        }
        [data-testid="stMetric"] {
            background: var(--echo-surface);
            border: 1px solid var(--echo-border);
            border-radius: 13px;
            padding: 1rem 1.1rem;
            box-shadow: 0 2px 8px rgba(23, 43, 77, 0.035);
        }
        [data-testid="stMetricLabel"] {
            color: var(--echo-muted);
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--echo-surface);
            border-color: var(--echo-border) !important;
            border-radius: 14px !important;
            box-shadow: 0 3px 12px rgba(23, 43, 77, 0.035);
        }
        .echo-kpi-card {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            min-height: 112px;
            padding: 1.05rem 1.15rem;
            background: #ffffff;
            border: 1px solid var(--echo-border);
            border-left: 4px solid var(--echo-accent);
            border-radius: 14px;
            box-shadow: 0 4px 14px rgba(23, 43, 77, 0.055);
        }
        .echo-kpi-icon {
            display: flex;
            width: 46px;
            height: 46px;
            flex: 0 0 46px;
            align-items: center;
            justify-content: center;
            border-radius: 13px;
            background: var(--echo-tint);
            font-size: 1.35rem;
        }
        .echo-kpi-label {
            color: var(--echo-muted);
            font-size: 0.78rem;
            font-weight: 650;
        }
        .echo-kpi-value {
            color: var(--echo-ink);
            font-size: 1.65rem;
            font-weight: 760;
            letter-spacing: -0.035em;
            line-height: 1.25;
            margin-top: 0.12rem;
        }
        .echo-kpi-detail {
            color: var(--echo-muted);
            font-size: 0.74rem;
            margin-top: 0.15rem;
        }
        .echo-candidate-card {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            margin-bottom: 0.8rem;
        }
        .echo-avatar {
            display: inline-flex;
            width: 48px;
            height: 48px;
            flex: 0 0 48px;
            align-items: center;
            justify-content: center;
            border-radius: 50%;
            color: #ffffff;
            font-size: 0.95rem;
            font-weight: 750;
        }
        .echo-candidate-name {
            color: var(--echo-ink);
            font-size: 1.08rem;
            font-weight: 730;
            line-height: 1.25;
        }
        .echo-candidate-id {
            color: var(--echo-muted);
            font-size: 0.78rem;
            margin-top: 0.2rem;
        }
        .echo-skill-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin: 0.55rem 0 0.8rem;
        }
        .echo-skill-pill {
            display: inline-block;
            padding: 0.23rem 0.62rem;
            border: 1px solid #d5e7f2;
            border-radius: 999px;
            background: #edf6fb;
            color: #245c78;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .echo-gauge-wrap {
            display: flex;
            justify-content: center;
            padding: 1.2rem 0 0.65rem;
        }
        .echo-gauge {
            display: flex;
            width: 190px;
            height: 190px;
            align-items: center;
            justify-content: center;
            border-radius: 50%;
            background: conic-gradient(
                #0c8b87 var(--echo-score-angle),
                #e8eef4 var(--echo-score-angle)
            );
            box-shadow: 0 8px 26px rgba(23, 43, 77, 0.10);
        }
        .echo-gauge-inner {
            display: flex;
            width: 158px;
            height: 158px;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            border-radius: 50%;
            background: #ffffff;
        }
        .echo-gauge-score {
            color: var(--echo-ink);
            font-size: 2.5rem;
            font-weight: 780;
            letter-spacing: -0.06em;
            line-height: 1;
        }
        .echo-gauge-label {
            color: var(--echo-muted);
            font-size: 0.76rem;
            font-weight: 650;
            margin-top: 0.4rem;
        }
        .echo-insight {
            height: 100%;
            padding: 1rem 1.1rem;
            border-radius: 13px;
            line-height: 1.6;
        }
        .echo-insight-title {
            font-size: 0.9rem;
            font-weight: 750;
            margin-bottom: 0.45rem;
        }
        .echo-insight--strengths {
            border: 1px solid #b8e3cc;
            background: #effaf3;
            color: #205d3b;
        }
        .echo-insight--gaps {
            border: 1px solid #f1d2a8;
            background: #fff7eb;
            color: #80500f;
        }
        .echo-checklist {
            padding: 0.45rem 0;
            border-bottom: 1px solid #edf0f5;
            color: var(--echo-ink);
        }
        .echo-checklist-mark {
            display: inline-block;
            margin-right: 0.55rem;
            color: var(--echo-teal);
            font-weight: 800;
        }
        [data-testid="stButton"] button,
        [data-testid="stFormSubmitButton"] button {
            border-radius: 9px;
            font-weight: 650;
            transition: transform 120ms ease, box-shadow 120ms ease;
        }
        [data-testid="stButton"] button:hover,
        [data-testid="stFormSubmitButton"] button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(8, 127, 140, 0.16);
        }
        [data-testid="stForm"] [data-testid="stFormSubmitButton"] button {
            background-color: #1E3A5F !important;
            border: 1px solid #1E3A5F !important;
            border-radius: 9px;
            color: #ffffff !important;
        }
        [data-testid="stForm"] [data-testid="stFormSubmitButton"] button:hover {
            background-color: #172f4d !important;
            border-color: #172f4d !important;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            border-radius: 9px;
            border-color: #d6deea;
        }
        [data-testid="stChatMessage"] {
            border: 1px solid var(--echo-border);
            border-radius: 14px;
            background: white;
            padding: 0.65rem 0.8rem;
        }
        [data-testid="stChatMessage"] [data-testid="chatAvatarIcon-assistant"] {
            background: #e7f5f4;
            color: #087f8c;
        }
        [data-testid="stExpander"] {
            border-color: var(--echo-border);
            border-radius: 11px;
            background: white;
        }
        @media (max-width: 700px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .echo-page-heading p {
                font-size: 0.92rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_page_heading(title: str, subtitle: str, section: str = "WORKSPACE") -> None:
    """Render a consistent heading for each dashboard page."""
    st.markdown(
        f"""
        <div class="echo-page-heading">
            <div class="echo-eyebrow">{section}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def candidate_readiness_score(
    candidate: dict,
    documents: list[dict],
) -> int:
    """Calculate the UI-only profile completeness score requested by HR."""
    score = 0
    has_name = bool((candidate.get("name") or "").strip())
    has_skills = bool((candidate.get("skills") or "").strip())
    has_goals = bool((candidate.get("goals") or "").strip())
    has_certificate = any(
        (document.get("category") or "").casefold() == "certificates"
        for document in documents
    )

    if has_name and has_goals:
        score += 25
    if has_skills:
        score += 25
    if has_goals or has_certificate:
        score += 25
    if documents:
        score += 25
    return score


def _render_kpi_card(
    column,
    label: str,
    value: str | int,
    icon: str,
    accent: str,
    tint: str,
    detail: str,
) -> None:
    """Render a compact, color-accented dashboard metric."""
    with column:
        st.markdown(
            f"""
            <div class="echo-kpi-card"
                 style="--echo-accent:{accent};--echo-tint:{tint}">
                <div class="echo-kpi-icon">{icon}</div>
                <div>
                    <div class="echo-kpi-label">{html.escape(label)}</div>
                    <div class="echo-kpi-value">{html.escape(str(value))}</div>
                    <div class="echo-kpi-detail">{html.escape(detail)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _candidate_initials(name: str) -> str:
    """Build readable avatar initials from a candidate name."""
    parts = name.strip().split()
    if not parts:
        return "?"
    if len(parts) == 1:
        return html.escape(parts[0][:2].upper())
    return html.escape(f"{parts[0][0]}{parts[-1][0]}".upper())


def _dashboard_candidate_action(destination: str, candidate_id: int) -> None:
    """Preserve the selected candidate while navigating from a dashboard card."""
    st.session_state["navigation"] = destination
    if destination == "Candidate Directory":
        st.session_state["directory_candidate"] = candidate_id
    elif destination == "Recruiter AI Chat":
        st.session_state["chat_candidate"] = candidate_id
    elif destination == "Candidate Evaluation Report":
        st.session_state["evaluation_candidate"] = candidate_id
        st.session_state["dashboard_generate_report_candidate"] = candidate_id


def show_dashboard(candidates: list[dict]) -> None:
    """Show an at-a-glance overview and candidate profile cards."""
    show_page_heading(
        "Recruitment workspace",
        "A clear overview of candidate profiles, documents, and evaluation progress.",
        "PROJECT ECHO  /  HOME",
    )

    documents_by_candidate: dict[int, list[dict]] = {}
    try:
        for candidate in candidates:
            documents_by_candidate[candidate["id"]] = db.get_documents(
                candidate["id"]
            )
    except db.DatabaseError:
        st.error("Candidate overview is temporarily unavailable.")
        return

    documents = [
        document
        for candidate_documents in documents_by_candidate.values()
        for document in candidate_documents
    ]
    processed_count = sum(
        bool(document["chunk_count"]) for document in documents
    )
    connection = None
    try:
        connection = db.get_connection()
        reports_count = connection.execute(
            "SELECT COUNT(*) FROM evaluations"
        ).fetchone()[0]
    except (db.DatabaseError, sqlite3.Error):
        st.error("Dashboard metrics are temporarily unavailable.")
        return
    finally:
        if connection is not None:
            connection.close()

    readiness_scores = [
        candidate_readiness_score(
            candidate,
            documents_by_candidate[candidate["id"]],
        )
        for candidate in candidates
    ]
    average_readiness = (
        f"{round(sum(readiness_scores) / len(readiness_scores))}%"
        if readiness_scores
        else "—"
    )
    metric_columns = st.columns(4)
    _render_kpi_card(
        metric_columns[0],
        "Total Candidates",
        len(candidates),
        "👥",
        "#087f8c",
        "#e6f5f4",
        "Profiles in your workspace",
    )
    _render_kpi_card(
        metric_columns[1],
        "Documents Uploaded",
        len(documents),
        "📁",
        "#4169a1",
        "#edf2fb",
        f"{processed_count} processed",
    )
    _render_kpi_card(
        metric_columns[2],
        "Reports Generated",
        reports_count,
        "📄",
        "#7653a6",
        "#f3eef9",
        "Saved evaluation reports",
    )
    _render_kpi_card(
        metric_columns[3],
        "Avg Readiness Score",
        average_readiness,
        "✦",
        "#c27a1a",
        "#fff5e8",
        "Profile completeness",
    )
    st.caption(
        "Readiness is a UI-only completeness score. Career Goals are used as "
        "the available proxy for Target Role; scores are not saved."
    )

    st.markdown("### Candidate profiles")
    search_query = st.text_input(
        "Search candidates",
        placeholder="Search by candidate name or skill",
        key="dashboard_candidate_search",
    ).strip().casefold()
    visible_candidates = [
        candidate
        for candidate in candidates
        if not search_query
        or search_query in (candidate["name"] or "").casefold()
        or search_query in (candidate["skills"] or "").casefold()
    ]
    if not candidates:
        with st.container(border=True):
            st.markdown("#### Your workspace is ready")
            st.write(
                "Register a candidate to start organizing profiles, "
                "documents, and evidence-based evaluations."
            )
            st.info("Use Candidate Registration in the sidebar to get started.")
        return

    if not visible_candidates:
        st.info("No candidates match that search. Try another name or skill.")
        return

    avatar_colors = ("#087f8c", "#4d65a8", "#7653a6", "#b66c36", "#397b5b")
    for start in range(0, len(visible_candidates), 2):
        columns = st.columns(2)
        for column, candidate in zip(
            columns,
            visible_candidates[start : start + 2],
        ):
            candidate_documents = documents_by_candidate[candidate["id"]]
            readiness = candidate_readiness_score(candidate, candidate_documents)
            avatar_color = avatar_colors[candidate["id"] % len(avatar_colors)]
            safe_name = html.escape(candidate["name"] or "Candidate")
            skill_values = [
                skill.strip()
                for skill in (candidate["skills"] or "")
                .replace("\n", ",")
                .replace(";", ",")
                .split(",")
                if skill.strip()
            ]
            skill_badges = "".join(
                f'<span class="echo-skill-pill">{html.escape(skill)}</span>'
                for skill in skill_values
            )
            with column:
                with st.container(border=True):
                    st.markdown(
                        f"""
                        <div class="echo-candidate-card">
                            <div class="echo-avatar"
                                 style="background:{avatar_color}">
                                {_candidate_initials(candidate["name"] or "")}
                            </div>
                            <div>
                                <div class="echo-candidate-name">{safe_name}</div>
                                <div class="echo-candidate-id">
                                    Candidate ID {candidate["id"]}
                                </div>
                            </div>
                        </div>
                        <div class="echo-skill-pills">
                            {skill_badges or
                            '<span class="echo-skill-pill">Skills not provided</span>'}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        candidate["goals"] or "Career goals not provided."
                    )
                    st.progress(readiness, text=f"Readiness · {readiness}%")
                    st.divider()
                    action_columns = st.columns(3)
                    action_columns[0].button(
                        "View Profile",
                        key=f"dashboard_view_profile_{candidate['id']}",
                        width="stretch",
                        on_click=_dashboard_candidate_action,
                        args=("Candidate Directory", candidate["id"]),
                    )
                    action_columns[1].button(
                        "Chat",
                        key=f"dashboard_chat_{candidate['id']}",
                        width="stretch",
                        on_click=_dashboard_candidate_action,
                        args=("Recruiter AI Chat", candidate["id"]),
                    )
                    action_columns[2].button(
                        "Generate Report",
                        key=f"dashboard_report_{candidate['id']}",
                        width="stretch",
                        on_click=_dashboard_candidate_action,
                        args=("Candidate Evaluation Report", candidate["id"]),
                    )


def show_registration_page(candidates: list[dict]) -> None:
    """Display the candidate registration form."""
    show_page_heading(
        "Candidate registration",
        "Create a structured profile to start building a candidate's digital twin.",
        "CANDIDATES  /  NEW PROFILE",
    )
    st.metric("Registered candidates", len(candidates))

    with st.form("candidate_registration_form", clear_on_submit=True):
        profile_columns = st.columns(2)
        with profile_columns[0]:
            name = st.text_input(
                "Candidate name *",
                placeholder="e.g. Alex Morgan",
            )
        with profile_columns[1]:
            skills = st.text_area(
                "Technical skills *",
                placeholder="e.g. Python, SQL, machine learning",
                help="Enter skills separated by commas or on separate lines.",
            )
        phone = st.text_input(
            "Registered phone number *",
            placeholder="e.g. +1 555 0100",
            key="candidate_phone",
        )
        pin = st.text_input(
            "Set 4-digit PIN (to edit later)",
            type="password",
            max_chars=4,
            key="candidate_pin",
        )
        goals = st.text_area(
            "Career goals *",
            placeholder="e.g. Build reliable AI products",
        )
        submitted = st.form_submit_button(
            "Register candidate",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return

    name = name.strip()
    skills = skills.strip()
    goals = goals.strip()
    phone = phone.strip()
    pin = pin.strip()
    missing_fields = []
    if not name:
        missing_fields.append("candidate name")
    if not skills:
        missing_fields.append("technical skills")
    if not phone or not any(character in "0123456789" for character in phone):
        missing_fields.append("registered phone number")
    if not goals:
        missing_fields.append("career goals")
    if len(pin) != 4 or not pin.isascii() or not pin.isdigit():
        missing_fields.append("a 4-digit PIN")

    if missing_fields:
        st.error("Please enter: " + ", ".join(missing_fields) + ".")
        return

    try:
        candidate_id = db.add_candidate(
            name,
            skills,
            goals,
            pin=pin,
            phone=phone,
        )
    except ValueError as error:
        st.error(str(error))
        return
    except db.DatabaseError as error:
        st.error(f"Could not register the candidate: {error}")
        return

    st.success(f"Candidate registered successfully. Candidate ID: {candidate_id}")
    st.caption("Open Candidate Directory in the sidebar to view the profile.")


def show_candidate_directory(candidates: list[dict]) -> None:
    """Display all candidates and the details for the selected candidate."""
    show_page_heading(
        "Candidate directory",
        "Browse and review the profiles currently in your workspace.",
        "CANDIDATES  /  DIRECTORY",
    )

    if not candidates:
        st.info("No candidates have been registered yet.")
        return

    ordered_candidates = sorted(candidates, key=lambda candidate: candidate["id"])
    st.subheader("All registered candidates")
    st.dataframe(
        [
            {
                "S.No": serial_number,
                "Candidate ID": candidate["id"],
                "Name": candidate["name"],
                "Technical skills": candidate["skills"] or "",
                "Career goals": candidate["goals"] or "",
            }
            for serial_number, candidate in enumerate(ordered_candidates, start=1)
        ],
        hide_index=True,
        width="stretch",
    )

    candidate_ids = [candidate["id"] for candidate in ordered_candidates]
    candidates_by_id = {
        candidate["id"]: candidate
        for candidate in ordered_candidates
    }
    selected_id = st.selectbox(
        "Select a candidate",
        options=candidate_ids,
        format_func=lambda candidate_id: (
            f"{candidates_by_id[candidate_id]['name']} "
            f"(ID: {candidate_id})"
        ),
        key="directory_candidate",
    )
    selected_candidate = candidates_by_id[selected_id]

    st.subheader("Candidate details")
    st.markdown(f"**Candidate ID:** `{selected_candidate['id']}`")
    st.markdown(f"**Name:** {selected_candidate['name']}")
    st.markdown("**Technical skills**")
    st.write(selected_candidate["skills"] or "No skills provided.")
    st.markdown("**Career goals**")
    st.write(selected_candidate["goals"] or "No career goals provided.")


def show_my_profile_page() -> None:
    """Allow candidates to manage profiles after PIN verification or setup."""
    show_page_heading(
        "My Profile",
        "Unlock your profile with your candidate ID and private PIN.",
        "CANDIDATE SELF-SERVICE",
    )
    st.info("Only the candidate with the matching ID and PIN can make changes.")

    if notice := st.session_state.pop("my_profile_notice", None):
        st.success(notice)

    if st.session_state.get("forgot_pin_mode"):
        st.subheader("Reset your PIN")
        with st.form("forgot_pin_form"):
            forgot_candidate_id = st.number_input(
                "Candidate ID",
                min_value=1,
                step=1,
                key="forgot_pin_candidate_id",
            )
            registered_phone = st.text_input(
                "Registered phone number",
                key="forgot_pin_phone",
            )
            new_pin = st.text_input(
                "New 4-digit PIN",
                type="password",
                max_chars=4,
                key="forgot_pin_new",
            )
            confirm_pin = st.text_input(
                "Confirm new PIN",
                type="password",
                max_chars=4,
                key="forgot_pin_confirm",
            )
            reset_submitted = st.form_submit_button(
                "Reset PIN",
                type="primary",
                width="stretch",
            )

        if reset_submitted:
            if new_pin != confirm_pin:
                st.error("New PIN and confirmation do not match.")
            else:
                try:
                    reset = db.reset_candidate_pin(
                        int(forgot_candidate_id),
                        registered_phone,
                        new_pin,
                    )
                except ValueError:
                    st.error("PIN must contain exactly four digits.")
                except db.DatabaseError:
                    st.error("Could not reset your PIN. Please try again.")
                else:
                    if reset:
                        st.session_state.pop("unlocked_profile_candidate_id", None)
                        st.session_state.pop("forgot_pin_mode", None)
                        st.session_state["my_profile_notice"] = (
                            "PIN reset successful, please login with new PIN"
                        )
                        st.rerun()
                    else:
                        st.error("Phone does not match")

        if st.button("Back to Unlock", key="back_from_forgot_pin"):
            st.session_state.pop("forgot_pin_mode", None)
            st.rerun()
        return

    candidate_id = int(
        st.number_input(
            "Candidate ID",
            min_value=1,
            step=1,
            value=1,
            key="my_profile_candidate_id",
        )
    )
    if st.button("Forgot PIN?", key="forgot_pin_button"):
        st.session_state["forgot_pin_candidate_id"] = candidate_id
        st.session_state["forgot_pin_mode"] = True
        st.rerun()

    if st.session_state.get("unlocked_profile_candidate_id") != candidate_id:
        st.session_state.pop("unlocked_profile_candidate_id", None)

    try:
        candidate = db.get_candidate(candidate_id)
        has_pin = db.candidate_has_pin(candidate_id)
    except db.DatabaseError:
        st.error("Could not load this profile. Please try again.")
        return

    if candidate is None:
        st.info("No candidate profile found for this ID.")
        return

    wrong_credentials = False
    unlocked_candidate_id = st.session_state.get(
        "unlocked_profile_candidate_id"
    )
    if unlocked_candidate_id != candidate_id:
        if has_pin:
            with st.form("unlock_my_profile_form"):
                pin = st.text_input(
                    "4-digit PIN",
                    type="password",
                    max_chars=4,
                    key="my_profile_pin",
                )
                unlock_submitted = st.form_submit_button(
                    "Unlock My Profile",
                    type="primary",
                    width="stretch",
                )

            if unlock_submitted:
                try:
                    is_valid_pin = db.verify_candidate_pin(candidate_id, pin)
                except db.DatabaseError:
                    st.error("Could not verify the profile. Please try again.")
                    return

                if is_valid_pin:
                    st.session_state["unlocked_profile_candidate_id"] = candidate_id
                else:
                    wrong_credentials = True
        else:
            st.markdown("**No PIN set for this old profile. Set a new PIN now:**")
            with st.form("set_legacy_profile_pin_form"):
                new_pin = st.text_input(
                    "New 4-digit PIN",
                    type="password",
                    max_chars=4,
                    key="my_profile_new_pin",
                )
                set_pin_submitted = st.form_submit_button(
                    "Set PIN & Unlock",
                    type="primary",
                    width="stretch",
                )

            if set_pin_submitted:
                try:
                    pin_set = db.update_candidate(
                        candidate_id,
                        candidate["name"] or "",
                        candidate["skills"] or "",
                        candidate["goals"] or "",
                        pin=new_pin,
                    )
                except ValueError:
                    st.error("PIN must contain exactly four digits.")
                except db.DatabaseError:
                    st.error("Could not set your PIN. Please try again.")
                else:
                    if pin_set:
                        st.session_state["unlocked_profile_candidate_id"] = (
                            candidate_id
                        )
                        st.rerun()
                    else:
                        st.error("Could not set your PIN. Please refresh and try again.")

    if wrong_credentials:
        st.error("Wrong ID or PIN. You cannot edit others' details.")
        return

    unlocked_candidate_id = st.session_state.get("unlocked_profile_candidate_id")
    if unlocked_candidate_id != candidate_id:
        return

    st.success(f"Profile unlocked for candidate ID {unlocked_candidate_id}.")
    st.subheader("Update your details")
    with st.form(f"my_profile_update_form_{unlocked_candidate_id}"):
        name = st.text_input(
            "Candidate name *",
            value=candidate["name"] or "",
            key=f"my_profile_name_{unlocked_candidate_id}",
        )
        skills = st.text_area(
            "Technical skills *",
            value=candidate["skills"] or "",
            key=f"my_profile_skills_{unlocked_candidate_id}",
        )
        goals = st.text_area(
            "Career goals *",
            value=candidate["goals"] or "",
            key=f"my_profile_goals_{unlocked_candidate_id}",
        )
        update_submitted = st.form_submit_button(
            "Update My Details",
            type="primary",
            width="stretch",
        )

    if update_submitted:
        name = name.strip()
        skills = skills.strip()
        goals = goals.strip()
        missing_fields = [
            label
            for label, value in (
                ("candidate name", name),
                ("technical skills", skills),
                ("career goals", goals),
            )
            if not value
        ]
        if missing_fields:
            st.error("Please enter: " + ", ".join(missing_fields) + ".")
        else:
            try:
                updated = db.update_candidate(
                    unlocked_candidate_id,
                    name,
                    skills,
                    goals,
                )
            except db.DatabaseError:
                st.error("Could not update your details. Please try again.")
            else:
                if updated:
                    st.session_state["my_profile_notice"] = (
                        "Your details were updated successfully."
                    )
                    st.rerun()
                else:
                    st.error("This candidate profile is no longer available.")

    st.divider()
    st.warning(
        "Deleting your profile also removes its documents, chat history, "
        "and evaluation reports from the database."
    )
    if st.button(
        "Delete My Profile",
        key=f"delete_my_profile_{unlocked_candidate_id}",
        width="stretch",
    ):
        try:
            deleted = db.delete_candidate(unlocked_candidate_id)
        except db.DatabaseError:
            st.error("Could not delete your profile. Please try again.")
            return
        if deleted:
            st.session_state.pop("unlocked_profile_candidate_id", None)
            st.session_state["my_profile_notice"] = (
                "Your profile was deleted successfully."
            )
            st.rerun()
        st.error("This candidate profile is no longer available.")


def show_document_upload_page(
    candidates: list[dict],
    own_candidate_id: int | None = None,
) -> None:
    """Upload documents for a selected or PIN-verified candidate."""
    show_page_heading(
        "My document upload" if own_candidate_id is not None else "Document library",
        (
            "Upload documents to your own candidate profile."
            if own_candidate_id is not None
            else "Upload and process candidate documents to make them searchable in chat and reports."
        ),
        "DOCUMENTS  /  LIBRARY",
    )
    st.caption("Supported formats: PDF and TXT. Maximum size: 5 MiB per file.")

    if not candidates:
        st.info("Register a candidate before uploading documents.")
        return

    candidates_by_id = {candidate["id"]: candidate for candidate in candidates}
    if own_candidate_id is not None:
        if own_candidate_id not in candidates_by_id:
            st.error("Your candidate profile is no longer available.")
            return
        candidate_id = own_candidate_id
        st.caption(
            f"Uploading for {candidates_by_id[candidate_id]['name']} "
            f"(Candidate ID: {candidate_id})"
        )
    else:
        candidate_id = st.selectbox(
            "Select candidate",
            options=list(candidates_by_id),
            format_func=lambda selected_id: (
                f"{candidates_by_id[selected_id]['name']} (ID: {selected_id})"
            ),
            key="upload_candidate",
        )
    category = st.selectbox(
        "Document category",
        options=DOCUMENT_CATEGORIES,
        key="upload_category",
    )
    uploaded_files = st.file_uploader(
        "Choose one or more documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Each selected file must be a PDF or TXT file no larger than 5 MiB.",
    )

    if st.button("Upload documents", type="primary"):
        if not uploaded_files:
            st.warning("Choose at least one document to upload.")
        else:
            for uploaded_file in uploaded_files:
                file_contents = uploaded_file.getvalue()
                validation_error = validate_upload(
                    uploaded_file.name,
                    len(file_contents),
                )
                if validation_error:
                    st.error(f"{uploaded_file.name}: {validation_error}")
                    continue

                safe_filename = Path(
                    uploaded_file.name.replace("\\", "/")
                ).name
                candidate_directory = UPLOADS_DIRECTORY / str(candidate_id)
                stored_path = candidate_directory / (
                    f"{uuid.uuid4().hex}_{safe_filename}"
                )
                try:
                    candidate_directory.mkdir(parents=True, exist_ok=True)
                    stored_path.write_bytes(file_contents)
                    relative_filepath = stored_path.relative_to(
                        PROJECT_ROOT
                    ).as_posix()
                    document_id = db.add_document(
                        candidate_id,
                        uploaded_file.name,
                        relative_filepath,
                        category,
                    )
                except db.DatabaseError as error:
                    cleanup_error = remove_partial_upload(stored_path)
                    st.error(
                        f"Could not save {uploaded_file.name} in the database: "
                        f"{error}.{cleanup_error or ''}"
                    )
                    continue
                except OSError as error:
                    cleanup_error = remove_partial_upload(stored_path)
                    st.error(
                        f"Could not store {uploaded_file.name}: "
                        f"{error}.{cleanup_error or ''}"
                    )
                    continue

                st.success(
                    f"Uploaded {uploaded_file.name} "
                    f"(document ID: {document_id})."
                )

    try:
        documents = db.get_documents(candidate_id)
    except db.DatabaseError as error:
        st.error(f"Could not load uploaded documents: {error}")
        return

    if not documents:
        st.subheader("Uploaded documents")
        st.info("No documents have been uploaded for this candidate.")
        return

    st.subheader("Process documents")
    st.write("Extract text and save candidate-specific chunks for later retrieval.")
    chunk_columns = st.columns(2)
    with chunk_columns[0]:
        chunk_size = st.number_input(
            "Chunk size (characters)",
            min_value=100,
            max_value=10000,
            value=DEFAULT_CHUNK_SIZE,
            step=100,
        )
    with chunk_columns[1]:
        overlap = st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=int(chunk_size) - 1,
            value=min(DEFAULT_CHUNK_OVERLAP, int(chunk_size) - 1),
            step=50,
        )

    if st.button(
        "Process unprocessed documents",
        type="primary",
        width="stretch",
    ):
        try:
            results = process_candidate_documents(
                candidate_id,
                chunk_size=int(chunk_size),
                overlap=int(overlap),
            )
        except (db.DatabaseError, ValueError) as error:
            st.error(f"Could not process documents: {error}")
            return

        if not results:
            st.info("There are no documents to process for this candidate.")
        for result in results:
            show_processing_result(result)

    try:
        documents = db.get_documents(candidate_id)
    except db.DatabaseError as error:
        st.error(f"Could not refresh the uploaded documents: {error}")
        return

    st.subheader("Uploaded documents")
    st.caption("Processing status is updated after text extraction and chunking.")
    for document in documents:
        with st.container(border=True):
            file_columns = st.columns([3, 1])
            with file_columns[0]:
                st.markdown(f"**{document['filename']}**")
                st.caption(document["category"] or "Not categorized")
            with file_columns[1]:
                if document["chunk_count"]:
                    st.success(f"Processed · {document['chunk_count']} chunks")
                else:
                    st.warning("Awaiting processing")


def show_my_document_upload_page(candidates: list[dict]) -> None:
    """Unlock and upload documents for one candidate's own profile."""
    show_page_heading(
        "My document upload",
        "Verify your candidate ID and PIN before adding documents to your profile.",
        "CANDIDATE WORKSPACE  /  DOCUMENTS",
    )
    with st.form("unlock_my_documents_form"):
        candidate_id = st.number_input(
                "Candidate ID",
                min_value=1,
                step=1,
                value=1,
                key="my_documents_candidate_id",
        )
        pin = st.text_input(
                "4-digit PIN",
                type="password",
                max_chars=4,
                key="my_documents_pin",
        )
        unlock_submitted = st.form_submit_button(
                "Unlock My Documents",
                type="primary",
                width="stretch",
        )

    wrong_credentials = False
    if unlock_submitted:
        try:
                is_valid_pin = db.verify_candidate_pin(int(candidate_id), pin)
        except db.DatabaseError:
                st.error("Could not verify your profile. Please try again.")
                return
        if is_valid_pin:
                st.session_state["my_documents_candidate_id_unlocked"] = int(
                    candidate_id
                )
        else:
                st.session_state.pop("my_documents_candidate_id_unlocked", None)
                wrong_credentials = True

    if wrong_credentials:
        st.error("Wrong ID or PIN. You cannot upload to others' profiles.")
        return

    unlocked_candidate_id = st.session_state.get(
        "my_documents_candidate_id_unlocked"
    )
    if unlocked_candidate_id is None:
        return

    own_candidate = next(
        (
                candidate
                for candidate in candidates
                if candidate["id"] == unlocked_candidate_id
        ),
        None,
    )
    if own_candidate is None:
        st.session_state.pop("my_documents_candidate_id_unlocked", None)
        st.info("This candidate profile is no longer available.")
        return

    st.success(f"Profile unlocked for {own_candidate['name']}.")
    show_document_upload_page(
        [own_candidate],
        own_candidate_id=unlocked_candidate_id,
    )


def show_processing_result(result: ProcessingResult) -> None:
    """Display a clear outcome for one document-processing attempt."""
    message = f"{result.filename}: {result.message}"
    if result.status == "processed":
        st.success(f"{message} Created {result.chunk_count} chunks.")
    elif result.status == "skipped":
        st.info(
            f"{message} Existing chunks: {result.chunk_count}."
        )
    else:
        st.error(message)


def display_chat_evidence(
    source: str | None,
    question: str = "",
    answer: str = "",
) -> None:
    """Display stored evidence chunks, supporting older filename-only records."""
    if not source:
        return

    try:
        evidence_items = json.loads(source)
    except json.JSONDecodeError:
        st.caption(f"Sources: {source}")
        return

    if not isinstance(evidence_items, list) or not evidence_items:
        return

    cited_ids = {
        citation.casefold()
        for citation in re.findall(r"\[(?:\d+|Profile)\]", answer, re.I)
    }
    if cited_ids:
        evidence_items = [
            item for item in evidence_items
            if isinstance(item, dict)
            and str(item.get("source_id", "")).casefold() in cited_ids
        ]
    elif len(evidence_items) > 1:
        evidence_items = evidence_items[:1]
    if not evidence_items:
        return

    with st.expander("Supporting evidence"):
        for item in evidence_items:
            if not isinstance(item, dict):
                continue
            excerpt = ai.evidence_excerpt(
                question,
                str(item.get("chunk_text", "")),
            )
            st.markdown(
                f"- {item.get('source_id', '')} "
                f"{item.get('filename', 'Source document')} - "
                f'"{excerpt}"'
            )


def show_recruiter_chat(candidates: list[dict]) -> None:
    """Render a candidate-scoped chat page with saved session history."""
    show_page_heading(
        "Recruiter AI chat",
        "Ask focused questions and review the document evidence behind every response.",
        "CANDIDATE INTELLIGENCE  /  CHAT",
    )
    if not candidates:
        st.info("Register a candidate before starting a recruiter chat.")
        return

    candidates_by_id = {candidate["id"]: candidate for candidate in candidates}
    candidate_columns = st.columns([3, 1])
    with candidate_columns[0]:
        candidate_id = st.selectbox(
            "Select candidate",
            options=list(candidates_by_id),
            format_func=lambda selected_id: (
                f"{candidates_by_id[selected_id]['name']} (ID: {selected_id})"
            ),
            key="chat_candidate",
        )
    with candidate_columns[1]:
        st.write("")
        clear_chat = st.button(
            "Clear Chat",
            width="stretch",
            key="clear_chat_button",
        )

    if clear_chat:
        try:
            db.clear_chat_history(candidate_id)
        except db.DatabaseError:
            st.error("I couldn't clear this chat. Please try again.")
            return
        st.session_state["chat_cleared_candidate_id"] = candidate_id
        st.rerun()

    if st.session_state.pop("chat_cleared_candidate_id", None) == candidate_id:
        st.success("Chat cleared for this candidate.")

    candidate = candidates_by_id[candidate_id]

    with st.container(border=True):
        profile_columns = st.columns([1, 2])
        with profile_columns[0]:
            st.caption("SELECTED CANDIDATE")
            st.markdown(f"### {candidate['name']}")
            st.caption(f"Candidate ID {candidate_id}")
        with profile_columns[1]:
            st.markdown("**Technical skills**")
            st.write(candidate["skills"] or "No skills provided.")
            st.markdown("**Career goals**")
            st.write(candidate["goals"] or "No career goals provided.")

    try:
        chat_history = db.get_chat_history(candidate_id)
    except db.DatabaseError:
        st.error("I couldn't load this candidate's chat history. Please try again.")
        return

    st.subheader("Conversation")
    st.caption("Answers are grounded in the selected candidate's processed documents.")
    if not chat_history:
        st.info("No questions yet. Ask about information in the candidate's documents.")

    for chat in chat_history:
        user_columns = st.columns([1, 3])
        with user_columns[1]:
            with st.chat_message("user"):
                st.write(chat["question"])
        with st.chat_message("assistant"):
            st.markdown(chat["answer"])
            display_chat_evidence(
                chat["source"],
                chat["question"],
                chat["answer"],
            )

    st.markdown("#### Suggested questions")
    example_columns = st.columns(4)
    example_questions = (
        (
            "Skills",
            "What skills does this candidate have?",
            "example_What skills does this candidate have?",
        ),
        (
            "Certificates",
            "What certificates does this candidate have?",
            "example_What certificates does this candidate have?",
        ),
        (
            "Career Goals",
            "What are this candidate's career goals?",
            "example_Tell me everything about this candidate",
        ),
        (
            "Strengths",
            "What strengths are documented for this candidate?",
            "example_candidate_strengths",
        ),
    )
    selected_example = None
    for column, (label, question_text, button_key) in zip(
        example_columns,
        example_questions,
    ):
        with column:
            if st.button(
                label,
                key=button_key,
                width="stretch",
            ):
                selected_example = question_text

    question = st.chat_input("Ask a question about this candidate")
    question = selected_example or question
    if not question:
        return
    if not question.strip():
        st.warning("Enter a question before submitting.")
        return

    user_columns = st.columns([1, 3])
    with user_columns[1]:
        with st.chat_message("user"):
            st.write(question)

    retry_notice = st.empty()

    def show_retry_message(_attempt: int) -> None:
        retry_notice.info("Gemini is busy, trying again...")

    try:
        with st.chat_message("assistant"):
            try:
                with st.spinner(
                    "Searching candidate documents and generating an answer..."
                ):
                    response = submit_chat_question(
                        candidate_id,
                        question.strip(),
                        on_retry=show_retry_message,
                    )
            finally:
                retry_notice.empty()
            st.markdown(response.answer)
            if response.evidence:
                evidence_json = json.dumps(
                    [
                        {
                            "source_id": item.source_id,
                            "filename": item.filename,
                            "chunk_text": item.chunk_text,
                        }
                        for item in response.evidence
                    ],
                    ensure_ascii=False,
                )
                display_chat_evidence(
                    evidence_json,
                    question.strip(),
                    response.answer,
                )
    except ai.AIConfigurationError:
        st.error("AI chat isn't ready yet. Please contact your administrator.")
    except ai.AIServiceError:
        st.error("Gemini is temporarily unavailable. Please try again later.")
    except db.DatabaseError:
        st.error("I couldn't access this candidate's information. Please try again.")
    except ValueError:
        st.error("Please check your question and try again.")


def _render_readiness_gauge(score: int) -> None:
    """Render the profile-completeness score as a circular UI gauge."""
    angle = score * 3.6
    st.markdown(
        f"""
        <div class="echo-gauge-wrap">
            <div class="echo-gauge" style="--echo-score-angle:{angle}deg">
                <div class="echo-gauge-inner">
                    <div class="echo-gauge-score">{score}%</div>
                    <div class="echo-gauge-label">READINESS</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _report_recommendation_items(text: str) -> list[str]:
    """Format report recommendations as a readable, non-editable checklist."""
    if not text or "not documented" in text.casefold():
        return []
    items = []
    for line in re.split(r"[\n;]+", text):
        item = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if item:
            items.append(item)
    return items


def _render_report_insight(title: str, text: str, style: str) -> None:
    """Render a report insight in a color-coded callout."""
    safe_text = html.escape(text).replace("\n", "<br>")
    st.markdown(
        f"""
        <div class="echo-insight echo-insight--{style}">
            <div class="echo-insight-title">{html.escape(title)}</div>
            <div>{safe_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_evaluation_report_page(candidates: list[dict]) -> None:
    """Generate and display the selected candidate's latest evaluation."""
    show_page_heading(
        "Candidate evaluation",
        "Review an evidence-based summary of documented skills, projects, and role fit.",
        "CANDIDATE INTELLIGENCE  /  EVALUATION",
    )
    if not candidates:
        st.info("Register a candidate before generating an evaluation report.")
        return

    candidates_by_id = {candidate["id"]: candidate for candidate in candidates}
    candidate_id = st.selectbox(
        "Select candidate",
        options=list(candidates_by_id),
        format_func=lambda selected_id: (
            f"{candidates_by_id[selected_id]['name']} (ID: {selected_id})"
        ),
        key="evaluation_candidate",
    )
    candidate = candidates_by_id[candidate_id]
    try:
        candidate_documents = db.get_documents(candidate_id)
    except db.DatabaseError:
        st.error("I couldn't load this candidate's documents. Please try again.")
        return

    readiness = candidate_readiness_score(candidate, candidate_documents)
    score_columns = st.columns([1, 2])
    with score_columns[0]:
        _render_readiness_gauge(readiness)
    with score_columns[1]:
        st.markdown(f"### {html.escape(candidate['name'])}")
        st.caption(
            "Profile completeness indicator only; it is not an AI hiring "
            "recommendation or assessment."
        )
        st.write(
            "Score components: 25% name and Career Goals (Target Role proxy), "
            "25% skills, 25% Career Goals or a Certificates document, and "
            "25% at least one uploaded document."
        )

    st.caption(
        f"Evaluation report for {candidate['name']}. It uses this candidate's "
        "profile and processed documents."
    )
    dashboard_report_requested = (
        st.session_state.pop("dashboard_generate_report_candidate", None)
        == candidate_id
    )
    generate_clicked = st.button(
        "Generate Report",
        type="primary",
        width="stretch",
    )
    if dashboard_report_requested or generate_clicked:
        try:
            with st.spinner("Reviewing candidate information and preparing report..."):
                generate_candidate_report(candidate_id)
        except CandidateNotFoundError:
            st.error("The selected candidate could not be found.")
            return
        except ai.AIConfigurationError:
            st.error("Report generation isn't configured yet. Please contact your administrator.")
            return
        except ai.AIServiceError:
            st.error("I couldn't generate the report right now. Please try again later.")
            return
        except db.DatabaseError:
            st.error("I couldn't save or load this report. Please try again.")
            return
        except ValueError:
            st.error("Candidate information could not be used to create the report.")
            return
        st.success("Candidate evaluation report generated and saved.")

    try:
        latest_report = db.get_latest_evaluation(candidate_id)
    except db.DatabaseError:
        st.error("I couldn't load the saved report. Please try again.")
        return

    if latest_report is None:
        st.info("No report has been generated for this candidate yet.")
        return

    report_text = latest_report["report"]
    report_sections: dict[str, str] = {}
    current_section = ""
    section_lines: list[str] = []
    for line in report_text.splitlines():
        if line.startswith(tuple(f"{number}. " for number in range(1, 8))):
            if current_section:
                report_sections[current_section] = "\n".join(section_lines).strip()
            current_section = line.split(". ", 1)[1]
            section_lines = []
        elif current_section:
            section_lines.append(line)
    if current_section:
        report_sections[current_section] = "\n".join(section_lines).strip()

    st.divider()
    st.markdown("### Evaluation highlights")
    highlight_columns = st.columns(2)
    strengths = report_sections.get("Key Strengths", "").strip()
    with highlight_columns[0]:
        _render_report_insight(
            "Documented strengths",
            strengths or "No strengths were documented in this report.",
            "strengths",
        )

    missing_sections = [
        section_name
        for section_name in (
            "Technical Skills",
            "Completed Projects",
            "Key Strengths",
            "Recommended Job Roles",
            "Overall Summary",
        )
        if not report_sections.get(section_name)
        or "not documented" in report_sections[section_name].casefold()
    ]
    gaps_text = (
        "\n".join(
            f"- {section_name}: information not documented"
            for section_name in missing_sections
        )
        if missing_sections
        else "No explicit information gaps were flagged in the report."
    )
    with highlight_columns[1]:
        _render_report_insight(
            "Information gaps",
            gaps_text,
            "gaps",
        )

    st.markdown("### Recommendations")
    recommendation_items = _report_recommendation_items(
        report_sections.get("Recommended Job Roles", "")
    )
    if recommendation_items:
        for item in recommendation_items:
            st.markdown(
                '<div class="echo-checklist">'
                '<span class="echo-checklist-mark">☐</span>'
                f"{html.escape(item)}</div>",
                unsafe_allow_html=True,
            )
    else:
        st.info("No role recommendations were documented in this report.")

    with st.container(border=True):
        st.caption("OVERALL SUMMARY")
        st.write(
            report_sections.get(
                "Overall Summary",
                "Not documented in provided information.",
            )
            or "Not documented in provided information."
        )
    with st.expander("View full report and supporting evidence"):
        st.markdown(report_text)
    st.download_button(
        "Download report",
        data=report_text,
        file_name=f"candidate_{candidate_id}_evaluation.txt",
        mime="text/plain",
    )


def show_home_page() -> None:
    """Let the visitor choose a candidate, recruiter, or admin workspace."""
    show_page_heading(
        "Project ECHO - AI-Powered Candidate Digital Twin",
        "Choose a workspace to continue.",
        "WELCOME",
    )
    role_cards = st.columns(3)
    role_options = (
        (
            "candidate",
            "I am Candidate",
            "Manage your profile and upload your own documents.",
        ),
        (
            "recruiter",
            "I am Recruiter",
            "Review candidate profiles, ask questions, and create reports.",
        ),
        (
            "admin",
            "I am Admin",
            "View workspace totals, candidates, and document records.",
        ),
    )
    for column, (role, label, description) in zip(role_cards, role_options):
        with column:
            with st.container(border=True):
                st.markdown(f"### {label}")
                st.write(description)
                if st.button(
                    label,
                    key=f"select_role_{role}",
                    type="primary",
                    width="stretch",
                ):
                    st.session_state.pop("navigation", None)
                    st.session_state["role"] = role
                    st.rerun()


def _show_role_switch_button() -> None:
    """Return to the role selection page and clear candidate unlock state."""
    if st.button("Switch Role / Back to Home", key="switch_role_home"):
        st.session_state.pop("role", None)
        st.session_state.pop("navigation", None)
        st.session_state.pop("unlocked_profile_candidate_id", None)
        st.session_state.pop("my_documents_candidate_id_unlocked", None)
        st.rerun()


def show_admin_overview(candidates: list[dict]) -> None:
    """Show read-only totals for candidates, documents, and chats."""
    show_page_heading(
        "Overview Dashboard",
        "Read-only summary of candidate records, documents, and recruiter chats.",
        "ADMIN WORKSPACE  /  OVERVIEW",
    )
    total_documents = 0
    try:
        for candidate in candidates:
            total_documents += len(db.get_documents(candidate["id"]))
        connection = db.get_connection()
        try:
            total_chats = connection.execute(
                "SELECT COUNT(*) FROM chats"
            ).fetchone()[0]
        finally:
            connection.close()
    except (db.DatabaseError, sqlite3.Error):
        st.error("Workspace totals are temporarily unavailable.")
        return

    metrics = st.columns(3)
    _render_kpi_card(
        metrics[0],
        "Total Candidates",
        len(candidates),
        "👥",
        "#087f8c",
        "#e6f5f4",
        "Registered profiles",
    )
    _render_kpi_card(
        metrics[1],
        "Total Documents",
        total_documents,
        "📁",
        "#4169a1",
        "#edf2fb",
        "Uploaded files",
    )
    _render_kpi_card(
        metrics[2],
        "Total Chats",
        total_chats,
        "💬",
        "#7653a6",
        "#f3eef9",
        "Saved chat exchanges",
    )


def show_admin_candidates(candidates: list[dict]) -> None:
    """Show candidate records to admins without edit or delete controls."""
    show_page_heading(
        "All Candidates",
        "Read-only list of candidate profiles.",
        "ADMIN WORKSPACE  /  CANDIDATES",
    )
    if not candidates:
        st.info("No candidate profiles are registered yet.")
        return
    ordered_candidates = sorted(candidates, key=lambda candidate: candidate["id"])
    st.dataframe(
        [
            {
                "S.No": serial_number,
                "Candidate ID": candidate["id"],
                "Name": candidate["name"],
                "Technical skills": candidate["skills"] or "",
                "Career goals": candidate["goals"] or "",
            }
            for serial_number, candidate in enumerate(ordered_candidates, start=1)
        ],
        hide_index=True,
        width="stretch",
    )


def show_admin_documents(candidates: list[dict]) -> None:
    """Show uploaded document records to admins without management actions."""
    show_page_heading(
        "Document Management",
        "Read-only view of uploaded files and processing status.",
        "ADMIN WORKSPACE  /  DOCUMENTS",
    )
    candidate_names = {
        candidate["id"]: candidate["name"]
        for candidate in candidates
    }
    documents = []
    try:
        for candidate in candidates:
            for document in db.get_documents(candidate["id"]):
                documents.append(
                    {
                        "Candidate": candidate_names.get(
                            document["candidate_id"],
                            "Unknown candidate",
                        ),
                        "Candidate ID": document["candidate_id"],
                        "Filename": document["filename"],
                        "Category": document["category"] or "Not categorized",
                        "Processing status": (
                            f"Processed ({document['chunk_count']} chunks)"
                            if document["chunk_count"]
                            else "Not processed"
                        ),
                    }
                )
    except db.DatabaseError:
        st.error("Uploaded documents are temporarily unavailable.")
        return

    if not documents:
        st.info("No documents have been uploaded yet.")
        return
    st.dataframe(
        documents,
        hide_index=True,
        width="stretch",
    )


def main() -> None:
    """Render the role selection screen and role-specific dashboards."""
    st.set_page_config(
        page_title="Project ECHO | Recruitment Workspace",
        page_icon="E",
        layout="wide",
    )
    apply_dashboard_theme()
    role = st.session_state.get("role")
    if role not in {"candidate", "recruiter", "admin"}:
        st.sidebar.markdown(
            """
            <div class="echo-brand">
                <span class="echo-brand-mark">E</span>
                <span class="echo-brand-name">Project ECHO</span>
                <p class="echo-brand-caption">AI-powered candidate digital twin</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        show_home_page()
        return

    role_labels = {
        "candidate": "Candidate Workspace",
        "recruiter": "Recruiter Workspace",
        "admin": "Admin Workspace",
    }
    _show_role_switch_button()
    st.sidebar.markdown(
        """
        <div class="echo-brand">
            <span class="echo-brand-mark">E</span>
            <span class="echo-brand-name">Project ECHO</span>
            <p class="echo-brand-caption">AI-powered recruitment workspace</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption(role_labels[role])
    st.sidebar.divider()
    pages_by_role = {
        "candidate": (
            "Candidate Registration",
            "My Profile - Edit/Delete",
            "My Document Upload",
        ),
        "recruiter": (
            "Candidate Directory",
            "Recruiter AI Chat",
            "Candidate Evaluation Report",
        ),
        "admin": (
            "Overview Dashboard",
            "All Candidates List",
            "Document Management",
        ),
    }
    page = st.sidebar.radio(
        role_labels[role].upper(),
        pages_by_role[role],
        key="navigation",
    )
    st.sidebar.divider()
    st.sidebar.caption("Use Switch Role / Back to Home to change workspaces.")

    candidates = load_candidates()
    if candidates is None:
        return
    if role == "candidate":
        if page == "Candidate Registration":
            show_registration_page(candidates)
        elif page == "My Profile - Edit/Delete":
            show_my_profile_page()
        else:
            show_my_document_upload_page(candidates)
    elif role == "recruiter":
        if page == "Candidate Directory":
            show_candidate_directory(candidates)
        elif page == "Recruiter AI Chat":
            show_recruiter_chat(candidates)
        else:
            show_evaluation_report_page(candidates)
    elif page == "Overview Dashboard":
        show_admin_overview(candidates)
    elif page == "All Candidates List":
        show_admin_candidates(candidates)
    else:
        show_admin_documents(candidates)


if __name__ == "__main__":
    main()
