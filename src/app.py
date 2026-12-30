from __future__ import annotations

from dataclasses import dataclass, field
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import (
    chat_teacher_mode,
    classify_viva_turn,
    explain_code_target,
    explain_missed_answer,
    extract_claims,
    generate_viva_question,
    grade_answer,
    guide_viva_question,
)
from src.db import (
    get_claims,
    get_recent_attempts,
    get_topic_summary,
    get_weakest_claims,
    init_db,
    log_attempt,
    replace_claims,
    upsert_project,
)
from src.parser import load_github_repo, load_local_repo

load_dotenv(override=True)
init_db()

st.set_page_config(page_title="RepoSensei", layout="wide")


@dataclass
class _JobSlot:
    run_id: int
    cancel_event: threading.Event
    done_event: threading.Event
    started_at: float = 0.0
    stage: str = "Queued"
    detail: str = ""
    steps: list[str] = field(default_factory=list)
    result: Any = None
    error: Exception | None = None


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "project_id": None,
        "repo_name": None,
        "files": [],
        "claims_summary": "",
        "claims": [],
        "viva_messages": [],
        "teacher_messages": [],
        "mode": "Viva Mode",
        "asked_questions": [],
        "pending_question": None,
        "guidance_turns": 0,
        "last_missed": None,
        "show_post_grade_actions": False,
        "busy": False,
        "busy_label": "Working...",
        "run_id": 0,
        "active_job": None,
        "active_job_meta": None,
        "last_error": None,
        "last_failed_action": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


def _sync_mode_from_sidebar() -> None:
    st.session_state.mode = st.session_state.sidebar_mode


def _sync_mode_from_header() -> None:
    st.session_state.mode = st.session_state.header_mode


def _start_job(
    label: str,
    meta: dict[str, Any],
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> None:
    prev: _JobSlot | None = st.session_state.get("active_job")
    if prev is not None:
        prev.cancel_event.set()

    st.session_state.run_id += 1
    run_id = st.session_state.run_id
    cancel_event = threading.Event()
    done_event = threading.Event()
    slot = _JobSlot(
        run_id=run_id,
        cancel_event=cancel_event,
        done_event=done_event,
        started_at=time.monotonic(),
        stage=label,
        steps=[label],
    )

    st.session_state.active_job = slot
    st.session_state.active_job_meta = meta
    st.session_state.busy = True
    st.session_state.busy_label = label
    st.session_state.last_error = None

    def set_stage(stage: str, detail: str = "") -> None:
        if cancel_event.is_set():
            return
        slot.stage = stage
        slot.detail = detail
        entry = f"{stage} — {detail}" if detail else stage
        if not slot.steps or slot.steps[-1] != entry:
            slot.steps.append(entry)

    def _worker() -> None:
        try:
            res = fn(set_stage, *args, **kwargs)
            if not cancel_event.is_set():
                slot.result = res
        except Exception as exc:
            if not cancel_event.is_set():
                slot.error = exc
        finally:
            done_event.set()

    threading.Thread(target=_worker, daemon=True).start()


def _stop_active_job() -> None:
    slot: _JobSlot | None = st.session_state.get("active_job")
    if slot is not None:
        slot.cancel_event.set()
    st.session_state.active_job = None
    st.session_state.active_job_meta = None
    st.session_state.run_id += 1
    st.session_state.busy = False
    st.session_state.busy_label = "Working..."


def _looks_like_clarification(text: str) -> bool:
    norm = " ".join(text.lower().strip().split())
    prefixes = (
        "explain the question",
        "explain this question",
        "simpler words",
        "in simple words",
        "what does this mean",
        "what is this asking",
        "hint",
        "clarify",
        "you answer",
        "answer it",
    )
    return norm in {"explain", "hint", "clarify", "idk?"} or any(norm.startswith(p) for p in prefixes)


def _apply_next_viva_question(q: Any) -> None:
    weakest = get_weakest_claims(st.session_state.project_id, limit=10)
    matched_id = None
    for w in weakest:
        if w["claim_text"] == q.target_claim or w["topic"] == q.topic:
            matched_id = w["claim_id"]
            break

    st.session_state.pending_question = {
        **q.model_dump(),
        "claim_id": matched_id,
    }
    st.session_state.guidance_turns = 0
    st.session_state.show_post_grade_actions = False
    st.session_state.last_failed_action = None
    st.session_state.asked_questions.append(q.question)
    st.session_state.viva_messages.append(
        {
            "role": "assistant",
            "content": f"**[Viva · {q.topic} · {q.difficulty}]**\n\n{q.question}",
        }
    )


def _apply_debrief(debrief: Any) -> None:
    evidence = ", ".join(f"`{p}`" for p in debrief.evidence_paths) if debrief.evidence_paths else "none cited"
    content = (
        "**[Teacher · Debrief]**\n\n"
        f"**Why it missed:** {debrief.why_it_missed}\n\n"
        f"**Grounded explanation:** {debrief.grounded_explanation}\n\n"
        f"**Evidence files:** {evidence}\n\n"
        f"**How to answer next time:** {debrief.how_to_answer_next_time}"
    )
    st.session_state.viva_messages.append({"role": "assistant", "content": content})
    st.session_state.last_missed = None
    st.session_state.last_failed_action = None


def _apply_guide(guide_mode: str, guidance: str) -> None:
    st.session_state.guidance_turns += 1
    st.session_state.last_failed_action = None
    label = "Clarification" if guide_mode == "clarify" else "Walkthrough"
    st.session_state.viva_messages.append(
        {"role": "assistant", "content": f"**[Viva · {label}]**\n\n{guidance}"}
    )


def _apply_grade(q: dict[str, Any], user_prompt: str, grade: Any) -> None:
    missing_str = "; ".join(grade.missing_points)
    log_attempt(
        project_id=st.session_state.project_id,
        claim_id=q.get("claim_id"),
        topic=q["topic"],
        question=q["question"],
        user_answer=user_prompt,
        score=int(round(grade.score)),
        missing_concept=missing_str,
        teacher_mode=False,
    )
    strengths_md = "\n".join(f"- {s}" for s in grade.strengths)
    missing_md = "\n".join(f"- {m}" for m in grade.missing_points)
    reply = (
        f"**[Viva Grade · {grade.score:.1f}/10]**\n\n"
        f"**Verdict:** {grade.verdict}\n\n"
        + (f"**Strengths:**\n{strengths_md}\n\n" if strengths_md else "")
        + (f"**Missing points:**\n{missing_md}\n\n" if missing_md else "")
        + f"**Follow-up:** {grade.follow_up_question}"
    )
    st.session_state.viva_messages.append({"role": "assistant", "content": reply})
    st.session_state.last_missed = {
        "topic": q["topic"],
        "question": q["question"],
        "target_claim": q["target_claim"],
        "user_answer": user_prompt,
        "missing_points": grade.missing_points,
    }
    st.session_state.pending_question = None
    st.session_state.guidance_turns = 0
    st.session_state.show_post_grade_actions = True
    st.session_state.last_failed_action = None


def _apply_explain_target(exp: Any) -> None:
    details = "\n".join(f"- {item}" for item in exp.key_details)
    deps = ", ".join(f"`{d}`" for d in exp.dependencies) if exp.dependencies else "none"
    gotchas = "\n".join(f"- {item}" for item in exp.viva_gotchas)
    body = (
        f"**[Teacher · `{exp.target}`]**\n\n"
        f"{exp.purpose}\n\n"
        + (f"**Key details:**\n{details}\n\n" if details else "")
        + f"**Dependencies:** {deps}\n\n"
        + (f"**Viva gotchas:**\n{gotchas}" if gotchas else "")
    )
    st.session_state.teacher_messages.append({"role": "assistant", "content": body})
    st.session_state.last_failed_action = None


def _queue_next_viva_question() -> None:
    topic_rows = get_topic_summary(st.session_state.project_id)
    topic_scores = {r["topic"]: float(r["avg_score"]) for r in topic_rows}
    weakest = get_weakest_claims(st.session_state.project_id, limit=10)
    claims_payload = (
        [
            {
                "claim_id": w["claim_id"],
                "topic": w["topic"],
                "claim": w["claim_text"],
                "evidence_path": w["evidence_file"],
            }
            for w in weakest
        ]
        if weakest
        else st.session_state.claims
    )
    repo_name = st.session_state.repo_name
    asked = list(st.session_state.asked_questions)

    _start_job(
        "Drafting next viva question...",
        {
            "mode": "viva",
            "kind": "next_question",
            "payload": {},
            "apply": _apply_next_viva_question,
        },
        lambda set_stage: (
            set_stage("Drafting question", "Selecting weak or untested claim"),
            generate_viva_question(repo_name, claims_payload, topic_scores, asked),
        )[-1],
    )


def _queue_debrief(missed: dict[str, Any]) -> None:
    repo_name = st.session_state.repo_name
    files = list(st.session_state.files)

    _start_job(
        "Building grounded debrief...",
        {
            "mode": "viva",
            "kind": "debrief",
            "payload": {"missed": missed},
            "apply": _apply_debrief,
        },
        lambda set_stage: (
            set_stage("Building debrief", "Citing repo evidence"),
            explain_missed_answer(
                repo_name=repo_name,
                topic=missed["topic"],
                question=missed["question"],
                target_claim=missed["target_claim"],
                user_answer=missed["user_answer"],
                missing_points=missed["missing_points"],
                files=files,
            ),
        )[-1],
    )


def _queue_guide(guide_mode: str, user_message: str) -> None:
    q = st.session_state.pending_question
    if not q:
        return
    repo_name = st.session_state.repo_name
    files = list(st.session_state.files)

    _start_job(
        "Clarifying question..." if guide_mode == "clarify" else "Walking through the question...",
        {
            "mode": "viva",
            "kind": "guide",
            "payload": {"guide_mode": guide_mode, "user_message": user_message},
            "apply": lambda guidance, gm=guide_mode: _apply_guide(gm, guidance),
        },
        lambda set_stage: (
            set_stage("Clarifying question" if guide_mode == "clarify" else "Walking through", "Checking repo files"),
            guide_viva_question(
                repo_name=repo_name,
                question=q["question"],
                target_claim=q["target_claim"],
                user_message=user_message,
                mode=guide_mode,
                files=files,
            ),
        )[-1],
    )


def _queue_viva_turn(q: dict[str, Any], user_prompt: str) -> None:
    repo_name = st.session_state.repo_name
    files = list(st.session_state.files)
    recent_history = list(st.session_state.viva_messages)
    force_clarify = _looks_like_clarification(user_prompt)

    def _worker(set_stage: Callable[[str, str], None]) -> dict[str, Any]:
        if force_clarify:
            intent = "clarify"
        else:
            set_stage("Classifying turn", "Checking intent")
            intent_obj = classify_viva_turn(
                question=q["question"],
                target_claim=q["target_claim"],
                user_message=user_prompt,
                recent_viva_history=recent_history,
            )
            intent = intent_obj.intent

        if intent == "clarify":
            set_stage("Clarifying question", "Generating plain-language hint")
            guidance = guide_viva_question(
                repo_name=repo_name,
                question=q["question"],
                target_claim=q["target_claim"],
                user_message=user_prompt,
                mode="clarify",
                files=files,
            )
            return {"intent": "clarify", "guidance": guidance}
        if intent == "walkthrough":
            set_stage("Walking through", "Checking repo evidence")
            guidance = guide_viva_question(
                repo_name=repo_name,
                question=q["question"],
                target_claim=q["target_claim"],
                user_message=user_prompt,
                mode="walkthrough",
                files=files,
            )
            return {"intent": "walkthrough", "guidance": guidance}
        if intent == "skip":
            return {"intent": "skip"}

        set_stage("Grading answer", "Comparing against repo files")
        grade = grade_answer(
            repo_name=repo_name,
            topic=q["topic"],
            question=q["question"],
            target_claim=q["target_claim"],
            user_answer=user_prompt,
            evidence_snippets=files,
        )
        return {"intent": "answer", "grade": grade}

    def _apply_turn(outcome: dict[str, Any]) -> None:
        intent = outcome["intent"]
        if intent == "clarify":
            _apply_guide("clarify", outcome["guidance"])
        elif intent == "walkthrough":
            _apply_guide("walkthrough", outcome["guidance"])
        elif intent == "skip":
            st.session_state.pending_question = None
            st.session_state.guidance_turns = 0
            st.session_state.show_post_grade_actions = True
            st.session_state.viva_messages.append({"role": "assistant", "content": "Skipped without logging a score."})
        else:
            _apply_grade(q, user_prompt, outcome["grade"])

    _start_job(
        "Checking your turn...",
        {
            "mode": "viva",
            "kind": "grade",
            "payload": {"user_prompt": user_prompt},
            "apply": _apply_turn,
        },
        _worker,
    )


def _retry_failed_action(failed: dict[str, Any]) -> None:
    kind = failed["kind"]
    payload = failed.get("payload", {})
    if kind == "next_question":
        _queue_next_viva_question()
    elif kind == "debrief":
        _queue_debrief(payload["missed"])
    elif kind == "guide":
        _queue_guide(payload["guide_mode"], payload["user_message"])
    elif kind == "grade" and st.session_state.pending_question:
        _queue_viva_turn(st.session_state.pending_question, payload["user_prompt"])
    elif kind == "teacher_chat":
        user_prompt = payload["user_prompt"]
        _start_job(
            "Thinking through the codebase...",
            {
                "mode": "teacher",
                "kind": "teacher_chat",
                "payload": {"user_prompt": user_prompt},
                "apply": lambda reply: st.session_state.teacher_messages.append({"role": "assistant", "content": reply}),
            },
            lambda set_stage: (
                set_stage("Teacher chat", "Querying repo context"),
                chat_teacher_mode(
                    repo_name=st.session_state.repo_name,
                    files=list(st.session_state.files),
                    history=list(st.session_state.teacher_messages),
                    user_message=user_prompt,
                ),
            )[-1],
        )
    elif kind == "explain_target":
        target = payload["target"]
        _start_job(
            f"Explaining {target}...",
            {
                "mode": "teacher",
                "kind": "explain_target",
                "payload": {"target": target},
                "apply": _apply_explain_target,
            },
            lambda set_stage: (
                set_stage("Explaining target", target),
                explain_code_target(
                    repo_name=st.session_state.repo_name,
                    target=target,
                    files=list(st.session_state.files),
                ),
            )[-1],
        )


st.markdown(
    """
    <style>
    .sensei-pinned-header {
        position: sticky;
        top: 2.6rem;
        z-index: 99;
        background: var(--background-color, #0e1117);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 14px;
        padding: 12px 18px;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
        backdrop-filter: blur(8px);
    }
    .sensei-brand {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .sensei-mascot {
        width: 52px;
        height: 52px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 32px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        flex-shrink: 0;
    }
    .sensei-mascot.is-busy {
        animation: senseiFloat 1.4s ease-in-out infinite;
        border-color: rgba(255, 75, 75, 0.55);
    }
    @keyframes senseiFloat {
        0%, 100% { transform: translateY(0px) rotate(-2deg); }
        50% { transform: translateY(-6px) rotate(3deg); }
    }
    .sensei-title {
        font-size: 22px;
        font-weight: 700;
        line-height: 1.15;
        margin: 0;
    }
    .sensei-sub {
        font-size: 13px;
        opacity: 0.78;
        margin-top: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Navigation")
    st.radio(
        "Mode",
        ["Viva Mode", "Teacher Mode"],
        index=0 if st.session_state.mode == "Viva Mode" else 1,
        key="sidebar_mode",
        on_change=_sync_mode_from_sidebar,
        disabled=st.session_state.busy,
    )

    st.divider()
    st.header("Repository")
    source_mode = st.radio("Source", ["Local folder", "GitHub URL"], horizontal=True, disabled=st.session_state.busy)

    if source_mode == "Local folder":
        repo_path = st.text_input("Local path", value=str(Path.cwd()), disabled=st.session_state.busy)
        gh_url = None
        gh_token = None
    else:
        gh_url = st.text_input("GitHub URL", placeholder="https://github.com/owner/repo", disabled=st.session_state.busy)
        gh_token = st.text_input("Token (optional)", type="password", disabled=st.session_state.busy)
        repo_path = None

    if st.button("Load & audit repo", type="primary", use_container_width=True, disabled=st.session_state.busy):
        if not os.getenv("GEMINI_API_KEY"):
            st.error("GEMINI_API_KEY is missing in your .env file.")
        else:
            def _load_worker(set_stage: Callable[[str, str], None]) -> dict[str, Any]:
                if source_mode == "Local folder":
                    set_stage("Reading local folder", repo_path or "")
                    files = load_local_repo(repo_path or "")
                    repo_name = Path(repo_path or "").resolve().name
                    repo_url = None
                else:
                    clean_url = (gh_url or "").strip()
                    set_stage("Fetching GitHub repo", clean_url)
                    repo_name, files = load_github_repo(clean_url, token=gh_token or None)
                    repo_url = clean_url or None

                set_stage("Parsing files", f"{len(files)} readable file(s) kept")
                if not files:
                    return {"files": [], "repo_name": repo_name, "repo_url": repo_url, "report": None}

                set_stage("Extracting claims", "Calling Gemini")
                report = extract_claims(repo_name, files)
                set_stage("Finalizing audit", f"{len(report.claims)} claims extracted")
                return {"files": files, "repo_name": repo_name, "repo_url": repo_url, "report": report}

            def _apply_load(data: dict[str, Any]) -> None:
                files = data["files"]
                repo_name = data["repo_name"]
                repo_url = data["repo_url"]
                report = data["report"]
                if not files or report is None:
                    st.session_state.last_error = "No readable text files were found after filtering."
                    return

                project_id = upsert_project(repo_name, repo_url)
                db_claims = [
                    {
                        "topic": c.topic,
                        "claim_text": c.claim,
                        "evidence_file": c.evidence_path,
                    }
                    for c in report.claims
                ]
                replace_claims(project_id, db_claims)
                saved_claims = get_claims(project_id)
                recent = get_recent_attempts(project_id, limit=10)

                st.session_state.project_id = project_id
                st.session_state.repo_name = repo_name
                st.session_state.files = files
                st.session_state.claims_summary = report.summary
                st.session_state.claims = [
                    {
                        "topic": c["topic"],
                        "claim": c["claim_text"],
                        "evidence_path": c["evidence_file"],
                    }
                    for c in saved_claims
                ] or [c.model_dump() for c in report.claims]
                intro = (
                    f"Loaded **{repo_name}** ({len(files)} files, {len(st.session_state.claims)} claims).\n\n"
                    f"{report.summary}"
                )
                st.session_state.viva_messages = [{"role": "assistant", "content": intro}]
                st.session_state.teacher_messages = [{"role": "assistant", "content": intro}]
                if recent:
                    st.session_state.viva_messages.append(
                        {
                            "role": "assistant",
                            "content": f"Restored **{len(recent)}** prior attempt(s) in SQLite topic scores.",
                        }
                    )
                st.session_state.asked_questions = []
                st.session_state.pending_question = None
                st.session_state.guidance_turns = 0
                st.session_state.last_missed = None
                st.session_state.show_post_grade_actions = False
                st.session_state.last_failed_action = None

            _start_job(
                "Reading repository and extracting claims...",
                {"mode": "viva", "kind": "load_repo", "payload": {}, "apply": _apply_load},
                _load_worker,
            )
            st.rerun()

    active_job_sidebar: _JobSlot | None = st.session_state.get("active_job")
    if st.session_state.busy and active_job_sidebar is not None:
        st.divider()
        st.subheader("Activity")
        elapsed = int(time.monotonic() - active_job_sidebar.started_at)
        detail_txt = f" — `{active_job_sidebar.detail}`" if active_job_sidebar.detail else ""
        st.info(f"**{active_job_sidebar.stage}**{detail_txt} ({elapsed}s)")
        if len(active_job_sidebar.steps) > 1:
            st.caption("\n".join(f"• {s}" for s in active_job_sidebar.steps[-5:]))
        if st.button("Pause / Stop", type="secondary", use_container_width=True, key="stop_busy_sidebar"):
            _stop_active_job()
            st.rerun()

    if st.session_state.project_id is not None:
        st.divider()
        st.subheader("Active Session")
        st.write(f"**Repo:** `{st.session_state.repo_name}`")
        st.write(f"**Files indexed:** {len(st.session_state.files)}")
        st.write(f"**Claims extracted:** {len(st.session_state.claims)}")

        summary = get_topic_summary(st.session_state.project_id)
        if summary:
            st.write("**Topic Scores**")
            for row in summary:
                st.write(f"- {row['topic']}: `{row['avg_score']}/10` ({row['attempts']}x)")

        with st.expander("Extracted Claims"):
            for claim in st.session_state.claims:
                st.markdown(f"- **{claim['topic']}** (`{claim['evidence_path']}`): {claim['claim']}")

active_job: _JobSlot | None = st.session_state.get("active_job")
mascot_cls = "sensei-mascot is-busy" if st.session_state.busy else "sensei-mascot"
status_line = (
    f"{active_job.stage} ({int(time.monotonic() - active_job.started_at)}s)"
    if st.session_state.busy and active_job is not None
    else "Practice defending your work in Viva Mode, or understand any file in Teacher Mode."
)

hdr_cols = st.columns([4, 2])
with hdr_cols[0]:
    st.markdown(
        f"""
        <div class="sensei-pinned-header">
            <div class="sensei-brand">
                <div class="{mascot_cls}">🦊</div>
                <div>
                    <div class="sensei-title">RepoSensei</div>
                    <div class="sensei-sub">{status_line}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_cols[1]:
    st.radio(
        "Mode",
        ["Viva Mode", "Teacher Mode"],
        horizontal=True,
        index=0 if st.session_state.mode == "Viva Mode" else 1,
        key="header_mode",
        on_change=_sync_mode_from_header,
        disabled=st.session_state.busy,
    )

if active_job is not None and active_job.done_event.is_set():
    meta = st.session_state.pop("active_job_meta", None) or {}
    st.session_state.active_job = None
    st.session_state.busy = False
    st.session_state.busy_label = "Working..."

    if active_job.run_id == st.session_state.run_id and not active_job.cancel_event.is_set():
        if active_job.error is not None:
            st.session_state.last_error = f"{meta.get('kind', 'job')}: {active_job.error}"
            st.session_state.last_failed_action = {
                "mode": meta.get("mode", "viva"),
                "kind": meta.get("kind", "job"),
                "payload": meta.get("payload", {}),
            }
        else:
            apply_fn = meta.get("apply")
            if callable(apply_fn):
                apply_fn(active_job.result)
            st.session_state.last_failed_action = None
    st.rerun()

if not st.session_state.files:
    st.info("Load a local folder or GitHub repository from the sidebar to start.")
    if st.session_state.busy:
        time.sleep(0.4)
        st.rerun()
    st.stop()

mode = st.session_state.mode
active_mode_key = "viva" if mode == "Viva Mode" else "teacher"
if (
    st.session_state.last_error
    and st.session_state.last_failed_action
    and st.session_state.last_failed_action.get("mode") == active_mode_key
):
    err_cols = st.columns([5, 1])
    with err_cols[0]:
        st.error(st.session_state.last_error)
    with err_cols[1]:
        if st.button("Retry", use_container_width=True, disabled=st.session_state.busy):
            _retry_failed_action(st.session_state.last_failed_action)
            st.rerun()

if mode == "Viva Mode":
    if st.session_state.pending_question:
        pq = st.session_state.pending_question
        st.info(
            f"**Active question ({pq['topic']} · {pq['difficulty']}):** {pq['question']}\n\n"
            "You can answer directly, ask a walkthrough/sub-question, or click **Explain question**."
        )
        v_bar = st.columns([1, 1, 1, 1])
        with v_bar[0]:
            if st.button("Explain question", use_container_width=True, disabled=st.session_state.busy):
                _queue_guide("clarify", "Explain this viva question in simpler words.")
                st.rerun()
        with v_bar[1]:
            if st.button("Skip question", use_container_width=True, disabled=st.session_state.busy):
                st.session_state.pending_question = None
                st.session_state.guidance_turns = 0
                st.session_state.show_post_grade_actions = True
                st.session_state.viva_messages.append({"role": "assistant", "content": "Skipped without logging a score."})
                st.rerun()
        with v_bar[2]:
            if st.session_state.guidance_turns >= 3 and st.button(
                "Show answer & next", use_container_width=True, disabled=st.session_state.busy
            ):
                _queue_debrief(
                    {
                        "topic": pq["topic"],
                        "question": pq["question"],
                        "target_claim": pq["target_claim"],
                        "user_answer": "(requested answer after walkthrough)",
                        "missing_points": ["Full grounded defense"],
                    }
                )
                st.rerun()

    st.divider()
    for msg in st.session_state.viva_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if not st.session_state.busy and not st.session_state.pending_question:
        post_cols = st.columns([1, 1, 2])
        col_idx = 0
        if st.session_state.last_missed:
            with post_cols[col_idx]:
                if st.button("Get answer / Debrief", use_container_width=True):
                    _queue_debrief(st.session_state.last_missed)
                    st.rerun()
            col_idx += 1

        with post_cols[col_idx]:
            label = "Ask first viva question" if not st.session_state.asked_questions else "Next question"
            if st.button(label, type="primary", use_container_width=True):
                _queue_next_viva_question()
                st.rerun()

    placeholder = (
        "Locked while generating..."
        if st.session_state.busy
        else (
            "Answer the question, ask for a walkthrough, or ask to clarify..."
            if st.session_state.pending_question
            else "Click Next question below (or type here)..."
        )
    )
    user_prompt = st.chat_input(placeholder, disabled=st.session_state.busy)

    if user_prompt and not st.session_state.busy:
        st.session_state.viva_messages.append({"role": "user", "content": user_prompt})
        if not st.session_state.pending_question:
            st.session_state.viva_messages.append(
                {
                    "role": "assistant",
                    "content": "Click **Next question** below first so I have an active question to grade or walk through.",
                }
            )
            st.rerun()
        else:
            _queue_viva_turn(st.session_state.pending_question, user_prompt)
            st.rerun()

else:
    file_paths = [f["path"] for f in st.session_state.files]
    t_cols = st.columns([2, 1, 1])
    with t_cols[0]:
        selected_file = st.selectbox("File to explain", file_paths, disabled=st.session_state.busy)
    with t_cols[1]:
        symbol_focus = st.text_input("Function/class (optional)", placeholder="e.g. load_local_repo", disabled=st.session_state.busy)
    with t_cols[2]:
        st.write("")
        st.write("")
        explain_clicked = st.button("Explain target", use_container_width=True, disabled=st.session_state.busy)

    if explain_clicked:
        target = f"{selected_file}::{symbol_focus.strip()}" if symbol_focus.strip() else selected_file
        _start_job(
            f"Explaining {target}...",
            {"mode": "teacher", "kind": "explain_target", "payload": {"target": target}, "apply": _apply_explain_target},
            lambda set_stage: (
                set_stage("Explaining target", target),
                explain_code_target(
                    repo_name=st.session_state.repo_name,
                    target=target,
                    files=list(st.session_state.files),
                ),
            )[-1],
        )
        st.rerun()

    st.divider()
    for msg in st.session_state.teacher_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    placeholder = "Locked while generating..." if st.session_state.busy else "Ask anything about the codebase, SQL, files, or concepts..."
    user_prompt = st.chat_input(placeholder, disabled=st.session_state.busy)
    if user_prompt and not st.session_state.busy:
        st.session_state.teacher_messages.append({"role": "user", "content": user_prompt})
        _start_job(
            "Thinking through the codebase...",
            {
                "mode": "teacher",
                "kind": "teacher_chat",
                "payload": {"user_prompt": user_prompt},
                "apply": lambda reply: st.session_state.teacher_messages.append({"role": "assistant", "content": reply}),
            },
            lambda set_stage: (
                set_stage("Teacher chat", "Querying repo context"),
                chat_teacher_mode(
                    repo_name=st.session_state.repo_name,
                    files=list(st.session_state.files),
                    history=list(st.session_state.teacher_messages),
                    user_message=user_prompt,
                ),
            )[-1],
        )
        st.rerun()

if st.session_state.busy:
    time.sleep(0.4)
    st.rerun()
