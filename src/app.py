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
        "repo_name": "",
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
        "source_mode_ui": "GitHub URL",
        "viva_scope": "Entire repository",
        "_prev_viva_scope": None,
        "asked_claims_by_scope": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


def _set_mode(target_mode: str) -> None:
    if st.session_state.busy:
        return
    st.session_state.mode = target_mode
    try:
        st.query_params["mode"] = target_mode
    except Exception:
        pass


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
    project_id = st.session_state.get("project_id")
    weakest = get_weakest_claims(project_id, limit=10) if project_id is not None else []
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
            "kind": "question",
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
    st.session_state.viva_messages.append({"role": "assistant", "content": content, "kind": "debrief"})
    st.session_state.pending_question = None
    st.session_state.guidance_turns = 0
    st.session_state.last_missed = None
    st.session_state.show_post_grade_actions = True
    st.session_state.last_failed_action = None


def _apply_guide(guide_mode: str, guidance: str) -> None:
    st.session_state.guidance_turns += 1
    st.session_state.last_failed_action = None
    label = "Clarification" if guide_mode == "clarify" else "Walkthrough"
    st.session_state.viva_messages.append(
        {"role": "assistant", "content": f"**[Viva · {label}]**\n\n{guidance}", "kind": "guide"}
    )


def _apply_grade(q: dict[str, Any], user_prompt: str, grade: Any) -> None:
    project_id = st.session_state.get("project_id")
    missing_str = "; ".join(grade.missing_points)
    if project_id is not None:
        log_attempt(
            project_id=project_id,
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
    )
    st.session_state.viva_messages.append({"role": "assistant", "content": reply, "kind": "grade"})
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

def _normalize_repo_path(path: str | None) -> str:
    return (path or "").replace("\\", "/").strip()


def _viva_scope_options() -> list[str]:
    paths: set[str] = set()
    for claim in st.session_state.get("claims", []):
        p = _normalize_repo_path(claim.get("evidence_path") or claim.get("file_path"))
        if p:
            paths.add(p)
    for f in st.session_state.get("files", []):
        p = _normalize_repo_path(f.get("path") if isinstance(f, dict) else getattr(f, "path", ""))
        if p:
            paths.add(p)
    return ["Entire repository"] + sorted(paths)


def _claims_for_scope(scope: str) -> list[dict[str, Any]]:
    all_claims = list(st.session_state.get("claims", []))
    if not scope or scope == "Entire repository":
        return all_claims
    target = _normalize_repo_path(scope).lower()
    matched = [
        c for c in all_claims
        if _normalize_repo_path(c.get("evidence_path") or c.get("file_path")).lower() == target
    ]
    return matched


def _claim_key(claim: dict[str, Any]) -> str:
    topic = str(claim.get("topic") or "").strip().lower()
    text = str(claim.get("claim") or claim.get("claim_text") or "").strip().lower()
    ev = _normalize_repo_path(claim.get("evidence_path") or claim.get("file_path")).lower()
    return f"{ev}|{topic}|{text[:120]}"


def _record_asked_claim_for_scope(scope: str, q: Any) -> None:
    by_scope: dict[str, list[str]] = st.session_state.setdefault("asked_claims_by_scope", {})
    bucket = by_scope.setdefault(scope or "Entire repository", [])
    matched_id = getattr(q, "claim_id", None)
    key = str(matched_id) if matched_id is not None else f"{str(q.topic).strip().lower()}|{str(q.target_claim).strip().lower()[:120]}"
    if key not in bucket:
        bucket.append(key)

def _queue_next_viva_question() -> None:
    scope = str(st.session_state.get("viva_scope") or "Entire repository")
    project_id = st.session_state.get("project_id")
    topic_rows = get_topic_summary(project_id) if project_id is not None else []
    topic_scores = {r["topic"]: float(r["avg_score"]) for r in topic_rows}

    scoped_claims = _claims_for_scope(scope)
    if scope != "Entire repository" and not scoped_claims:
        st.session_state.viva_messages.append(
            {
                "role": "assistant",
                "content": f"No extracted claims found for `{scope}`. Switch back to **Entire repository** or pick another file.",
                "kind": "info",
            }
        )
        return

    asked_bucket = set(st.session_state.get("asked_claims_by_scope", {}).get(scope, []))
    unasked_claims = [c for c in scoped_claims if _claim_key(c) not in asked_bucket]

    # For a specific file, stop deterministically once its claims are exhausted.
    if scope != "Entire repository" and not unasked_claims:
        st.session_state.show_post_grade_actions = True
        st.session_state.viva_messages.append(
            {
                "role": "assistant",
                "content": (
                    f"You've already been quizzed on the indexed claims for `{scope}`. "
                    "Switch to **Entire repository**, choose another file, or click **Reset file** to quiz this file again."
                ),
                "kind": "info",
            }
        )
        return

    # For the whole repo, allow cycling back only after all claims have been covered.
    claims_payload = unasked_claims if unasked_claims else scoped_claims
    repo_name = str(st.session_state.get("repo_name") or "repository")
    asked = list(st.session_state.asked_questions)

    def _worker(set_stage: Callable[[str, str], None]) -> Any:
        set_stage("Drafting question", scope)
        q = generate_viva_question(repo_name, claims_payload, topic_scores, asked)
        _record_asked_claim_for_scope(scope, q)
        return q

    _start_job(
        "Drafting question...",
        {"mode": "viva", "kind": "next_question", "payload": {"scope": scope}, "apply": _apply_next_viva_question},
        _worker,
    )


def _queue_debrief(missed: dict[str, Any]) -> None:
    repo_name = str(st.session_state.get("repo_name") or "repository")
    files = list(st.session_state.files)
    missed_copy = dict(missed)

    _start_job(
        "Building debrief...",
        {"mode": "viva", "kind": "debrief", "payload": {"missed": missed_copy}, "apply": _apply_debrief},
        lambda set_stage: (
            set_stage("Building debrief"),
            explain_missed_answer(
                repo_name=repo_name,
                topic=missed_copy["topic"],
                question=missed_copy["question"],
                target_claim=missed_copy["target_claim"],
                user_answer=missed_copy["user_answer"],
                missing_points=missed_copy["missing_points"],
                files=files,
            ),
        )[-1],
    )


def _queue_guide(guide_mode: str, user_message: str) -> None:
    q = st.session_state.pending_question
    if not q:
        return
    repo_name = str(st.session_state.get("repo_name") or "repository")
    files = list(st.session_state.files)
    q_question = q["question"]
    q_claim = q["target_claim"]

    _start_job(
        "Clarifying..." if guide_mode == "clarify" else "Walking through...",
        {
            "mode": "viva",
            "kind": "guide",
            "payload": {"guide_mode": guide_mode, "user_message": user_message},
            "apply": lambda guidance, gm=guide_mode: _apply_guide(gm, guidance),
        },
        lambda set_stage: (
            set_stage("Clarifying" if guide_mode == "clarify" else "Walking through"),
            guide_viva_question(
                repo_name=repo_name,
                question=q_question,
                target_claim=q_claim,
                user_message=user_message,
                mode=guide_mode,
                files=files,
            ),
        )[-1],
    )


def _queue_viva_turn(q: dict[str, Any], user_prompt: str) -> None:
    repo_name = str(st.session_state.get("repo_name") or "repository")
    files = list(st.session_state.files)
    recent_history = list(st.session_state.viva_messages)
    force_clarify = _looks_like_clarification(user_prompt)
    q_copy = dict(q)

    def _worker(set_stage: Callable[[str, str], None]) -> dict[str, Any]:
        if force_clarify:
            intent = "clarify"
        else:
            set_stage("Classifying turn")
            intent_obj = classify_viva_turn(
                question=q_copy["question"],
                target_claim=q_copy["target_claim"],
                user_message=user_prompt,
                recent_viva_history=recent_history,
            )
            intent = intent_obj.intent

        if intent == "clarify":
            set_stage("Clarifying question")
            guidance = guide_viva_question(
                repo_name=repo_name,
                question=q_copy["question"],
                target_claim=q_copy["target_claim"],
                user_message=user_prompt,
                mode="clarify",
                files=files,
            )
            return {"intent": "clarify", "guidance": guidance}
        if intent == "walkthrough":
            set_stage("Walking through")
            guidance = guide_viva_question(
                repo_name=repo_name,
                question=q_copy["question"],
                target_claim=q_copy["target_claim"],
                user_message=user_prompt,
                mode="walkthrough",
                files=files,
            )
            return {"intent": "walkthrough", "guidance": guidance}
        if intent == "skip":
            return {"intent": "skip"}

        set_stage("Grading answer")
        grade = grade_answer(
            repo_name=repo_name,
            topic=q_copy["topic"],
            question=q_copy["question"],
            target_claim=q_copy["target_claim"],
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
            st.session_state.viva_messages.append({"role": "assistant", "content": "Skipped without logging a score.", "kind": "skip"})
        else:
            _apply_grade(q_copy, user_prompt, outcome["grade"])

    _start_job(
        "Checking turn...",
        {"mode": "viva", "kind": "grade", "payload": {"user_prompt": user_prompt}, "apply": _apply_turn},
        _worker,
    )


def _queue_teacher_chat(user_prompt: str) -> None:
    repo_name = str(st.session_state.get("repo_name") or "repository")
    files = list(st.session_state.files)
    history = list(st.session_state.teacher_messages)

    _start_job(
        "Thinking...",
        {
            "mode": "teacher",
            "kind": "teacher_chat",
            "payload": {"user_prompt": user_prompt},
            "apply": lambda reply: st.session_state.teacher_messages.append({"role": "assistant", "content": reply}),
        },
        lambda set_stage: (
            set_stage("Teacher chat"),
            chat_teacher_mode(
                repo_name=repo_name,
                files=files,
                history=history,
                user_message=user_prompt,
            ),
        )[-1],
    )


def _queue_explain_target(target: str) -> None:
    repo_name = str(st.session_state.get("repo_name") or "repository")
    files = list(st.session_state.files)

    _start_job(
        "Explaining target...",
        {"mode": "teacher", "kind": "explain_target", "payload": {"target": target}, "apply": _apply_explain_target},
        lambda set_stage: (
            set_stage("Explaining target"),
            explain_code_target(
                repo_name=repo_name,
                target=target,
                files=files,
            ),
        )[-1],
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
        _queue_teacher_chat(payload["user_prompt"])
    elif kind == "explain_target":
        _queue_explain_target(payload["target"])


active_job_for_header: _JobSlot | None = st.session_state.get("active_job")
mascot_cls = "sensei-mascot is-busy" if st.session_state.busy else "sensei-mascot"
status_line = (
    f"{active_job_for_header.stage} ({int(time.monotonic() - active_job_for_header.started_at)}s)"
    if st.session_state.busy and active_job_for_header is not None
    else "Practice defending your work in Viva Mode, or understand any file in Teacher Mode."
)
viva_is_active = st.session_state.mode == "Viva Mode"
teacher_is_active = st.session_state.mode == "Teacher Mode"

st.markdown(
    """
    <style>
    [data-testid="stHeader"] {
        background: #0e1117;
        z-index: 1000;
    }
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.2rem;
    }
    .st-key-sensei_header_bar {
        position: sticky;
        top: 2.85rem;
        z-index: 999;
        background: #121620;
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 16px;
        padding: 14px 20px;
        margin-bottom: 14px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.55);
    }
    .sensei-brand {
        display: flex;
        align-items: center;
        gap: 18px;
        min-width: 0;
    }
    .sensei-mascot {
        width: 104px;
        height: 104px;
        border-radius: 16px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 64px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.14);
        flex-shrink: 0;
        line-height: 1;
    }
    .sensei-mascot.is-busy {
        animation: senseiFloat 1.4s ease-in-out infinite;
        border-color: rgba(255, 75, 75, 0.65);
    }
    @keyframes senseiFloat {
        0%, 100% { transform: translateY(0px) rotate(-2deg); }
        50% { transform: translateY(-7px) rotate(3deg); }
    }
    .sensei-title {
        font-size: 28px;
        font-weight: 700;
        line-height: 1.15;
        margin: 0;
    }
    .sensei-sub {
        font-size: 14px;
        opacity: 0.82;
        margin-top: 6px;
    }
    [class*="st-key-hdr_mode_"] button {
        border-radius: 999px !important;
        padding: 0.5rem 1.05rem !important;
        font-weight: 700 !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
    }
    [class*="st-key-inline_explain_"] button {
        background: #1d4ed8 !important;
        color: #ffffff !important;
        border: 1px solid #3b82f6 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    [class*="st-key-inline_answer_"] button,
    [class*="st-key-inline_debrief_"] button {
        background: #b45309 !important;
        color: #ffffff !important;
        border: 1px solid #f59e0b !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    [class*="st-key-inline_skip_"] button {
        background: #334155 !important;
        color: #f8fafc !important;
        border: 1px solid #64748b !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    [class*="st-key-inline_ans_next_"] button {
        background: #0f766e !important;
        color: #ffffff !important;
        border: 1px solid #14b8a6 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }
    [class*="st-key-inline_next_"] button {
        background: #e11d48 !important;
        color: #ffffff !important;
        border: 1px solid #fb7185 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.container(key="sensei_header_bar"):
    hdr_cols = st.columns([6.4, 1.45, 1.55], vertical_alignment="center")
    with hdr_cols[0]:
        st.markdown(
            f"""
            <div class="sensei-brand">
                <div class="{mascot_cls}">🦊</div>
                <div>
                    <div class="sensei-title">RepoSensei</div>
                    <div class="sensei-sub">{status_line}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hdr_cols[1]:
        if st.button(
            "Viva Mode",
            key="hdr_mode_viva_active" if viva_is_active else "hdr_mode_viva_idle",
            type="primary" if viva_is_active else "secondary",
            disabled=st.session_state.busy,
            use_container_width=True,
        ):
            _set_mode("Viva Mode")
            st.rerun()
    with hdr_cols[2]:
        if st.button(
            "Teacher Mode",
            key="hdr_mode_teacher_active" if teacher_is_active else "hdr_mode_teacher_idle",
            type="primary" if teacher_is_active else "secondary",
            disabled=st.session_state.busy,
            use_container_width=True,
        ):
            _set_mode("Teacher Mode")
            st.rerun()

with st.sidebar:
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
            src_mode_val = source_mode
            repo_path_val = repo_path or ""
            gh_url_val = (gh_url or "").strip()
            gh_token_val = gh_token or None

            def _load_worker(set_stage: Callable[[str, str], None]) -> dict[str, Any]:
                if src_mode_val == "Local folder":
                    set_stage("Reading folder")
                    files = load_local_repo(repo_path_val)
                    repo_name = Path(repo_path_val).resolve().name
                    repo_url = None
                else:
                    set_stage("Fetching repo")
                    repo_name, files = load_github_repo(gh_url_val, token=gh_token_val)
                    repo_url = gh_url_val or None

                set_stage("Parsing files", f"{len(files)} files")
                if not files:
                    return {"files": [], "repo_name": repo_name, "repo_url": repo_url, "report": None}

                set_stage("Extracting claims")
                report = extract_claims(repo_name, files)
                set_stage("Saving audit", f"{len(report.claims)} claims")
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
                st.session_state.viva_messages = [{"role": "assistant", "content": intro, "kind": "intro"}]
                st.session_state.teacher_messages = [{"role": "assistant", "content": intro}]
                if recent:
                    st.session_state.viva_messages.append(
                        {
                            "role": "assistant",
                            "content": f"Restored **{len(recent)}** prior attempt(s) in SQLite topic scores.",
                            "kind": "info",
                        }
                    )
                st.session_state.asked_questions = []
                st.session_state.pending_question = None
                st.session_state.guidance_turns = 0
                st.session_state.last_missed = None
                st.session_state.show_post_grade_actions = False
                st.session_state.last_failed_action = None

            _start_job(
                "Loading repo...",
                {"mode": "viva", "kind": "load_repo", "payload": {}, "apply": _apply_load},
                _load_worker,
            )
            st.rerun()

    active_job_sidebar: _JobSlot | None = st.session_state.get("active_job")
    if st.session_state.busy and active_job_sidebar is not None:
        st.divider()
        st.subheader("Activity")
        elapsed = int(time.monotonic() - active_job_sidebar.started_at)
        short_stage = active_job_sidebar.stage
        if active_job_sidebar.detail:
            short_stage = f"{short_stage} · {active_job_sidebar.detail}"
        st.info(f"**{short_stage}** ({elapsed}s)")
        short_steps = [s.split(" — ")[0] for s in active_job_sidebar.steps[-3:]]
        if len(short_steps) > 1:
            st.caption(" → ".join(short_steps))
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
    scope_options = _viva_scope_options()
    current_scope = st.session_state.get("viva_scope", "Entire repository")
    if current_scope not in scope_options:
        current_scope = "Entire repository"
        st.session_state.viva_scope = current_scope

    scope_cols = st.columns([4.2, 1.3], vertical_alignment="bottom")
    with scope_cols[0]:
        selected_scope = st.selectbox(
            "Viva scope",
            options=scope_options,
            index=scope_options.index(current_scope),
            key="viva_scope_select",
            disabled=st.session_state.busy,
        )
    with scope_cols[1]:
        can_reset = selected_scope != "Entire repository"
        if st.button("Reset file", disabled=st.session_state.busy or not can_reset, use_container_width=True):
            st.session_state.setdefault("asked_claims_by_scope", {}).pop(selected_scope, None)
            st.session_state.pending_question = None
            st.session_state.guidance_turns = 0
            st.session_state.viva_messages.append(
                {"role": "assistant", "content": f"Reset asked-claim tracking for `{selected_scope}`.", "kind": "info"}
            )
            st.rerun()

    if selected_scope != st.session_state.viva_scope:
        st.session_state.viva_scope = selected_scope
        st.session_state.pending_question = None
        st.session_state.guidance_turns = 0
        st.rerun()

    last_assistant_idx = max(
        (i for i, m in enumerate(st.session_state.viva_messages) if m["role"] == "assistant"),
        default=-1,
    )
    for idx, msg in enumerate(st.session_state.viva_messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if idx == last_assistant_idx and msg["role"] == "assistant":
                if st.session_state.pending_question and msg.get("kind") in {"question", "guide"}:
                    pq = st.session_state.pending_question
                    act_cols = st.columns([1.2, 1.2, 1.1, 1.3, 1.5])
                    with act_cols[0]:
                        if st.button("Explain question", key=f"inline_explain_{idx}", disabled=st.session_state.busy):
                            _queue_guide("clarify", "Explain this viva question in simpler words.")
                            st.rerun()
                    with act_cols[1]:
                        if st.button("Get answer", key=f"inline_answer_{idx}", disabled=st.session_state.busy):
                            _queue_debrief(
                                {
                                    "topic": pq["topic"],
                                    "question": pq["question"],
                                    "target_claim": pq["target_claim"],
                                    "user_answer": "(requested grounded answer)",
                                    "missing_points": ["Full grounded defense"],
                                }
                            )
                            st.rerun()
                    with act_cols[2]:
                        if st.button("Skip question", key=f"inline_skip_{idx}", disabled=st.session_state.busy):
                            st.session_state.pending_question = None
                            st.session_state.guidance_turns = 0
                            st.session_state.show_post_grade_actions = True
                            st.session_state.viva_messages.append(
                                {"role": "assistant", "content": "Skipped without logging a score.", "kind": "skip"}
                            )
                            st.rerun()
                    if st.session_state.guidance_turns >= 3:
                        with act_cols[3]:
                            if st.button("Show answer & next", key=f"inline_ans_next_{idx}", disabled=st.session_state.busy):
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
                elif not st.session_state.busy and not st.session_state.pending_question:
                    post_cols = st.columns([1.3, 1.3, 2.4])
                    c_i = 0
                    if st.session_state.last_missed and msg.get("kind") == "grade":
                        with post_cols[c_i]:
                            if st.button("Get answer / Debrief", key=f"inline_debrief_{idx}"):
                                _queue_debrief(st.session_state.last_missed)
                                st.rerun()
                        c_i += 1
                    with post_cols[c_i]:
                        q_label = "Ask first viva question" if not st.session_state.asked_questions else "Next question"
                        if st.button(q_label, key=f"inline_next_{idx}", type="primary"):
                            _queue_next_viva_question()
                            st.rerun()

    placeholder = (
        "Locked while generating..."
        if st.session_state.busy
        else (
            "Answer the question, ask for a walkthrough, or ask to clarify..."
            if st.session_state.pending_question
            else "Click Next question on the response above (or type here)..."
        )
    )
    user_prompt = st.chat_input(placeholder, disabled=st.session_state.busy)

    if user_prompt and not st.session_state.busy:
        st.session_state.viva_messages.append({"role": "user", "content": user_prompt})
        if not st.session_state.pending_question:
            st.session_state.viva_messages.append(
                {
                    "role": "assistant",
                    "content": "Click **Next question** on the response above first so I have an active question to grade or walk through.",
                    "kind": "info",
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
        _queue_explain_target(target)
        st.rerun()

    st.divider()
    for msg in st.session_state.teacher_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    placeholder = "Locked while generating..." if st.session_state.busy else "Ask anything about the codebase, SQL, files, or concepts..."
    user_prompt = st.chat_input(placeholder, disabled=st.session_state.busy)
    if user_prompt and not st.session_state.busy:
        st.session_state.teacher_messages.append({"role": "user", "content": user_prompt})
        _queue_teacher_chat(user_prompt)
        st.rerun()

if st.session_state.busy:
    time.sleep(0.4)
    st.rerun()
