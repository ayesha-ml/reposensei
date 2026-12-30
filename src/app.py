from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Any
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
        "run_id": 0,
        "last_error": None,
        "last_failed_action": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


def _begin_run() -> int:
    st.session_state.run_id += 1
    st.session_state.busy = True
    st.session_state.last_error = None
    return st.session_state.run_id


def _is_stale(run_id: int) -> bool:
    return run_id != st.session_state.run_id


def _finish_run(run_id: int) -> None:
    if run_id == st.session_state.run_id:
        st.session_state.busy = False


def _record_failure(run_id: int, mode_key: str, kind: str, payload: dict[str, Any], exc: Exception) -> None:
    if _is_stale(run_id):
        return
    st.session_state.busy = False
    st.session_state.last_error = f"{kind}: {exc}"
    st.session_state.last_failed_action = {
        "mode": mode_key,
        "kind": kind,
        "payload": payload,
    }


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


def _ask_next_viva_question(run_id: int) -> None:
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
    q = generate_viva_question(
        st.session_state.repo_name,
        claims_payload,
        topic_scores,
        st.session_state.asked_questions,
    )
    if _is_stale(run_id):
        return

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


def _run_debrief(run_id: int, missed: dict[str, Any]) -> None:
    debrief = explain_missed_answer(
        repo_name=st.session_state.repo_name,
        topic=missed["topic"],
        question=missed["question"],
        target_claim=missed["target_claim"],
        user_answer=missed["user_answer"],
        missing_points=missed["missing_points"],
        files=st.session_state.files,
    )
    if _is_stale(run_id):
        return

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


def _run_guide_question(run_id: int, guide_mode: str, user_message: str) -> None:
    q = st.session_state.pending_question
    if not q:
        return
    guidance = guide_viva_question(
        repo_name=st.session_state.repo_name,
        question=q["question"],
        target_claim=q["target_claim"],
        user_message=user_message,
        mode=guide_mode,  # type: ignore[arg-type]
        files=st.session_state.files,
    )
    if _is_stale(run_id):
        return

    st.session_state.guidance_turns += 1
    st.session_state.last_failed_action = None
    label = "Clarification" if guide_mode == "clarify" else "Walkthrough"
    st.session_state.viva_messages.append(
        {"role": "assistant", "content": f"**[Viva · {label}]**\n\n{guidance}"}
    )


def _run_grade_answer(run_id: int, user_prompt: str) -> None:
    q = st.session_state.pending_question
    if not q:
        return
    grade = grade_answer(
        repo_name=st.session_state.repo_name,
        topic=q["topic"],
        question=q["question"],
        target_claim=q["target_claim"],
        user_answer=user_prompt,
        evidence_snippets=st.session_state.files,
    )
    if _is_stale(run_id):
        return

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


def _run_teacher_chat(run_id: int, user_prompt: str) -> None:
    reply = chat_teacher_mode(
        repo_name=st.session_state.repo_name,
        files=st.session_state.files,
        history=st.session_state.teacher_messages,
        user_message=user_prompt,
    )
    if _is_stale(run_id):
        return
    st.session_state.teacher_messages.append({"role": "assistant", "content": reply})
    st.session_state.last_failed_action = None


def _run_explain_target(run_id: int, target: str) -> None:
    exp = explain_code_target(
        repo_name=st.session_state.repo_name,
        target=target,
        files=st.session_state.files,
    )
    if _is_stale(run_id):
        return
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


def _retry_failed_action(failed: dict[str, Any]) -> None:
    kind = failed["kind"]
    payload = failed.get("payload", {})
    mode_key = failed.get("mode", "viva")
    run_id = _begin_run()
    try:
        if kind == "next_question":
            _ask_next_viva_question(run_id)
        elif kind == "debrief":
            _run_debrief(run_id, payload["missed"])
        elif kind == "guide":
            _run_guide_question(run_id, payload["guide_mode"], payload["user_message"])
        elif kind == "grade":
            _run_grade_answer(run_id, payload["user_prompt"])
        elif kind == "teacher_chat":
            _run_teacher_chat(run_id, payload["user_prompt"])
        elif kind == "explain_target":
            _run_explain_target(run_id, payload["target"])
        _finish_run(run_id)
    except Exception as exc:
        _record_failure(run_id, mode_key, kind, payload, exc)


st.title("RepoSensei")
st.caption("Practice defending your work in Viva Mode, or understand any file in Teacher Mode.")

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
            run_id = _begin_run()
            with st.spinner("Reading repository and extracting claims..."):
                try:
                    if source_mode == "Local folder":
                        files = load_local_repo(repo_path or "")
                        repo_name = Path(repo_path or "").resolve().name
                        repo_url = None
                    else:
                        repo_name, files = load_github_repo(gh_url or "", token=gh_token or None)
                        repo_url = (gh_url or "").strip() or None

                    if _is_stale(run_id):
                        st.session_state.busy = False
                        st.stop()
                    if not files:
                        _finish_run(run_id)
                        st.warning("No readable text files were found after filtering.")
                    else:
                        report = extract_claims(repo_name, files)
                        if _is_stale(run_id):
                            st.session_state.busy = False
                            st.stop()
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
                        _finish_run(run_id)
                        st.rerun()
                except Exception as exc:
                    _record_failure(run_id, "viva", "load_repo", {}, exc)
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

if not st.session_state.files:
    st.info("Load a local folder or GitHub repository from the sidebar to start.")
    st.stop()

top_cols = st.columns([3, 1])
with top_cols[0]:
    mode = st.radio(
        "Mode",
        ["Viva Mode", "Teacher Mode"],
        horizontal=True,
        key="mode",
        disabled=st.session_state.busy,
    )
with top_cols[1]:
    if st.session_state.busy:
        if st.button("Stop response", type="secondary", use_container_width=True):
            st.session_state.run_id += 1
            st.session_state.busy = False
            st.rerun()

active_mode_key = "viva" if mode == "Viva Mode" else "teacher"
if st.session_state.last_error and st.session_state.last_failed_action and st.session_state.last_failed_action.get("mode") == active_mode_key:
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
                run_id = _begin_run()
                with st.spinner("Simplifying question..."):
                    try:
                        _run_guide_question(run_id, "clarify", "Explain this viva question in simpler words.")
                        _finish_run(run_id)
                        st.rerun()
                    except Exception as exc:
                        _record_failure(run_id, "viva", "guide", {"guide_mode": "clarify", "user_message": "Explain this viva question in simpler words."}, exc)
                        st.rerun()
        with v_bar[1]:
            if st.button("Skip question", use_container_width=True, disabled=st.session_state.busy):
                st.session_state.pending_question = None
                st.session_state.guidance_turns = 0
                st.session_state.viva_messages.append({"role": "assistant", "content": "Skipped without logging a score."})
                st.rerun()
        with v_bar[2]:
            if st.session_state.guidance_turns >= 3 and st.button("Show answer & next", use_container_width=True, disabled=st.session_state.busy):
                run_id = _begin_run()
                with st.spinner("Generating answer & next question..."):
                    try:
                        _run_debrief(
                            run_id,
                            {
                                "topic": pq["topic"],
                                "question": pq["question"],
                                "target_claim": pq["target_claim"],
                                "user_answer": "(requested answer after walkthrough)",
                                "missing_points": ["Full grounded defense"],
                            },
                        )
                        _ask_next_viva_question(run_id)
                        _finish_run(run_id)
                        st.rerun()
                    except Exception as exc:
                        _record_failure(run_id, "viva", "next_question", {}, exc)
                        st.rerun()

    st.divider()
    for msg in st.session_state.viva_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Inline post-answer actions right below the Viva chat
    if not st.session_state.pending_question and (
        st.session_state.show_post_grade_actions or not any(m["role"] == "user" for m in st.session_state.viva_messages)
    ):
        post_cols = st.columns([1, 1, 2])
        col_idx = 0
        if st.session_state.last_missed:
            with post_cols[col_idx]:
                if st.button("Get answer / Debrief", use_container_width=True, disabled=st.session_state.busy):
                    missed = st.session_state.last_missed
                    run_id = _begin_run()
                    with st.spinner("Building grounded debrief..."):
                        try:
                            _run_debrief(run_id, missed)
                            _finish_run(run_id)
                            st.rerun()
                        except Exception as exc:
                            _record_failure(run_id, "viva", "debrief", {"missed": missed}, exc)
                            st.rerun()
            col_idx += 1

        with post_cols[col_idx]:
            label = "Ask first viva question" if not st.session_state.asked_questions else "Next question"
            if st.button(label, type="primary", use_container_width=True, disabled=st.session_state.busy):
                run_id = _begin_run()
                with st.spinner("Drafting question..."):
                    try:
                        _ask_next_viva_question(run_id)
                        _finish_run(run_id)
                        st.rerun()
                    except Exception as exc:
                        _record_failure(run_id, "viva", "next_question", {}, exc)
                        st.rerun()

    placeholder = (
        "Answer the question, ask for a walkthrough, or ask to clarify..."
        if st.session_state.pending_question
        else "Click Next question below (or type here)..."
    )
    user_prompt = st.chat_input(placeholder, disabled=st.session_state.busy)

    if user_prompt:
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
            q = st.session_state.pending_question
            run_id = _begin_run()
            try:
                if _looks_like_clarification(user_prompt):
                    with st.spinner("Clarifying question..."):
                        _run_guide_question(run_id, "clarify", user_prompt)
                else:
                    with st.spinner("Checking your turn..."):
                        intent_obj = classify_viva_turn(
                            question=q["question"],
                            target_claim=q["target_claim"],
                            user_message=user_prompt,
                            recent_viva_history=st.session_state.viva_messages,
                        )
                    if _is_stale(run_id):
                        st.session_state.busy = False
                        st.stop()
                    if intent_obj.intent == "clarify":
                        with st.spinner("Clarifying question..."):
                            _run_guide_question(run_id, "clarify", user_prompt)
                    elif intent_obj.intent == "walkthrough":
                        with st.spinner("Walking through the question..."):
                            _run_guide_question(run_id, "walkthrough", user_prompt)
                    elif intent_obj.intent == "skip":
                        st.session_state.pending_question = None
                        st.session_state.guidance_turns = 0
                        st.session_state.viva_messages.append(
                            {"role": "assistant", "content": "Skipped without logging a score."}
                        )
                    else:
                        with st.spinner("Grading against repo evidence..."):
                            _run_grade_answer(run_id, user_prompt)
                _finish_run(run_id)
                st.rerun()
            except Exception as exc:
                _record_failure(run_id, "viva", "grade", {"user_prompt": user_prompt}, exc)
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
        run_id = _begin_run()
        with st.spinner(f"Explaining {target}..."):
            try:
                _run_explain_target(run_id, target)
                _finish_run(run_id)
                st.rerun()
            except Exception as exc:
                _record_failure(run_id, "teacher", "explain_target", {"target": target}, exc)
                st.rerun()

    st.divider()
    for msg in st.session_state.teacher_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask anything about the codebase, SQL, files, or concepts...", disabled=st.session_state.busy)
    if user_prompt:
        st.session_state.teacher_messages.append({"role": "user", "content": user_prompt})
        run_id = _begin_run()
        with st.spinner("Thinking through the codebase..."):
            try:
                _run_teacher_chat(run_id, user_prompt)
                _finish_run(run_id)
                st.rerun()
            except Exception as exc:
                _record_failure(run_id, "teacher", "teacher_chat", {"user_prompt": user_prompt}, exc)
                st.rerun()
