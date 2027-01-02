from __future__ import annotations
from typing import Literal
import json
import os
import random
import time
from typing import Any
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field
from requests.exceptions import ChunkedEncodingError
from urllib3.exceptions import IncompleteRead

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
FATAL_STATUS_CODES = {400, 401, 403, 404}
DEFAULT_FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]


class ClaimItem(BaseModel):
    topic: str = Field(..., description="Short topic label, e.g. 'SQLite Schema', 'API Auth'")
    claim: str = Field(..., description="Concrete claim inferred from the repo")
    evidence_path: str = Field(..., description="Relative file path backing the claim")


class ClaimsReport(BaseModel):
    summary: str
    claims: list[ClaimItem] = Field(default_factory=list)


class VivaQuestion(BaseModel):
    topic: str
    question: str
    target_claim: str
    difficulty: str = Field(default="medium")

class GradeReport(BaseModel):
    score: float = Field(..., ge=0.0, le=10.0)
    verdict: str
    missing_points: list[str] = Field(default_factory=list)
    follow_up_question: str = ""
    strengths: list[str] = Field(default_factory=list)


class CodeExplanation(BaseModel):
    target: str = Field(..., description="File path, class, or function name being explained")
    purpose: str = Field(..., description="Plain summary of what this target does")
    key_details: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    viva_gotchas: list[str] = Field(default_factory=list)


class MissedAnswerDebrief(BaseModel):
    why_it_missed: str
    grounded_explanation: str
    evidence_paths: list[str] = Field(default_factory=list)
    how_to_answer_next_time: str


def _client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return genai.Client(api_key=api_key)


def _model_candidates() -> list[str]:
    primary = os.getenv("REPOSENSEI_MODEL", "gemini-3.5-flash-lite").strip()
    configured = os.getenv("REPOSENSEI_FALLBACK_MODELS", "")
    extras = [m.strip() for m in configured.split(",") if m.strip()]

    ordered: list[str] = []
    for name in [primary, *extras, *DEFAULT_FALLBACK_MODELS]:
        if name and name not in ordered:
            ordered.append(name)
    return ordered


def _model_name() -> str:
    return _model_candidates()[0]


def _is_retryable_api_error(exc: genai_errors.APIError) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int):
        if code in FATAL_STATUS_CODES:
            return False
        if code in TRANSIENT_STATUS_CODES:
            return True

    msg = str(exc).upper()
    if "UNAVAILABLE" in msg or "503" in msg or "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return True
    if any(f"{c}" in msg for c in FATAL_STATUS_CODES):
        return False
    return False


def _generate_json(prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
    client = _client()
    candidates = _model_candidates()
    last_exc: Exception | None = None

    for model_idx, model_name in enumerate(candidates):
        retries_for_model = 2 if model_idx == 0 else 1

        for attempt in range(retries_for_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                )
                if response.parsed is not None:
                    if isinstance(response.parsed, BaseModel):
                        return response.parsed.model_dump()
                    if isinstance(response.parsed, dict):
                        return response.parsed
                raw = (response.text or "").strip()
                return json.loads(raw)

            except genai_errors.APIError as exc:
                last_exc = exc
                if not _is_retryable_api_error(exc):
                    raise
                if attempt < retries_for_model:
                    sleep_s = (1.5 * (2**attempt)) + random.uniform(0.1, 0.5)
                    time.sleep(sleep_s)
                    continue
                break

            except (ChunkedEncodingError, IncompleteRead, ConnectionError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < retries_for_model:
                    sleep_s = (1.5 * (2**attempt)) + random.uniform(0.1, 0.5)
                    time.sleep(sleep_s)
                    continue
                break

    raise RuntimeError(
        f"All Gemini model candidates failed ({candidates}). Last error: {last_exc}"
    ) from last_exc


def extract_claims(repo_name: str, files: list[dict[str, str]]) -> ClaimsReport:
    context_parts = [f"FILE: {f['path']}\n{f['content']}" for f in files]
    context = "\n\n---\n\n".join(context_parts)
    prompt = (
        "You are a strict technical code auditor preparing for a university viva.\n"
        f"Repository: {repo_name}\n"
        "Extract concrete architectural, algorithmic, data, and security claims strictly backed by the files below.\n"
        "Do not invent features not present in the code.\n\n"
        f"{context}"
    )
    data = _generate_json(prompt, ClaimsReport)
    return ClaimsReport.model_validate(data)

VIVA_QUESTION_RULES = """
You are a fair technical viva examiner evaluating genuine understanding, NOT memorization.
Rules:
- Ground every question in the target claim, evidence_path, and related claims.
- Do NOT ask for memorized counts, exact row numbers, hardcoded thresholds, or verbatim syntax.
- Rotate across these archetypes (bias toward #1 early in the session, #2-#5 as the session progresses):
  1. Code walkthrough ("in <file/function>, can you explain what this does—inputs, outputs, and role?")
  2. End-to-end flow ("walk me through how X connects to Y and why")
  3. Trade-off defense ("why this approach instead of alternative Z")
  4. Failure/assumption check ("what breaks first under real data/scale")
  5. Verification ("how do you know this stage actually works")
- Give brief, spoiler-free repo context (file/module and what that stage is responsible for) inside the question.
"""

def generate_viva_question(
    repo_name: str,
    claims: list[dict[str, Any]],
    topic_scores: dict[str, float],
    asked_questions: list[str] | None = None,
    focus_file: str | None = None,
) -> VivaQuestion:
    asked = asked_questions or []
    turn_num = len(asked) + 1

    scoped_claims = claims
    if focus_file:
        matched = [
            c for c in claims
            if focus_file.lower() in str(c.get("evidence_path", "")).lower()
            or focus_file.lower() in str(c.get("file_path", "")).lower()
        ]
        if matched:
            scoped_claims = matched

    scope_line = f"Focus strictly on file: {focus_file}\n" if focus_file else "Scope: Entire repository\n"
    prompt = (
        f"{VIVA_QUESTION_RULES}\n"
        f"Repository: {repo_name}\n"
        f"{scope_line}"
        f"Question number in this session: {turn_num}\n"
        f"Claims: {json.dumps(scoped_claims[:25], ensure_ascii=False)}\n"
        f"Topic scores (0-10, lower means weaker): {json.dumps(topic_scores, ensure_ascii=False)}\n"
        f"Already asked questions (do not repeat): {json.dumps(asked[-15:], ensure_ascii=False)}\n"
        "Pick one weak or untested topic within the active scope and generate one grounded viva question."
    )
    data = _generate_json(prompt, VivaQuestion)
    return VivaQuestion.model_validate(data)


GRADE_ANSWER_RULES = """
You are a fair, evidence-grounded technical viva grader evaluating understanding, NOT memorization.
Scoring rules:
- Grade primarily against what the question actually asked and whether the student's mental model aligns with the repo evidence.
- Treat exact counts, row numbers, filenames, or extra edge cases as BONUS grounding—do NOT list them in missing_points or lower the score if the question didn't ask for them.
- Penalize genuine contradictions with the codebase, fabricated claims presented as facts, or completely vague hand-waving that fails to answer the prompt.
- Keep strengths, missing_points, and follow_up_question concise and proportional to the question's difficulty.
"""

def grade_answer(
    repo_name: str,
    topic: str,
    question: str,
    target_claim: str,
    user_answer: str,
    evidence_snippets: list[dict[str, str]] | None = None,
) -> GradeReport:
    snippets = evidence_snippets or []
    prompt = (
        f"{GRADE_ANSWER_RULES}\n"
        f"Repository: {repo_name}\n"
        f"Topic: {topic}\n"
        f"Question: {question}\n"
        f"Target claim: {target_claim}\n"
        f"Student answer: {user_answer}\n"
        f"Code evidence: {json.dumps(snippets[:8], ensure_ascii=False)}\n"
        "Score from 0.0 to 10.0. Return a concise verdict, strengths, missing_points "
        "(only gaps relevant to the question asked)."
    )
    data = _generate_json(prompt, GradeReport)
    return GradeReport.model_validate(data)

def explain_code_target(
    repo_name: str,
    target: str,
    files: list[dict[str, str]],
    question: str | None = None,
) -> CodeExplanation:
    context_parts = [f"FILE: {f['path']}\n{f['content']}" for f in files]
    context = "\n\n---\n\n".join(context_parts)
    focus = question.strip() if question else "Explain its purpose, inputs/outputs, and role in the repo."
    prompt = (
        "You are a clear, grounded codebase tutor for RepoSensei.\n"
        f"Repository: {repo_name}\n"
        f"Target: {target}\n"
        f"Focus: {focus}\n"
        "Stick strictly to the provided files; mark anything unclear as unverified.\n\n"
        f"{context}"
    )
    data = _generate_json(prompt, CodeExplanation)
    return CodeExplanation.model_validate(data)


def explain_missed_answer(
    repo_name: str,
    topic: str,
    question: str,
    target_claim: str,
    user_answer: str,
    missing_points: list[str],
    files: list[dict[str, str]],
) -> MissedAnswerDebrief:
    context_parts = [f"FILE: {f['path']}\n{f['content']}" for f in files[:10]]
    context = "\n\n---\n\n".join(context_parts)
    prompt = (
        "You are a grounded viva teacher debriefing a student's missed answer.\n"
        f"Repository: {repo_name}\n"
        f"Topic: {topic}\n"
        f"Question: {question}\n"
        f"Target claim: {target_claim}\n"
        f"Student answer: {user_answer}\n"
        f"Missing points: {json.dumps(missing_points, ensure_ascii=False)}\n"
        "Explain why the answer fell short, walk through the actual mechanism strictly backed by the files, "
        "cite the relevant file paths, and give a concise template for defending it in a viva.\n\n"
        f"{context}"
    )
    data = _generate_json(prompt, MissedAnswerDebrief)
    return MissedAnswerDebrief.model_validate(data)

def chat_teacher_mode(
    repo_name: str,
    files: list[dict[str, str]],
    history: list[dict[str, str]],
    user_message: str,
) -> str:
    client = _client()
    context = "\n\n---\n\n".join(f"FILE: {f['path']}\n{f['content']}" for f in files[:12])
    recent = history[-8:]
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent)

    prompt = (
        "You are RepoSensei in Teacher Mode: a direct, grounded codebase tutor.\n"
        f"Repository: {repo_name}\n"
        "Rules:\n"
        "- Answer the user's exact question first (do not force a fixed template).\n"
        "- Include relevant fenced code blocks when asked or when explaining SQL/functions.\n"
        "- If the question is unrelated to the repo (e.g. general trivia), answer briefly and note it is outside the codebase.\n"
        "- Never invent files, columns, or behavior not in the provided code.\n\n"
        f"Recent chat:\n{transcript}\n\n"
        f"User question: {user_message}\n\n"
        f"Repo files:\n{context}"
    )

    last_exc: Exception | None = None
    for model_idx, model_name in enumerate(_model_candidates()):
        retries = 2 if model_idx == 0 else 1
        for attempt in range(retries + 1):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                if resp.text and resp.text.strip():
                    return resp.text.strip()
            except genai_errors.APIError as exc:
                last_exc = exc
                if not _is_retryable_api_error(exc):
                    raise
                if attempt < retries:
                    time.sleep((1.5 * (2**attempt)) + random.uniform(0.1, 0.5))
            except (ChunkedEncodingError, IncompleteRead, ConnectionError) as exc:
                last_exc = exc
                if attempt < retries:
                    time.sleep((1.5 * (2**attempt)) + random.uniform(0.1, 0.5))
    raise RuntimeError(f"Teacher chat failed: {last_exc}") from last_exc


class VivaTurnIntent(BaseModel):
    intent: Literal["answer", "clarify", "walkthrough", "skip"] = Field(
        ...,
        description=(
            "answer: student is attempting to answer the viva question; "
            "clarify: student asks for simpler wording, definitions, or what the question means; "
            "walkthrough: student wants to reason step-by-step or asks probing sub-questions before committing; "
            "skip: student wants to move on or explicitly declines to answer."
        ),
    )
    reason: str = Field(default="")


def _generate_text_with_retry(prompt: str) -> str:
    client = _client()
    candidates = _model_candidates()
    last_exc: Exception | None = None

    for model_idx, model_name in enumerate(candidates):
        retries_for_model = 2 if model_idx == 0 else 1
        for attempt in range(retries_for_model + 1):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                text = (resp.text or "").strip()
                if text:
                    return text
                raise RuntimeError(f"Empty response from model {model_name}.")
            except genai_errors.APIError as exc:
                last_exc = exc
                if not _is_retryable_api_error(exc):
                    raise
                if attempt < retries_for_model:
                    time.sleep((1.5 * (2**attempt)) + random.uniform(0.1, 0.5))
                    continue
                break
            except (ChunkedEncodingError, IncompleteRead, ConnectionError) as exc:
                last_exc = exc
                if attempt < retries_for_model:
                    time.sleep((1.5 * (2**attempt)) + random.uniform(0.1, 0.5))
                    continue
                break

    raise RuntimeError(
        f"All Gemini model candidates failed ({candidates}). Last error: {last_exc}"
    ) from last_exc


def classify_viva_turn(
    question: str,
    target_claim: str,
    user_message: str,
    recent_viva_history: list[dict[str, str]] | None = None,
) -> VivaTurnIntent:
    recent = (recent_viva_history or [])[-6:]
    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in recent)
    prompt = (
        "Classify the student's latest message during a viva exam.\n"
        f"Active question: {question}\n"
        f"Target claim: {target_claim}\n"
        f"Recent viva turns:\n{transcript}\n\n"
        f"Latest message: {user_message}\n\n"
        "Rules:\n"
        "- Choose 'clarify' if they ask to simplify, translate, define terms, or explain the question.\n"
        "- Choose 'walkthrough' if they ask sub-questions, test a hypothesis, or want to think out loud "
        "before giving their final answer.\n"
        "- Choose 'skip' if they explicitly ask to skip or pass.\n"
        "- Choose 'answer' if they are giving an actual defense/answer (even a short or weak one)."
    )
    data = _generate_json(prompt, VivaTurnIntent)
    return VivaTurnIntent.model_validate(data)


def guide_viva_question(
    repo_name: str,
    question: str,
    target_claim: str,
    user_message: str,
    mode: Literal["clarify", "walkthrough"],
    files: list[dict[str, str]],
) -> str:
    context = "\n\n---\n\n".join(f"FILE: {f['path']}\n{f['content']}" for f in files[:8])
    instruction = (
        "Restate the question in plain, everyday words and unpack any jargon, without giving the full graded answer."
        if mode == "clarify"
        else "Do a Socratic walkthrough: answer their sub-question using the repo code, then give 1-2 small checkpoints "
        "so they can assemble the final answer themselves."
    )
    prompt = (
        "You are RepoSensei helping a student mid-viva without grading them yet.\n"
        f"Repo: {repo_name}\n"
        f"Active question: {question}\n"
        f"Target claim: {target_claim}\n"
        f"Student message: {user_message}\n"
        f"Task: {instruction}\n\n"
        f"{context}"
    )
    return _generate_text_with_retry(prompt)
