from __future__ import annotations
import json
import os
from typing import Any
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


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
    follow_up_question: str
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


def _model_name() -> str:
    return os.getenv("REPOSENSEI_MODEL", "gemini-2.5-flash")


def _generate_json(prompt: str, schema: type[BaseModel]) -> dict[str, Any]:
    client = _client()
    response = client.models.generate_content(
        model=_model_name(),
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.2,
        ),
    )
    if response.parsed is not None:
        if isinstance(response.parsed, BaseModel):
            return response.parsed.model_dump()
        if isinstance(response.parsed, dict):
            return response.parsed
    raw = (response.text or "").strip()
    return json.loads(raw)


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


def generate_viva_question(
    repo_name: str,
    claims: list[dict[str, Any]],
    topic_scores: dict[str, float],
    asked_questions: list[str] | None = None,
) -> VivaQuestion:
    asked = asked_questions or []
    prompt = (
        "You are an adversarial viva examiner for RepoSensei.\n"
        f"Repository: {repo_name}\n"
        f"Claims: {json.dumps(claims[:25], ensure_ascii=False)}\n"
        f"Topic scores (0-10, lower means weaker): {json.dumps(topic_scores, ensure_ascii=False)}\n"
        f"Already asked questions (do not repeat): {json.dumps(asked[-15:], ensure_ascii=False)}\n"
        "Pick one weak or untested topic and ask a sharp, specific viva question that tests real understanding, "
        "edge cases, trade-offs, or failure modes."
    )
    data = _generate_json(prompt, VivaQuestion)
    return VivaQuestion.model_validate(data)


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
        "You are an adversarial but fair viva grader.\n"
        f"Repository: {repo_name}\n"
        f"Topic: {topic}\n"
        f"Question: {question}\n"
        f"Target claim: {target_claim}\n"
        f"Student answer: {user_answer}\n"
        f"Code evidence: {json.dumps(snippets[:8], ensure_ascii=False)}\n"
        "Score from 0.0 to 10.0. Penalize hand-waving, unverified claims, and missed edge cases. "
        "Give a concise verdict, concrete missing_points, strengths, and one sharp follow_up_question."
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
