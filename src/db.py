from __future__ import annotations
import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB = Path("data/reposensei.db")

def get_conn(db_path: Path=DEFAULT_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory=sqlite3.Row
    return conn

def init_db(db_path: Path=DEFAULT_DB)->None:
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            create table if not exists projects(
                id integer primary key autoincrement,
                name text unique not null,
                repo_url text,
                created_at text default current_timestamp
            );

            create table if not exists claims(
                id integer primary key autoincrement,
                project_id integer not null,
                topic text not null,
                claim_text text not null,
                evidence_file text not null,
                foreign key (project_id) references projects(id)
            );

            create table if not exists topic_scores(
                id integer primary key autoincrement,
                project_id integer not null,
                claim_id integer,
                topic text not null,
                question text not null,
                user_answer text not null,
                score integer not null,
                missing_concept text,
                teacher_mode integer default 0,
                created_at text default current_timestamp,
                foreign key (project_id) references projects(id)
            );
            """
        )

# adds a new repo to projects or updates its url if it is already there, then returns its id
def upsert_project(name: str, repo_url:str | None, db_path: Path=DEFAULT_DB) -> int:
    with get_conn(db_path) as conn:
        conn.execute(
            """
                insert into projects(name,repo_url) values(?,?)
                on conflict(name) do
                update set repo_url = coalesce(excluded.repo_url,projects.repo_url)
            """,
            (name,repo_url),
        )
        row=conn.execute("select id from projects where name = ?",(name,)).fetchone()
        return int(row["id"])

# clears out old claims for a project and inserts the fresh list extracted during re-indexing
def replace_claims(project_id: int, claims: list[dict[str, str]], db_path: Path = DEFAULT_DB) -> None:
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM claims WHERE project_id = ?", (project_id,))
        conn.executemany(
            "INSERT INTO claims (project_id, topic, claim_text, evidence_file) VALUES (?, ?, ?, ?)",
            [
                (project_id, c["topic"], c["claim_text"], c["evidence_file"])
                for c in claims
            ],
        )

# ranks a project's claims from lowest avg score to highest, also factoring fewest attempts first
def get_weakest_claims(project_id: int, limit: int = 5, db_path: Path = DEFAULT_DB) -> list[dict[str, Any]]:
    """Return claims ordered by lowest average score first, breaking ties by fewest attempts."""
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                c.id AS claim_id,
                c.topic,
                c.claim_text,
                c.evidence_file,
                COALESCE(AVG(t.score), 0.0) AS avg_score,
                COUNT(t.id) AS attempts
            FROM claims c
            LEFT JOIN topic_scores t ON c.project_id = t.project_id AND c.topic = t.topic
            WHERE c.project_id = ?
            GROUP BY c.id
            ORDER BY avg_score ASC, attempts ASC, c.id ASC
            LIMIT ?
            """,
            (project_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]

# saves a graded attempt
def log_attempt(project_id: int,claim_id: int | None,topic: str,
    question: str,user_answer: str,score: int,missing_concept: str,
    teacher_mode: bool,db_path: Path = DEFAULT_DB,) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO topic_scores(project_id, claim_id, topic, question, user_answer, score, missing_concept, teacher_mode)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                claim_id,
                topic,
                question,
                user_answer,
                score,
                missing_concept,
                1 if teacher_mode else 0,
            ),
        )

# groups past attempts by topic to compute avg scores and counts for the sidebar tracker
def get_topic_summary(project_id: int, db_path: Path = DEFAULT_DB) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT topic,ROUND(AVG(score), 2) AS avg_score,
            COUNT(*) AS attempts
            FROM topic_scores WHERE project_id = ?
            GROUP BY topic
            ORDER BY avg_score ASC
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]

def get_claims(project_id: int, db_path: Path = DEFAULT_DB) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, project_id, topic, claim_text, evidence_file
            FROM claims
            WHERE project_id = ?
            ORDER BY id ASC
            """,
            (project_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_recent_attempts(
    project_id: int,
    limit: int = 20,
    db_path: Path = DEFAULT_DB,
) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, claim_id, topic, question, user_answer, score, missing_concept, teacher_mode, created_at
            FROM topic_scores
            WHERE project_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (project_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]
