# RepoSensei

An AI viva & interview coach that reads your GitHub repo, grills you with project-specific questions, grades your answers, and explains concepts when you're stuck. Tracks your weakest topics to adapt future sessions.

## Architecture
- `src/parser.py` — Fetches public GitHub repos (zipball) or local folders and extracts `.py`, `.sql`, `.md`, and `.ipynb` content.
- `src/db.py` — SQLite adaptive memory (`projects`, `claims`, `topic_scores`) and weak-topic prioritization.
- `src/agents.py` — Structured-output Reader, Interviewer, Grader, and Teacher agents via `google-genai`.
- `src/app.py` — Streamlit UI with mascot mood states, chat grilling loop, and topic mastery view.
- `tests/test_db.py` — Unit tests for database initialization and adaptive ordering.
