from __future__ import annotations
import io
import json
import re
import zipfile
from pathlib import Path
import requests

SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "dist",
    "build",
    ".next",
    "target",
}
SKIP_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".o",
    ".obj",
    ".class",
    ".pyc",
    ".lock",
}


def _notebook_to_text(raw: str) -> str:
    data = json.loads(raw)
    parts: list[str] = []
    for cell in data.get("cells", []):
        if cell.get("cell_type") in {"code", "markdown"}:
            src = "".join(cell.get("source", []))
            if src.strip():
                parts.append(f"[{cell['cell_type']}]\n{src}")
    return "\n\n".join(parts)


def load_local_repo(repo_path: str | Path, max_chars: int = 35_000) -> list[dict[str, str]]:
    root = Path(repo_path)
    files: list[dict[str, str]] = []
    total = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() in SKIP_EXTS:
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        raw = path.read_text(encoding="utf-8", errors="ignore")
        content = _notebook_to_text(raw) if path.suffix.lower() == ".ipynb" else raw
        content = content.strip()
        if not content:
            continue
        snippet = content[:6_000]
        if total + len(snippet) > max_chars:
            break
        files.append({"path": str(path.relative_to(root)), "content": snippet})
        total += len(snippet)
    return files


def load_github_repo(
    repo_url: str,
    token: str | None = None,
    max_chars: int = 35_000,
) -> tuple[str, list[dict[str, str]]]:
    match = re.search(r"github\.com/([^/]+)/([^/#?]+)", repo_url.strip())
    if not match:
        raise ValueError("Expected a GitHub repo URL like https://github.com/owner/repo")

    owner, repo = match.group(1), match.group(2).removesuffix(".git")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    for branch in ("main", "master"):
        url = f"https://codeload.github.com/{owner}/{repo}/zip/refs/heads/{branch}"
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code == 200:
            files: list[dict[str, str]] = []
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                total = 0
                for info in sorted(zf.infolist(), key=lambda x: x.filename):
                    if info.is_dir():
                        continue
                    parts = Path(info.filename).parts
                    rel = Path(*parts[1:]) if len(parts) > 1 else Path(info.filename)
                    if rel.suffix.lower() in SKIP_EXTS:
                        continue
                    if any(part in SKIP_DIRS for part in rel.parts):
                        continue
                    raw = zf.read(info.filename).decode("utf-8", errors="ignore")
                    content = _notebook_to_text(raw) if rel.suffix.lower() == ".ipynb" else raw
                    content = content.strip()
                    if not content:
                        continue
                    snippet = content[:6_000]
                    if total + len(snippet) > max_chars:
                        break
                    files.append({"path": str(rel), "content": snippet})
                    total += len(snippet)
            return f"{owner}/{repo}", files

    raise RuntimeError(f"Could not download zipball for {owner}/{repo} (checked main and master).")
