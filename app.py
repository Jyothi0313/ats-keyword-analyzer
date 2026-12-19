"""
ATS Resume & Job Description Keyword Matcher (NLP + TF-IDF Cosine Similarity)
Author: Jyothi PB
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_DB = BASE_DIR / "scans.db"

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "can", "may", "might", "must", "shall", "this", "that", "these", "those",
    "we", "you", "your", "our", "they", "their", "it", "its", "if", "not", "no",
    "also", "into", "about", "using", "across", "work", "working", "role", "team",
}

CURATED_SKILLS = {
    "python", "java", "sql", "mysql", "html", "css", "javascript", "git", "github",
    "nlp", "ai", "genai", "machine", "learning", "analytics", "data", "excel",
    "seo", "sem", "canva", "reels", "social", "media", "marketing", "content",
    "copywriting", "strategy", "research", "crm", "meta", "ads", "figma", "api",
    "rest", "sqlite", "oop", "dbms", "algorithms", "communication",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9+#\.]{2,}", text.lower())
    return [t.strip(".") for t in tokens if t.strip(".") and t.strip(".") not in STOPWORDS]


def compute_tfidf_cosine(doc_a: str, doc_b: str) -> float:
    toks_a = tokenize(doc_a)
    toks_b = tokenize(doc_b)
    if not toks_a or not toks_b:
        return 0.0

    tf_a = Counter(toks_a)
    tf_b = Counter(toks_b)
    vocab = set(tf_a.keys()) | set(tf_b.keys())

    # Smooth IDF across the two-document corpus + global length normalization
    idf = {}
    for term in vocab:
        df = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        idf[term] = math.log((2 + 1) / (df + 1)) + 1.0

    vec_a = {t: (tf_a[t] / len(toks_a)) * idf[t] for t in vocab if t in tf_a}
    vec_b = {t: (tf_b[t] / len(toks_b)) * idf[t] for t in vocab if t in tf_b}

    dot = sum(vec_a.get(t, 0.0) * vec_b.get(t, 0.0) for t in vocab)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return round((dot / (norm_a * norm_b)) * 100.0, 2)


def analyze_match(resume_text: str, jd_text: str) -> dict[str, Any]:
    res_tokens = set(tokenize(resume_text))
    jd_counts = Counter(tokenize(jd_text))
    if not res_tokens or not jd_counts:
        raise ValueError("Both resume text and job description text are required.")

    # Prioritize curated skills + frequent JD terms
    jd_important = sorted(
        jd_counts.keys(),
        key=lambda t: (1 if t in CURATED_SKILLS else 0, jd_counts[t], len(t)),
        reverse=True,
    )[:30]

    matched = [kw for kw in jd_important if kw in res_tokens]
    missing = [kw for kw in jd_important if kw not in res_tokens]

    cosine_pct = compute_tfidf_cosine(resume_text, jd_text)
    coverage_pct = round((len(matched) / max(1, len(jd_important))) * 100.0, 2)
    blended_score = round(0.55 * coverage_pct + 0.45 * cosine_pct, 2)

    suggestions = []
    if missing[:5]:
        suggestions.append(f"Add missing high-signal keywords where truthful: {', '.join(missing[:5])}.")
    if blended_score < 60:
        suggestions.append("Tailor your top 2 project bullets to mirror the job description verbs and tools.")
    else:
        suggestions.append("Strong keyword alignment! Quantify 1-2 project outcomes with clear metrics.")

    return {
        "match_score_pct": blended_score,
        "cosine_similarity_pct": cosine_pct,
        "keyword_coverage_pct": coverage_pct,
        "matched_keywords": matched[:15],
        "missing_keywords": missing[:15],
        "suggestions": suggestions,
    }


def init_db(db_path: Path = DEFAULT_DB) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_title TEXT NOT NULL,
            company TEXT NOT NULL,
            match_score_pct REAL NOT NULL,
            cosine_similarity_pct REAL NOT NULL,
            keyword_coverage_pct REAL NOT NULL,
            matched_keywords TEXT NOT NULL,
            missing_keywords TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )
    conn.commit()
    return conn


def save_scan(conn: sqlite3.Connection, job_title: str, company: str, result: dict[str, Any]) -> dict[str, Any]:
    cur = conn.execute(
        """
        INSERT INTO scans
        (job_title, company, match_score_pct, cosine_similarity_pct, keyword_coverage_pct, matched_keywords, missing_keywords)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            job_title.strip() or "Untitled Role",
            company.strip() or "Target Company",
            result["match_score_pct"],
            result["cosine_similarity_pct"],
            result["keyword_coverage_pct"],
            json.dumps(result["matched_keywords"]),
            json.dumps(result["missing_keywords"]),
        ),
    )
    conn.commit()
    out = dict(result)
    out["id"] = cur.lastrowid
    return out


def list_scans(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM scans ORDER BY id DESC LIMIT 25").fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["matched_keywords"] = json.loads(d["matched_keywords"])
        d["missing_keywords"] = json.loads(d["missing_keywords"])
        items.append(d)
    return items


def make_handler(conn: sqlite3.Connection, static_dir: Path = STATIC_DIR):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: Any) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/history":
                self._send_json(HTTPStatus.OK, {"scans": list_scans(conn)})
                return
            rel = "index.html" if parsed.path in ("/", "") else parsed.path.lstrip("/")
            target = (static_dir / rel).resolve()
            if not str(target).startswith(str(static_dir.resolve())) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            ctype = "text/html; charset=utf-8" if target.suffix == ".html" else "text/plain; charset=utf-8"
            content = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/analyze":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                result = analyze_match(str(payload.get("resume_text", "")), str(payload.get("jd_text", "")))
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            saved = save_scan(
                conn,
                str(payload.get("job_title", "Untitled Role")),
                str(payload.get("company", "Target Company")),
                result,
            )
            self._send_json(HTTPStatus.OK, saved)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def run_server(port: int = 8082) -> None:
    conn = init_db()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(conn))
    print(f"ATS Keyword Analyzer running on http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run_server()
