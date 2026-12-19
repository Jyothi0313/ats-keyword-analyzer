# ATS Resume & Job Description Keyword Matcher (NLP TF-IDF)

**Live Interactive Demo:** https://jyothi0313.github.io/ats-keyword-analyzer/

A full-stack **Python + NLP (TF-IDF Cosine Similarity) + SQLite + HTML/CSS/JS** application that scores resume-to-job-description alignment, extracts matched and missing domain keywords, and tracks scan history in SQLite.

## Tech Stack
- **NLP Engine:** Tokenizer, stopword filtering, IDF-weighted TF-IDF vectorization & Cosine Similarity
- **Backend & Storage:** Python (`http.server`, `sqlite3`)
- **Frontend:** Accessible HTML5/CSS3/Vanilla JS UI (`docs/index.html`, with client-side TF-IDF + `localStorage` fallback when deployed statically on GitHub Pages)
- **Tests:** `python -m unittest discover -s tests`

## Quick Start (Local Backend)
```bash
python app.py
# Open http://127.0.0.1:8082
```
