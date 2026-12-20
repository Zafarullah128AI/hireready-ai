# HireReady AI 🎯

**Turn your internship search into a system — analyze, match, track, practice, grow.**

HireReady AI is a product-style platform for students hunting internships and first
jobs. Instead of five disconnected tools, it joins the whole journey into one app:
fix your CV, find roles that actually match your skills, track every application,
practice interviews, and close your skill gaps with a concrete plan.

Built by [Zafarullah Shah](https://github.com/Zafarullah128AI) — final-year BS IT
student at Shaheed Benazir Bhutto University, after sending 11 real internship
applications in one day and feeling every pain point this app solves.

**🚀 Live:** https://hireready-ai-virid.vercel.app

| CV Analyzer | Application Tracker | Job Matching |
|---|---|---|
| ![CV Analyzer](screenshot-home.png) | ![Tracker](screenshot-tracker.png) | ![Job Matching](screenshot-jobs.png) |

## Modules

| Module | What it does |
|---|---|
| 📄 **CV Analyzer** | Upload a PDF (or paste text) → score /100 across contact & links, sections, ATS keywords, quantified results, action verbs and length, with strengths, gaps and concrete fixes. |
| 🎯 **Job Matching** | Paste your skills/profile → remote internships ranked by TF-IDF cosine similarity blended with skill coverage, showing matched vs missing skills per role. |
| 🗂️ **Application Tracker** | Add, update status, follow-up dates (+7 days), stats, CSV export. Persists in browser `localStorage` — no account, works on serverless hosting. Pre-seeded with a real 11-application search. |
| 🎤 **Interview Practice** | Mock interviewer for ML Intern / Python Developer / AI Engineer roles with feedback after every answer. |
| 🗺️ **Skill Roadmap** | Target role + current skills → readiness %, exact skill gaps, and an ordered learning plan with free resources. |

## Tech stack

- **Backend:** Python, FastAPI
- **Matching:** hand-rolled TF-IDF + cosine similarity (no heavy ML dependency,
  fast serverless cold starts)
- **CV parsing:** pypdf text extraction + heuristic scoring rubric
- **AI engine:** Google Gemini powers CV coaching feedback and interview
  replies (with a built-in heuristic fallback if the API is unreachable)
- **Frontend:** single-page vanilla HTML/CSS/JS, mobile-friendly, navy/purple theme
- **Deploy:** Vercel serverless (`api/index.py` + `vercel.json`)

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload
# open http://127.0.0.1:8000
```

Google Gemini AI engine (set your key to enable live AI replies):

```bash
export GEMINI_API_KEY=your_key_here   # never commit this
```

## Deploy to Vercel

1. Import this repo at [vercel.com/new](https://vercel.com/new) (framework preset: Other).
2. Add environment variable `GEMINI_API_KEY` in Project Settings →
   Environment Variables.
3. Deploy. `vercel.json` routes all traffic to the FastAPI app.

## Honest notes

- Job listings are a **sample dataset** of realistic remote internships; the
  matching engine is real. Production would swap in a live jobs API.
- Tracker data lives in the visitor's browser, so it is per-device by design.
- CV scoring is a transparent heuristic rubric plus Google Gemini coaching,
  not a black box.

## Roadmap

- Live job listings API + saved searches
- Accounts with cloud-synced tracker (Supabase)
- CV rewrite suggestions with before/after diff
- Voice interview practice
