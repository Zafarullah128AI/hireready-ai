"""HireReady AI — AI-powered internship & job preparation platform.

Modules: CV Analyzer, Job Matching (TF-IDF cosine), Application Tracker
(frontend localStorage), Interview Practice, Skill Roadmap.

Works fully without any API key (heuristics + rule-based engines).
If GEMINI_API_KEY is set in the environment, CV feedback and interview
replies are enriched with Gemini; failures fall back silently.
"""
import io
import math
import os
import re
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

BASE = Path(__file__).parent
app = FastAPI(title="HireReady AI")

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODELS = [m.strip() for m in os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash-lite,gemini-flash-lite-latest").split(",") if m.strip()]


def gemini(prompt: str, max_tokens: int = 700) -> str | None:
    """Call Gemini REST API if a key is configured; try model chain; None on failure."""
    if not GEMINI_KEY:
        return None
    try:
        import requests
    except Exception:
        return None
    for model in GEMINI_MODELS:
        try:
            url = ("https://generativelanguage.googleapis.com/v1beta/models/"
                   f"{model}:generateContent")
            r = requests.post(
                url,
                headers={"x-goog-api-key": GEMINI_KEY, "Content-Type": "application/json"},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.7}},
                timeout=25,
            )
            if r.status_code != 200:
                continue
            parts = r.json()["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
            if text:
                return text
        except Exception:
            continue
    return None


# ---------------------------------------------------------------- CV Analyzer
SKILL_KEYWORDS = [
    "python", "fastapi", "flask", "django", "machine learning", "deep learning",
    "nlp", "natural language processing", "llm", "generative ai", "ai agents",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "sql",
    "javascript", "typescript", "react", "html", "css", "rest api", "git",
    "github", "docker", "aws", "azure", "data analysis", "computer vision",
    "recommender", "rag", "langchain", "prompt engineering", "chatbot",
    "mongodb", "postgresql", "mysql", "firebase", "vercel", "linux",
]
SECTION_KEYWORDS = {
    "summary": ["summary", "objective", "profile", "about"],
    "skills": ["skills", "technical skills", "technologies"],
    "projects": ["projects", "featured projects", "personal projects"],
    "experience": ["experience", "employment", "work history"],
    "education": ["education", "university", "bachelor", "bs ", "degree"],
    "certifications": ["certification", "certificate", "certified"],
}
ACTION_VERBS = [
    "built", "building", "developed", "developing", "designed", "implemented",
    "deployed", "created", "launched", "live", "improved", "reduced",
    "increased", "achieved", "led", "automated", "optimized", "delivered",
    "shipped", "trained", "engineered", "developed", "published", "released",
]


def analyze_cv_text(text: str) -> dict:
    low = text.lower()
    words = re.findall(r"[a-zA-Z][a-zA-Z+#.-]*", text)
    word_count = len(words)
    strengths, gaps, suggestions = [], [], []
    breakdown = {}

    # Contact & links (15)
    contact = 0
    if re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text):
        contact += 4
        strengths.append("Email address present")
    else:
        gaps.append("No email address found")
    if re.search(r"(\+?\d[\d\s-]{8,}\d)", text):
        contact += 3
    else:
        gaps.append("No phone number found")
    if "github.com" in low:
        contact += 4
        strengths.append("GitHub profile linked")
    else:
        gaps.append("No GitHub link — recruiters check code first")
        suggestions.append("Add your GitHub profile URL in the header")
    if "linkedin.com" in low:
        contact += 4
        strengths.append("LinkedIn profile linked")
    else:
        gaps.append("No LinkedIn link")
        suggestions.append("Add your LinkedIn URL in the header")
    breakdown["Contact & links"] = contact

    # Sections (20)
    found_sections = []
    for name, keys in SECTION_KEYWORDS.items():
        if any(k in low for k in keys):
            found_sections.append(name)
    section_score = round(20 * len(found_sections) / len(SECTION_KEYWORDS))
    breakdown["Sections"] = section_score
    if len(found_sections) >= 5:
        strengths.append(f"Well-structured: {len(found_sections)} key sections found")
    missing = [s for s in SECTION_KEYWORDS if s not in found_sections]
    for m in missing:
        gaps.append(f"Missing '{m}' section")
    if "projects" in missing:
        suggestions.append("Add a Projects section with live links — proof beats claims")
    if "certifications" in missing:
        suggestions.append("Add certifications/trainings if you have any")

    # Skills (20)
    found_skills = [s for s in SKILL_KEYWORDS if s in low]
    skill_score = min(20, len(found_skills) * 2)
    breakdown["Skills & keywords"] = skill_score
    if len(found_skills) >= 8:
        strengths.append(f"{len(found_skills)} relevant technical keywords (ATS-friendly)")
    elif len(found_skills) >= 4:
        suggestions.append("Add more specific tools/frameworks to pass ATS keyword filters")
    else:
        gaps.append("Very few technical keywords — ATS systems may filter this CV out")
        suggestions.append("List concrete skills: languages, frameworks, ML libraries, tools")

    # Quantified results (15)
    numbers = re.findall(r"\d+(?:\.\d+)?\s*(?:%|x|\+|users|views|projects|models|hours|days)?", text)
    metrics = re.findall(
        r"\d+(?:\.\d+)?\s*%|\b0\.\d+\b|hit@\d|mrr|ndcg|accuracy|f1", low
    )
    quant_score = min(15, len(metrics) * 5 + min(5, len(numbers) // 4))
    breakdown["Quantified results"] = quant_score
    if metrics:
        strengths.append("Contains measurable results/metrics")
    else:
        gaps.append("No quantified results (%, accuracy, users, speed)")
        suggestions.append("Add numbers: accuracy, users, % improvement, dataset size")

    # Action verbs & projects (15)
    verbs = [v for v in ACTION_VERBS if re.search(rf"\b{v}\b", low)]
    links = re.findall(r"https?://\S+|[\w-]+\.vercel\.app|github\.com/\S+", low)
    action_score = min(15, len(verbs) * 2 + min(5, len(links)))
    breakdown["Action verbs & proof"] = action_score
    if len(verbs) >= 5:
        strengths.append("Strong action verbs (built, deployed, shipped…)")
    else:
        suggestions.append("Start bullet points with action verbs: Built, Deployed, Improved")
    if links:
        strengths.append(f"{len(links)} project/profile link(s) included")
    else:
        gaps.append("No live project links")
        suggestions.append("Deploy projects and link them — a live demo beats a description")

    # Length & readability (15)
    if 300 <= word_count <= 900:
        length_score = 15
        strengths.append(f"Good length ({word_count} words — one strong page)")
    elif 200 <= word_count < 300 or 900 < word_count <= 1200:
        length_score = 10
        suggestions.append(f"Length is {word_count} words; aim for 350–800 (one page)")
    elif word_count < 200:
        length_score = 5
        gaps.append(f"Too short ({word_count} words) — add project details")
    else:
        length_score = 5
        gaps.append(f"Too long ({word_count} words) — recruiters scan, they don't read")
        suggestions.append("Trim to one page; keep only role-relevant detail")
    breakdown["Length & readability"] = length_score

    score = sum(breakdown.values())
    if score >= 85:
        verdict = "Excellent — interview-ready CV"
    elif score >= 70:
        verdict = "Strong — a few fixes from excellent"
    elif score >= 50:
        verdict = "Decent — needs targeted improvements"
    else:
        verdict = "Needs work — follow the suggestions below"

    return {
        "score": score,
        "verdict": verdict,
        "word_count": word_count,
        "breakdown": breakdown,
        "max_breakdown": {
            "Contact & links": 15, "Sections": 20, "Skills & keywords": 20,
            "Quantified results": 15, "Action verbs & proof": 15,
            "Length & readability": 15,
        },
        "found_skills": found_skills,
        "strengths": strengths,
        "gaps": gaps,
        "suggestions": suggestions,
    }


@app.post("/api/cv/analyze")
async def cv_analyze(file: UploadFile | None = File(None), text: str = Form("")):
    cv_text = text.strip()
    if file is not None and file.filename:
        data = await file.read()
        if file.filename.lower().endswith(".pdf"):
            try:
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(data))
                cv_text = "\n".join((p.extract_text() or "") for p in reader.pages)
            except Exception:
                return JSONResponse(
                    {"error": "Could not read that PDF. Try pasting the CV text instead."},
                    status_code=400,
                )
        else:
            cv_text = data.decode("utf-8", errors="ignore")
    if len(cv_text.strip()) < 80:
        return JSONResponse(
            {"error": "CV text is too short. Upload a PDF or paste the full CV text."},
            status_code=400,
        )
    result = analyze_cv_text(cv_text)
    ai = gemini(
        "You are a career coach reviewing a student CV for AI/ML internships. "
        "In under 120 words, give the 3 highest-impact improvements, specific "
        "to this CV. Plain text, numbered list.\n\nCV:\n" + cv_text[:6000]
    )
    result["ai_feedback"] = ai
    result["engine"] = "heuristics + Gemini" if ai else "heuristics"
    return result


# ---------------------------------------------------------------- Job Matching
# Sample dataset of realistic remote internship listings (demo data — the
# matching engine is real; swap this list for a live jobs API in production).
JOBS = [
    {"company": "RedSyntax Labs", "role": "Machine Learning Engineer Intern", "location": "Remote (Pakistan)", "stipend": "PKR 40,000/mo", "type": "Internship", "skills": ["python", "machine learning", "scikit-learn", "pandas", "fastapi", "nlp"], "desc": "Build and evaluate ML models, ship FastAPI endpoints, work with NLP pipelines."},
    {"company": "Klatch AI", "role": "Full Stack Engineer Intern", "location": "Remote (Worldwide)", "stipend": "Unstated", "type": "Internship", "skills": ["python", "javascript", "react", "fastapi", "rest api", "sql"], "desc": "Full-stack product work: React frontend, Python APIs, LLM features."},
    {"company": "Najoomi", "role": "Software Developer Intern", "location": "Remote (Pakistan)", "stipend": "PKR 35,000–50,000/mo", "type": "Internship", "skills": ["python", "javascript", "html", "css", "git", "sql"], "desc": "Paid internship building web product features with a small remote team."},
    {"company": "GainWise AI", "role": "Full Stack Developer Intern", "location": "Remote", "stipend": "Unstated", "type": "Internship", "skills": ["python", "fastapi", "react", "javascript", "llm", "rest api"], "desc": "AI product startup: FastAPI backends, React dashboards, LLM integrations."},
    {"company": "U DEVS", "role": "AI Automation Intern", "location": "Remote", "stipend": "Unstated", "type": "Internship", "skills": ["python", "llm", "ai agents", "chatbot", "rag", "langchain"], "desc": "Build LLM chatbots, RAG pipelines and automation agents for clients."},
    {"company": "FalconX Innovations", "role": "AI & Machine Learning Intern", "location": "Remote (Pakistan)", "stipend": "Unstated", "type": "Internship", "skills": ["python", "machine learning", "deep learning", "tensorflow", "data analysis"], "desc": "Applied ML projects: classification, forecasting, model deployment."},
    {"company": "Turing", "role": "ML Engineer — LLM & Agentic Evaluations", "location": "Remote (Contract)", "stipend": "USD 5/hr+", "type": "Contract", "skills": ["python", "llm", "ai agents", "prompt engineering", "machine learning"], "desc": "Evaluate LLM and agentic systems, build graders, write eval reports."},
    {"company": "Arwen Tech", "role": "Intern — Video Analytics", "location": "Islamabad / Remote", "stipend": "Stipend listed", "type": "Internship", "skills": ["python", "computer vision", "deep learning", "pytorch", "opencv"], "desc": "Video analytics: object detection, tracking, real-time inference."},
    {"company": "Khawaja Labs", "role": "Machine Learning Intern", "location": "Remote", "stipend": "Unpaid (3 months)", "type": "Internship", "skills": ["python", "machine learning", "pandas", "numpy", "scikit-learn"], "desc": "Hands-on ML training internship with mentorship and projects."},
    {"company": "The AI Lab", "role": "AI Research Scientist Intern", "location": "Remote (Worldwide)", "stipend": "Unpaid (≤15 hrs/week)", "type": "Internship", "skills": ["python", "machine learning", "deep learning", "nlp", "research"], "desc": "Research internship for students: experiments, papers, prototypes."},
    {"company": "clockwrk.io", "role": "Intern — Growth & Outreach", "location": "Remote (Pakistan)", "stipend": "Unstated", "type": "Internship", "skills": ["communication", "marketing", "research", "english"], "desc": "Outreach and marketing internship at a remote-first startup."},
    {"company": "DataNest", "role": "Data Science Intern", "location": "Remote", "stipend": "PKR 30,000/mo", "type": "Internship", "skills": ["python", "pandas", "numpy", "sql", "data analysis", "machine learning"], "desc": "EDA, dashboards and predictive models for business clients."},
    {"company": "ChatForge", "role": "Conversational AI Intern", "location": "Remote", "stipend": "USD 300/mo", "type": "Internship", "skills": ["python", "llm", "chatbot", "nlp", "fastapi", "prompt engineering"], "desc": "Build and tune customer-support chatbots with LLM APIs."},
    {"company": "VisionWorks", "role": "Computer Vision Intern", "location": "Remote", "stipend": "PKR 45,000/mo", "type": "Internship", "skills": ["python", "computer vision", "pytorch", "deep learning", "opencv"], "desc": "Image classification and detection models for retail analytics."},
    {"company": "WebCraft Studio", "role": "Frontend Developer Intern", "location": "Remote (Pakistan)", "stipend": "PKR 25,000/mo", "type": "Internship", "skills": ["html", "css", "javascript", "react", "git"], "desc": "Responsive marketing sites and dashboards in React."},
    {"company": "ApiBridge", "role": "Backend Developer Intern", "location": "Remote", "stipend": "PKR 35,000/mo", "type": "Internship", "skills": ["python", "fastapi", "postgresql", "rest api", "docker", "sql"], "desc": "Design and ship REST APIs, database schemas, auth flows."},
    {"company": "RecoLabs", "role": "Recommender Systems Intern", "location": "Remote", "stipend": "USD 400/mo", "type": "Internship", "skills": ["python", "machine learning", "recommender", "nlp", "pandas"], "desc": "Ranking and recommendation models, offline evaluation (Hit@K, NDCG)."},
    {"company": "NLPWorks", "role": "NLP Intern", "location": "Remote", "stipend": "PKR 40,000/mo", "type": "Internship", "skills": ["python", "nlp", "llm", "tensorflow", "pytorch", "text classification"], "desc": "Text classification, summarization and Urdu/English NLP."},
    {"company": "CloudNine", "role": "DevOps Intern", "location": "Remote", "stipend": "PKR 30,000/mo", "type": "Internship", "skills": ["linux", "docker", "aws", "git", "python"], "desc": "CI/CD pipelines, cloud deployments, monitoring."},
    {"company": "MobileMint", "role": "Mobile App Intern", "location": "Remote (Pakistan)", "stipend": "PKR 28,000/mo", "type": "Internship", "skills": ["javascript", "react", "firebase", "rest api", "git"], "desc": "Cross-platform mobile apps with React Native and Firebase."},
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9+#.-]*", text.lower())


def tfidf_rank(profile: str, docs: list[str]) -> list[float]:
    """Pure-Python TF-IDF cosine similarity (no sklearn dependency)."""
    doc_tokens = [tokenize(d) for d in docs]
    query_tokens = tokenize(profile)
    n = len(docs)
    df = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1
    idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def vec(tokens):
        tf = Counter(tokens)
        v = {t: (1 + math.log(c)) * idf.get(t, math.log(n + 1) + 1)
             for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    qv = vec(query_tokens)
    scores = []
    for toks in doc_tokens:
        dv = vec(toks)
        scores.append(sum(qv.get(t, 0) * w for t, w in dv.items()))
    return scores


class MatchRequest(BaseModel):
    profile: str


@app.get("/api/jobs")
def list_jobs():
    return {"jobs": JOBS, "note": "Sample dataset — matching engine is live TF-IDF."}


@app.post("/api/jobs/match")
def match_jobs(req: MatchRequest):
    profile = req.profile.strip()
    if len(profile) < 10:
        return JSONResponse({"error": "Enter your skills or paste your profile/CV text."},
                            status_code=400)
    docs = [f"{j['role']} {' '.join(j['skills'])} {j['desc']}" for j in JOBS]
    scores = tfidf_rank(profile, docs)
    low = profile.lower()
    results = []
    for job, score in zip(JOBS, scores):
        matched = [s for s in job["skills"] if s in low]
        missing = [s for s in job["skills"] if s not in low]
        # Blend TF-IDF similarity with explicit skill coverage.
        coverage = len(matched) / max(1, len(job["skills"]))
        pct = round(100 * (0.45 * min(1.0, score * 3.4) + 0.55 * coverage))
        results.append({**job, "match": min(98, pct),
                        "matched_skills": matched, "missing_skills": missing})
    results.sort(key=lambda r: r["match"], reverse=True)
    return {"results": results}


# ---------------------------------------------------------------- Interview
QUESTION_BANK = {
    "ML Intern": [
        "Tell me about yourself and why you want this ML internship.",
        "Explain overfitting to a non-technical manager. How do you prevent it?",
        "Walk me through a machine learning project you built end to end.",
        "How do you evaluate a classification model beyond accuracy?",
        "What is the difference between supervised and unsupervised learning? Give examples.",
        "Your model works in the notebook but fails in production. What do you check first?",
        "How would you handle an imbalanced dataset?",
        "Explain TF-IDF and cosine similarity — where have you used them?",
    ],
    "Python Developer": [
        "Tell me about yourself and your Python experience.",
        "What is the difference between a list and a tuple? When do you use each?",
        "Explain how FastAPI handles request validation.",
        "Walk me through a backend project you deployed. How did you handle errors?",
        "What are decorators in Python? Write the idea in words.",
        "How do you design a REST API for a to-do app?",
        "What is the GIL and when does it matter?",
        "How do you debug a slow API endpoint?",
    ],
    "AI Engineer": [
        "Tell me about yourself and the AI systems you have built.",
        "What is RAG and when would you use it instead of fine-tuning?",
        "How do you evaluate an LLM feature before shipping it?",
        "Explain how an AI agent with tool calling works, step by step.",
        "How do you reduce hallucinations in a production chatbot?",
        "What is prompt engineering, and what makes a prompt reliable?",
        "How would you design a recommendation system for a university portal?",
        "Your LLM API costs are exploding. What do you optimize first?",
    ],
}
FEEDBACK_RULES = [
    (lambda a: len(a.split()) < 30,
     "That answer is quite short. Interviewers want structure: situation, what you did, result. Aim for 60–120 words."),
    (lambda a: not re.search(r"\d", a),
     "Add a number or metric — accuracy, users, speed, dataset size. Numbers make answers believable."),
    (lambda a: not re.search(r"\b(i|my|we)\b", a.lower()),
     "Talk about YOUR contribution. Use 'I built / I decided' so the interviewer knows what you personally did."),
    (lambda a: len(a.split()) > 220,
     "Good detail, but a bit long. In a real interview, land the main point in the first 30 seconds."),
]


class InterviewRequest(BaseModel):
    role: str = "ML Intern"
    message: str = ""
    history: list[dict] = []


@app.post("/api/interview")
def interview(req: InterviewRequest):
    role = req.role if req.role in QUESTION_BANK else "ML Intern"
    bank = QUESTION_BANK[role]
    answered = max(0, sum(1 for h in req.history if h.get("from") in ("me", "user")) - (1 if req.message.strip() else 0))
    asked = answered + 1  # question currently being answered

    if req.message.strip() and req.history:
        words = req.message.split()
        letters = re.sub(r"[^a-z]", "", req.message.lower())
        vowels = sum(letters.count(v) for v in "aeiou")
        gibberish = len(words) >= 3 and letters and vowels / max(len(letters), 1) < 0.18
        current_q = bank[min(answered, len(bank) - 1)]
        if gibberish or len(words) < 5:
            feedback = ("That does not answer the question — it looks like random or "
                        "incomplete text. In a real interview this would end the round. "
                        "Answer in full sentences: what you did, how, and the result.")
            return {"reply": f"{feedback}\n\nSame question again: {current_q}",
                    "engine": "guard", "question_no": asked}
        ai = gemini(
            f"You are a rigorous interviewer for a {role} role. Question asked: \"{current_q}\"\n"
            f"Candidate answer: \"{req.message[:1500]}\"\n"
            "Judge correctness first. If the answer is wrong, irrelevant, copied feedback text, "
            "or nonsense, say so plainly and explain the correct point briefly — do NOT praise it. "
            "If it is genuinely good, name one specific strength and one improvement. "
            "Then ask exactly one new interview question, different from the current one. Plain text, max 120 words."
        )
        if ai:
            done = answered + 1 >= len(bank)
            return {"reply": ai, "engine": "Gemini", "question_no": asked + 1, "done": done}
        feedback = next((msg for rule, msg in FEEDBACK_RULES if rule(req.message)),
                        "Decent structure. Now make it specific to the question — name the concept, your project, and a result.")
        if answered + 1 >= len(bank):
            return {"reply": feedback + "\n\nThat completes this practice set. "
                    "Review your answers, tighten the weak ones, and run it again — "
                    "or switch roles for a fresh set.",
                    "engine": "rule-based", "question_no": asked, "done": True}
        return {"reply": f"{feedback}\n\nNext question: {bank[answered + 1]}",
                "engine": "rule-based", "question_no": asked + 1}

    intro = (f"Welcome to Interview Practice for {role}. "
             f"I'll ask {len(bank)} questions and give feedback after each answer. "
             f"Answer like it's real — specific, with numbers where you can.\n\n"
             f"Question 1: {bank[0]}")
    return {"reply": intro, "engine": "rule-based", "question_no": 1}


# ---------------------------------------------------------------- Roadmap
ROADMAPS = {
    "ML Intern": [
        ("Python fluency", "Functions, OOP, virtualenvs, clean code", "Python docs tutorial + CS50P (free)"),
        ("Data wrangling", "Pandas, NumPy, cleaning real messy datasets", "Kaggle Pandas course (free)"),
        ("Core ML", "Regression, classification, trees, evaluation metrics", "Andrew Ng ML Specialization (audit free)"),
        ("scikit-learn projects", "2–3 end-to-end projects with metrics", "Kaggle competitions + GitHub portfolio"),
        ("NLP basics", "TF-IDF, embeddings, text classification", "Hugging Face NLP course (free)"),
        ("Model serving", "FastAPI endpoints, deploy on Vercel/Render", "FastAPI official tutorial"),
        ("Interview prep", "Explain projects, metrics, trade-offs out loud", "HireReady Interview Practice"),
    ],
    "AI Engineer": [
        ("Python + APIs", "FastAPI, REST design, auth, error handling", "FastAPI docs + build 2 APIs"),
        ("LLM fundamentals", "Tokens, context windows, temperature, structured output", "OpenAI/Gemini API docs (free tiers)"),
        ("Prompt engineering", "Few-shot, chain-of-thought, JSON mode, evals", "Anthropic prompt engineering guide (free)"),
        ("RAG systems", "Embeddings, vector search, chunking, reranking", "LangChain / LlamaIndex docs"),
        ("AI agents", "Tool calling, planning loops, memory, guardrails", "Build an agent with real tools"),
        ("LLM evaluation", "Graders, LLM-as-judge, regression test sets", "OpenAI Evals cookbook"),
        ("Production", "Caching, cost control, logging, deployment", "Ship one public AI product"),
    ],
    "Python Developer": [
        ("Python core", "Data structures, OOP, comprehensions, typing", "CS50P + Python docs"),
        ("Web basics", "HTTP, HTML/CSS/JS enough to ship a UI", "MDN Web Docs (free)"),
        ("FastAPI", "Routing, Pydantic validation, dependency injection", "FastAPI official tutorial"),
        ("Databases", "SQL, PostgreSQL, ORMs, migrations", "PostgreSQL tutorial + SQLBolt (free)"),
        ("Testing & Git", "pytest, GitHub workflow, code review habits", "pytest docs + GitHub Skills"),
        ("Deployment", "Docker basics, Vercel/Render, environment variables", "Deploy 2 live projects"),
        ("Interview prep", "DSA basics, API design questions", "LeetCode easy set + HireReady practice"),
    ],
    "Data Scientist": [
        ("Python + SQL", "Pandas, joins, window functions", "Kaggle SQL/Pandas courses (free)"),
        ("Statistics", "Distributions, hypothesis tests, A/B testing", "StatQuest on YouTube (free)"),
        ("Visualization", "Matplotlib/Seaborn, storytelling with data", "Kaggle Data Viz course"),
        ("Machine learning", "scikit-learn pipelines, model selection", "Andrew Ng ML Specialization"),
        ("Experimentation", "Metrics design, bias, leakage pitfalls", "Google ML Crash Course (free)"),
        ("Portfolio", "3 case studies with business framing", "Kaggle + GitHub write-ups"),
        ("Interview prep", "SQL drills, case questions, project walkthroughs", "HireReady Interview Practice"),
    ],
}
ROLE_SKILL_MAP = {
    "ML Intern": ["python", "pandas", "numpy", "scikit-learn", "machine learning", "nlp", "fastapi", "sql", "git"],
    "AI Engineer": ["python", "fastapi", "llm", "ai agents", "rag", "langchain", "prompt engineering", "rest api", "docker"],
    "Python Developer": ["python", "fastapi", "sql", "postgresql", "rest api", "git", "docker", "html", "css", "javascript"],
    "Data Scientist": ["python", "sql", "pandas", "numpy", "data analysis", "machine learning", "scikit-learn", "git"],
}


class RoadmapRequest(BaseModel):
    role: str = "ML Intern"
    skills: str = ""


@app.post("/api/roadmap")
def roadmap(req: RoadmapRequest):
    role = req.role if req.role in ROADMAPS else "ML Intern"
    low = req.skills.lower()
    required = ROLE_SKILL_MAP[role]
    have = [s for s in required if s in low]
    missing = [s for s in required if s not in low]
    readiness = round(100 * len(have) / max(1, len(required)))
    steps = []
    for i, (title, detail, resource) in enumerate(ROADMAPS[role], 1):
        steps.append({"step": i, "title": title, "detail": detail,
                      "resource": resource, "weeks": "1–2 weeks"})
    return {"role": role, "readiness": readiness, "have": have,
            "missing": missing, "steps": steps,
            "total_weeks": f"{len(steps) * 1}–{len(steps) * 2} weeks part-time"}


@app.get("/api/health")
def health():
    return {"status": "ok", "app": "HireReady AI",
            "gemini": bool(GEMINI_KEY), "jobs": len(JOBS)}


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")
