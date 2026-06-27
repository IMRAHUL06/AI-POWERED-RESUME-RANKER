"""
ranker.py
----------
Core NLP engine for the AI-Powered Resume Ranker.

Pipeline:
    1. Extract raw text from PDF resumes
    2. Preprocess text with spaCy (lemmatization + stopword removal)
    3. Vectorize Job Description + Resume with TF-IDF
    4. Score each resume using 3 weighted signals:
         - Cosine Similarity (TF-IDF)            -> 50%
         - Skill Match Score                     -> 30%
              (predefined skill-list overlap blended with
               general keyword-frequency overlap)
         - Experience Match Score                -> 20%
              (years-of-experience match blended with
               experience/action-keyword overlap)
    5. Convert to a 0-100% Final Score, sort, and label the match quality
"""

import os
import re
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------------------------------------------------------
# Optional spaCy setup (falls back gracefully if spaCy / model isn't installed
# so the app never crashes -- but for full NLP quality, install spaCy and run:
#   python -m spacy download en_core_web_sm
# ----------------------------------------------------------------------------
SPACY_AVAILABLE = False
nlp = None
try:
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
        SPACY_AVAILABLE = True
    except OSError:
        # spaCy imported fine, but the en_core_web_sm model isn't downloaded
        SPACY_AVAILABLE = False
except Exception as exc:
    # Catches ImportError AND environment-level failures (e.g. a NumPy/thinc
    # binary ABI mismatch such as "numpy.dtype size changed..."). Either way,
    # we fall back to the regex preprocessor below instead of crashing the app.
    print(f"[ranker] spaCy unavailable, using fallback preprocessing. Reason: {exc}")
    SPACY_AVAILABLE = False

# Lightweight fallback stopword list, only used if spaCy model is unavailable
_FALLBACK_STOPWORDS = set("""
a an the and or but if while is are was were be been being to of in on at for
with as by from this that these those it its he she they we you i my your his
her their our which who whom whose what when where why how not no nor so than
then there here also into over under again further once more most other some
such only own same can will just don should now did do does have has had having
about above after before between both during each few all any
""".split())


# ----------------------------------------------------------------------------
# Master reference lists used for skill & experience matching
# ----------------------------------------------------------------------------
MASTER_SKILLS = sorted(set([
    # Programming / Technical
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "nosql",
    "html", "css", "react", "react.js", "angular", "vue", "node.js", "django",
    "flask", "spring", "rest api", "graphql", "git", "github", "linux", "bash",
    "docker", "kubernetes", "aws", "azure", "gcp", "cloud computing", "ci/cd",
    "devops", "microservices", "agile", "scrum", "jira", "testing", "selenium",
    "automation", "networking", "cybersecurity", "firewall", "encryption",
    # Data / AI
    "machine learning", "deep learning", "data science", "data analysis",
    "data visualization", "data engineering", "natural language processing",
    "nlp", "computer vision", "tensorflow", "pytorch", "keras", "scikit-learn",
    "pandas", "numpy", "big data", "hadoop", "spark", "etl", "tableau",
    "power bi", "excel", "statistics", "r programming", "matlab", "sas",
    "data mining", "predictive modeling", "a/b testing", "data warehousing",
    # Design / Product
    "ui/ux", "figma", "adobe photoshop", "adobe illustrator", "wireframing",
    "prototyping", "user research", "product management", "product design",
    # Business / Soft skills
    "communication", "leadership", "teamwork", "problem solving",
    "critical thinking", "time management", "project management",
    "negotiation", "presentation", "public speaking", "adaptability",
    "creativity", "decision making", "conflict resolution", "mentoring",
    "stakeholder management", "strategic planning", "customer service",
    # Domain specific
    "marketing", "seo", "sem", "content writing", "social media marketing",
    "sales", "business development", "accounting", "finance", "budgeting",
    "financial analysis", "sap", "erp", "salesforce", "crm", "six sigma",
    "supply chain management", "human resources", "recruitment", "payroll",
    "training and development", "operations management", "quality assurance",
    "microsoft office", "powerpoint", "word", "outlook",
]))

# Action / responsibility verbs commonly used to describe work experience
EXPERIENCE_KEYWORDS = sorted(set([
    "managed", "led", "developed", "designed", "implemented", "coordinated",
    "analyzed", "supervised", "executed", "delivered", "achieved", "improved",
    "increased", "reduced", "optimized", "built", "created", "launched",
    "established", "trained", "mentored", "collaborated", "negotiated",
    "presented", "researched", "automated", "deployed", "maintained",
    "architected", "directed", "organized", "facilitated", "streamlined",
    "spearheaded", "owned", "drove", "experience", "internship", "experienced",
]))

YEARS_PATTERN = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:years|year|yrs|yr)\b", re.IGNORECASE
)


# ----------------------------------------------------------------------------
# Step 1: PDF text extraction
# ----------------------------------------------------------------------------
def extract_text_from_pdf(file_path):
    """Extract raw text from a PDF resume. Tries pypdf first, then PyPDF2."""
    text = ""
    try:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception:
        try:
            import PyPDF2
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception as exc:
            print(f"[ranker] Could not extract text from {file_path}: {exc}")
    return text.strip()


# ----------------------------------------------------------------------------
# Step 2: Preprocessing (spaCy lemmatization + stopword removal)
# ----------------------------------------------------------------------------
def preprocess_text(text):
    """Clean + lemmatize text. Uses spaCy when available, else a regex fallback."""
    if not text:
        return ""

    text = text.lower()
    # Keep letters, numbers, +, #, . and / (so "c++", "c#", "node.js" survive)
    text = re.sub(r"[^a-z0-9\+\#\./\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if SPACY_AVAILABLE:
        doc = nlp(text)
        tokens = [
            token.lemma_ for token in doc
            if not token.is_stop and not token.is_punct
            and not token.is_space and len(token.text) > 1
        ]
        return " ".join(tokens)

    tokens = [t for t in text.split() if t not in _FALLBACK_STOPWORDS and len(t) > 1]
    return " ".join(tokens)


# ----------------------------------------------------------------------------
# Step 3 + 4a: TF-IDF Vectorization + Cosine Similarity
# ----------------------------------------------------------------------------
def compute_cosine_similarity_score(jd_clean, resume_clean):
    """Returns a 0-1 cosine similarity score between JD and resume (TF-IDF)."""
    if not jd_clean or not resume_clean:
        return 0.0
    try:
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([jd_clean, resume_clean])
        score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(max(0.0, min(score, 1.0)))
    except ValueError:
        return 0.0


# ----------------------------------------------------------------------------
# Step 4b: Skill matching (skill-list overlap + keyword-frequency overlap)
# ----------------------------------------------------------------------------
def extract_required_skills(jd_raw_lower):
    """Find which master skills are explicitly mentioned in the JD."""
    found = set()
    for skill in MASTER_SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, jd_raw_lower):
            found.add(skill)
    return found


def _keyword_frequency_overlap(jd_clean, resume_clean, top_n=25):
    """
    Keyword-frequency matching: take the most frequent meaningful terms in the
    JD and measure what proportion of their occurrences are echoed in the
    resume. Returns a 0-1 score.
    """
    jd_tokens = [t for t in jd_clean.split() if len(t) > 2]
    if not jd_tokens:
        return 0.0

    jd_freq = Counter(jd_tokens)
    top_keywords = [w for w, _ in jd_freq.most_common(top_n)]
    if not top_keywords:
        return 0.0

    resume_tokens = set(resume_clean.split())
    matched = sum(1 for kw in top_keywords if kw in resume_tokens)
    return matched / len(top_keywords)


def compute_skill_match_score(jd_raw, jd_clean, resume_raw, resume_clean):
    """
    Blends:
      - 60% explicit skill-list overlap (skills required by JD that appear in resume)
      - 40% general keyword-frequency overlap (top JD keywords echoed in resume)
    Returns (score 0-1, matched_skills, missing_skills)
    """
    jd_lower = jd_raw.lower()
    resume_lower = resume_raw.lower()

    required_skills = extract_required_skills(jd_lower)

    if required_skills:
        matched_skills = set()
        for skill in required_skills:
            pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
            if re.search(pattern, resume_lower):
                matched_skills.add(skill)
        missing_skills = required_skills - matched_skills
        direct_score = len(matched_skills) / len(required_skills)
    else:
        # JD didn't mention any skills from our master list -> rely fully on
        # keyword-frequency overlap below.
        matched_skills, missing_skills = set(), set()
        direct_score = None

    keyword_score = _keyword_frequency_overlap(jd_clean, resume_clean)

    if direct_score is None:
        final_skill_score = keyword_score
    else:
        final_skill_score = (0.6 * direct_score) + (0.4 * keyword_score)

    return final_skill_score, matched_skills, missing_skills


# ----------------------------------------------------------------------------
# Step 4c: Experience matching (years-of-experience + action-keyword overlap)
# ----------------------------------------------------------------------------
def _max_years_mentioned(text):
    matches = YEARS_PATTERN.findall(text)
    years = [int(m) for m in matches]
    return max(years) if years else None


def compute_experience_match_score(jd_raw, resume_raw):
    """
    Blends:
      - 50% years-of-experience match (candidate years vs. required years)
      - 50% experience/action-keyword overlap between JD and resume
    Returns (score 0-1, candidate_years, required_years)
    """
    required_years = _max_years_mentioned(jd_raw)
    candidate_years = _max_years_mentioned(resume_raw)

    if required_years:
        if candidate_years is not None:
            years_score = min(candidate_years / required_years, 1.0)
        else:
            # No explicit year count found in resume, but give partial credit
            # if the resume at least references relevant experience keywords.
            resume_lower_has_exp = any(
                kw in resume_raw.lower() for kw in ("experience", "intern", "worked")
            )
            years_score = 0.35 if resume_lower_has_exp else 0.0
    else:
        # JD doesn't specify a required number of years -> neutral baseline
        years_score = 0.7

    jd_lower = jd_raw.lower()
    resume_lower = resume_raw.lower()
    jd_exp_keywords = [kw for kw in EXPERIENCE_KEYWORDS if kw in jd_lower]
    if jd_exp_keywords:
        matched = sum(1 for kw in jd_exp_keywords if kw in resume_lower)
        keyword_overlap_score = matched / len(jd_exp_keywords)
    else:
        # Fall back to checking general presence of any experience verbs
        matched = sum(1 for kw in EXPERIENCE_KEYWORDS if kw in resume_lower)
        keyword_overlap_score = min(matched / 8, 1.0)

    final_exp_score = (0.5 * years_score) + (0.5 * keyword_overlap_score)
    return final_exp_score, candidate_years, required_years


# ----------------------------------------------------------------------------
# Match quality labels
# ----------------------------------------------------------------------------
def get_match_label(percentage):
    if percentage >= 90:
        return "Excellent Match"
    elif percentage >= 75:
        return "Good Match"
    elif percentage >= 50:
        return "Average Match"
    else:
        return "Low Match"


def get_label_class(label):
    """CSS class hook used by the templates to color-code the badge."""
    return {
        "Excellent Match": "label-excellent",
        "Good Match": "label-good",
        "Average Match": "label-average",
        "Low Match": "label-low",
    }.get(label, "label-low")


# ----------------------------------------------------------------------------
# Main entry point: rank a batch of resumes against a job description
# ----------------------------------------------------------------------------
def rank_resumes(resume_paths, job_description):
    """
    resume_paths: list of absolute file paths to PDF resumes
    job_description: raw job description text

    Returns a list of result dicts, sorted by score descending, each with a
    'rank' key assigned (1 = best match).
    """
    jd_raw = job_description.strip()
    jd_clean = preprocess_text(jd_raw)

    results = []

    for path in resume_paths:
        filename = os.path.basename(path)
        raw_text = extract_text_from_pdf(path)

        if not raw_text:
            results.append({
                "filename": filename,
                "score": 0.0,
                "label": "Low Match",
                "label_class": "label-low",
                "cosine_similarity": 0.0,
                "skill_match": 0.0,
                "experience_match": 0.0,
                "matched_skills": [],
                "missing_skills": [],
                "candidate_years": None,
                "required_years": None,
                "error": "Could not extract text from this PDF (it may be a scanned image).",
            })
            continue

        resume_clean = preprocess_text(raw_text)

        cosine_score = compute_cosine_similarity_score(jd_clean, resume_clean)
        skill_score, matched_skills, missing_skills = compute_skill_match_score(
            jd_raw, jd_clean, raw_text, resume_clean
        )
        exp_score, candidate_years, required_years = compute_experience_match_score(
            jd_raw, raw_text
        )

        # ---- Final Score formula ----
        # Final Score = (0.5 * cosine_similarity_score)
        #             + (0.3 * skill_match_score)
        #             + (0.2 * experience_match_score)
        final_score = (0.5 * cosine_score) + (0.3 * skill_score) + (0.2 * exp_score)
        percentage = round(final_score * 100, 2)
        label = get_match_label(percentage)

        results.append({
            "filename": filename,
            "score": percentage,
            "label": label,
            "label_class": get_label_class(label),
            "cosine_similarity": round(cosine_score * 100, 2),
            "skill_match": round(skill_score * 100, 2),
            "experience_match": round(exp_score * 100, 2),
            "matched_skills": sorted(matched_skills),
            "missing_skills": sorted(missing_skills),
            "candidate_years": candidate_years,
            "required_years": required_years,
            "error": None,
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    for i, r in enumerate(results, start=1):
        r["rank"] = i

    return results


# ----------------------------------------------------------------------------
# HR Report generation (PDF) using ReportLab
# ----------------------------------------------------------------------------
def generate_pdf_report(results, job_description, output_path):
    """Builds a polished, purple-branded HR PDF report and saves it to output_path."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from datetime import datetime

    DEEP_PURPLE = colors.HexColor("#6A0DAD")
    LIGHT_PURPLE = colors.HexColor("#9D4EDD")
    LAVENDER = colors.HexColor("#E0AAFF")
    BG = colors.HexColor("#F8F5FF")

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Title"], textColor=DEEP_PURPLE,
        fontSize=20, spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleStyle", parent=styles["Normal"], textColor=colors.HexColor("#555555"),
        fontSize=10, spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "SectionStyle", parent=styles["Heading2"], textColor=LIGHT_PURPLE, fontSize=13,
        spaceBefore=10, spaceAfter=6,
    )
    jd_style = ParagraphStyle(
        "JDStyle", parent=styles["Normal"], fontSize=9, leading=13,
        backColor=BG, borderPadding=8,
    )

    doc = SimpleDocTemplate(
        output_path, pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
    )

    elements = []
    elements.append(Paragraph("AI Powered Resume Ranker", title_style))
    elements.append(Paragraph("HR Candidate Ranking Report", subtitle_style))
    elements.append(Paragraph(
        f"Generated on {datetime.now().strftime('%d %b %Y, %I:%M %p')} &nbsp;|&nbsp; "
        f"Total Candidates Evaluated: {len(results)}",
        subtitle_style,
    ))

    elements.append(Paragraph("Job Description", section_style))
    jd_preview = job_description.strip().replace("\n", "<br/>")
    if len(jd_preview) > 1200:
        jd_preview = jd_preview[:1200] + "..."
    elements.append(Paragraph(jd_preview, jd_style))
    elements.append(Spacer(1, 14))

    elements.append(Paragraph("Candidate Rankings", section_style))

    table_data = [["Rank", "Resume", "Match Score", "Match Level", "Skill %", "Experience %"]]
    for r in results:
        table_data.append([
            str(r["rank"]),
            r["filename"],
            f"{r['score']:.2f}%",
            r["label"],
            f"{r['skill_match']:.1f}%",
            f"{r['experience_match']:.1f}%",
        ])

    table = Table(table_data, colWidths=[35, 150, 75, 90, 60, 70], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DEEP_PURPLE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ALIGN", (1, 1), (1, -1), "LEFT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LAVENDER]),
        ("GRID", (0, 0), (-1, -1), 0.5, LIGHT_PURPLE),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(table)

    elements.append(Spacer(1, 16))
    elements.append(Paragraph(
        "Scoring Methodology: Final Score = (0.5 &times; Cosine Similarity) + "
        "(0.3 &times; Skill Match) + (0.2 &times; Experience Match)",
        ParagraphStyle("Foot", parent=styles["Normal"], fontSize=8, textColor=colors.grey),
    ))

    doc.build(elements)
    return output_path
