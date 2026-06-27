# AI Powered Resume Ranker

A Flask web app that ranks PDF resumes against a job description using NLP
(spaCy preprocessing + TF-IDF/cosine similarity) blended with skill-match and
experience-match scoring. Includes a purple-glassmorphism HR dashboard UI and
a downloadable PDF "HR Report".

---

## 1. Folder structure

```
resume_ranker/
├── app.py                          # Flask routes (upload, rank, download report)
├── ranker.py                       # NLP scoring engine + PDF report generator
├── requirements.txt
├── templates/
│   ├── index.html                  # Upload page (drag & drop + JD textarea)
│   └── result.html                 # Ranked results page
├── static/
│   ├── css/style.css               # Purple gradient / glassmorphism theme
│   └── js/script.js                # Drag-drop, file chips, loading overlay
├── uploads/                        # Temp storage while a request is processed (auto-created)
├── reports/                        # Generated HR PDF reports (auto-created)
├── sample_data/
│   ├── sample_job_description.txt
│   ├── generate_sample_resumes.py  # Re-creates the 4 demo PDF resumes
│   └── sample_resumes/             # 4 ready-made sample PDF resumes
└── sample_outputs/
    ├── sample_ranking_results.json # Example ranking output (JSON)
    └── Sample_HR_Report.pdf        # Example generated HR report
```

---

## 2. Setup & run

```bash
# 1) Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Download the spaCy English language model (one-time)
python -m spacy download en_core_web_sm

# 4) Run the app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

> Note: if spaCy or the `en_core_web_sm` model isn't installed, `ranker.py`
> automatically falls back to a lightweight regex/stopword preprocessor so
> the app still runs — but installing spaCy gives better lemmatization and
> more accurate matching, so step 3 is recommended.

### Try it instantly with the sample data
1. Start the app (`python app.py`).
2. On the upload page, drag in the 4 PDFs from `sample_data/sample_resumes/`.
3. Paste the contents of `sample_data/sample_job_description.txt` into the
   Job Description box.
4. Click **Rank Candidates**.

(Want to regenerate those sample resumes yourself? Run
`python sample_data/generate_sample_resumes.py`.)

---

## 3. How scoring works

For every uploaded resume:

1. **Extract text** from the PDF (`pypdf`, with a `PyPDF2` fallback).
2. **Preprocess** both the resume and job description with spaCy: lowercase,
   remove stopwords/punctuation, lemmatize.
3. **TF-IDF vectorize** the job description + resume and compute **cosine
   similarity** between them (`scikit-learn`).
4. **Skill Match Score** — blends:
   - 60% overlap between a 150+ term master skills list mentioned in the JD
     vs. found in the resume, and
   - 40% general **keyword-frequency matching** (top JD keywords echoed in
     the resume).
5. **Experience Match Score** — blends:
   - 50% years-of-experience match (regex-extracted "X years" in JD vs.
     resume), and
   - 50% overlap of experience/action keywords (e.g. "managed", "led",
     "delivered") between JD and resume.
6. **Final Score**:

   ```
   Final Score = (0.5 × cosine_similarity_score)
               + (0.3 × skill_match_score)
               + (0.2 × experience_match_score)

   Match % = Final Score × 100
   ```

7. Resumes are **sorted descending** by Match % and labeled:

   | Range      | Label           |
   |-----------|------------------|
   | 90–100%   | Excellent Match  |
   | 75–89%    | Good Match       |
   | 50–74%    | Average Match    |
   | Below 50% | Low Match        |

8. An HR PDF report (ranking table + JD + methodology) is generated with
   ReportLab and offered as a download on the results page.

---

## 4. Frontend

- Purple gradient theme (`#6A0DAD` → `#9D4EDD` → `#E0AAFF`) on a
  `#F8F5FF` background, glassmorphism cards, hover animations.
- Drag-and-drop multi-PDF upload zone with removable file chips.
- Styled Job Description textarea.
- Full-screen loading overlay shown while resumes are processed.
- Results page: rank badge (gold/silver/bronze for top 3), file name,
  match %, animated progress bar, color-coded match label, score
  breakdown, and a "Download HR Report" button.
- Fully responsive (desktop + mobile).

---

## 5. Notes for production use

- The Flask `secret_key` in `app.py` is a placeholder — set a real secret
  (e.g. via an environment variable) before deploying.
- The built-in dev server (`app.run()`) is for local development only; use
  a production WSGI server (e.g. `gunicorn app:app`) in production.
- Uploaded resumes are deleted right after scoring; only the generated PDF
  report is kept in `reports/`. Add a cleanup job if you want to purge old
  reports automatically.
