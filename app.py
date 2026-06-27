"""
app.py
------
Flask web application for the AI-Powered Resume Ranker.

Routes:
    GET  /                     -> upload page (index.html)
    POST /rank                 -> processes uploaded resumes + job description,
                                   renders the results page (result.html)
    GET  /download_report/<id> -> downloads the generated HR PDF report
"""

import os
import uuid
import shutil

from flask import (
    Flask, render_template, request, redirect, url_for, flash, send_file
)
from werkzeug.utils import secure_filename

from ranker import rank_resumes, generate_pdf_report

# ----------------------------------------------------------------------------
# App configuration
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
REPORT_FOLDER = os.path.join(BASE_DIR, "reports")
ALLOWED_EXTENSIONS = {"pdf"}
MAX_UPLOAD_MB = 25

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = "resume-ranker-dev-secret-key"  # change this in production
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/rank", methods=["POST"])
def rank():
    job_description = request.form.get("job_description", "").strip()
    files = request.files.getlist("resumes")

    if not job_description:
        flash("Please enter a job description before ranking candidates.")
        return redirect(url_for("index"))

    if not files or all(f.filename == "" for f in files):
        flash("Please upload at least one PDF resume.")
        return redirect(url_for("index"))

    # Save uploaded resumes into a unique session sub-folder
    session_id = uuid.uuid4().hex[:10]
    session_folder = os.path.join(app.config["UPLOAD_FOLDER"], session_id)
    os.makedirs(session_folder, exist_ok=True)

    saved_paths = []
    skipped = []
    for file in files:
        if file and file.filename and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            path = os.path.join(session_folder, filename)
            file.save(path)
            saved_paths.append(path)
        elif file and file.filename:
            skipped.append(file.filename)

    if not saved_paths:
        flash("No valid PDF files were uploaded. Please upload .pdf resumes only.")
        shutil.rmtree(session_folder, ignore_errors=True)
        return redirect(url_for("index"))

    # ---- Run the NLP ranking pipeline ----
    results = rank_resumes(saved_paths, job_description)

    # ---- Generate the downloadable HR PDF report ----
    report_id = uuid.uuid4().hex[:10]
    report_path = os.path.join(REPORT_FOLDER, f"HR_Report_{report_id}.pdf")
    try:
        generate_pdf_report(results, job_description, report_path)
    except Exception as exc:
        print(f"[app] Failed to generate PDF report: {exc}")
        report_id = None

    # Clean up uploaded resume files (we no longer need the raw PDFs)
    shutil.rmtree(session_folder, ignore_errors=True)

    if skipped:
        flash(f"Skipped non-PDF files: {', '.join(skipped)}")

    return render_template(
        "result.html",
        results=results,
        report_id=report_id,
        job_description=job_description,
        total=len(results),
    )


@app.route("/download_report/<report_id>")
def download_report(report_id):
    safe_id = secure_filename(report_id)
    report_path = os.path.join(REPORT_FOLDER, f"HR_Report_{safe_id}.pdf")
    if not os.path.exists(report_path):
        flash("Sorry, that report could not be found. Please rank candidates again.")
        return redirect(url_for("index"))
    return send_file(
        report_path,
        as_attachment=True,
        download_name="HR_Resume_Ranking_Report.pdf",
        mimetype="application/pdf",
    )


@app.errorhandler(413)
def too_large(e):
    flash(f"Upload too large. Please keep total uploads under {MAX_UPLOAD_MB} MB.")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
