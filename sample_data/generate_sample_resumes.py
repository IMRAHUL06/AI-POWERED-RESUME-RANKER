"""
generate_sample_resumes.py
---------------------------
One-off helper script that builds 4 sample PDF resumes (varying quality of
match) so the app/report pipeline can be demoed without needing real resumes.
Run this once to populate sample_data/sample_resumes/.
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_resumes")
os.makedirs(OUT_DIR, exist_ok=True)

styles = getSampleStyleSheet()
name_style = ParagraphStyle("Name", parent=styles["Title"], fontSize=18)
heading_style = ParagraphStyle("Heading", parent=styles["Heading2"], fontSize=12, textColor="#6A0DAD")
body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=14)


def build_resume(filename, name, summary, skills, experience_lines, years):
    path = os.path.join(OUT_DIR, filename)
    doc = SimpleDocTemplate(path, pagesize=letter)
    elements = [
        Paragraph(name, name_style),
        Spacer(1, 10),
        Paragraph("Professional Summary", heading_style),
        Paragraph(summary, body_style),
        Spacer(1, 10),
        Paragraph("Skills", heading_style),
        Paragraph(", ".join(skills), body_style),
        Spacer(1, 10),
        Paragraph("Experience", heading_style),
    ]
    for line in experience_lines:
        elements.append(Paragraph(line, body_style))
    elements.append(Spacer(1, 10))
    elements.append(Paragraph("Education", heading_style))
    elements.append(Paragraph("Bachelor's degree in Computer Science.", body_style))
    doc.build(elements)
    print(f"Created {path}")


# --- Candidate 1: strong match ---
build_resume(
    "Resume1_Ananya_Sharma.pdf",
    "Ananya Sharma",
    "Backend developer with 5 years of experience building scalable Python "
    "applications, REST APIs, and machine learning pipelines.",
    ["Python", "Flask", "REST API", "Machine Learning", "NLP", "scikit-learn",
     "SQL", "Docker", "AWS", "Git", "Agile"],
    [
        "Senior Backend Developer, TechCorp (2021-Present): Designed and "
        "developed REST APIs using Flask and Python, deployed machine "
        "learning models to production on AWS using Docker.",
        "Backend Developer, DataWorks (2019-2021): Implemented data analysis "
        "pipelines with SQL and led code reviews for junior developers, "
        "improved API performance by 35% through automated testing.",
        "5 years of professional experience in backend and ML engineering, "
        "strong communication and problem solving skills, mentored 3 "
        "junior engineers using agile development practices.",
    ],
    5,
)

# --- Candidate 2: good match ---
build_resume(
    "Resume2_Rohit_Verma.pdf",
    "Rohit Verma",
    "Software engineer with 3 years of experience in Python development and "
    "data analysis, familiar with machine learning fundamentals.",
    ["Python", "Flask", "SQL", "Data Analysis", "Git", "Machine Learning"],
    [
        "Software Engineer, CloudBase (2021-Present): Developed backend "
        "services using Python and Flask, collaborated with teams to "
        "analyze requirements and implement REST APIs.",
        "3 years of experience in software development, built and "
        "maintained SQL-based reporting tools, used Git for version "
        "control and participated in agile sprints.",
        "Good problem solving and communication skills, some exposure to "
        "Docker and basic NLP techniques.",
    ],
    3,
)

# --- Candidate 3: average match ---
build_resume(
    "Resume3_Priya_Nair.pdf",
    "Priya Nair",
    "Junior developer with 1 year of experience, eager to grow in backend "
    "and data-related roles.",
    ["Python", "SQL", "Excel", "Communication"],
    [
        "Junior Developer, StartUpX (2023-Present): Assisted in building "
        "internal tools using Python, wrote SQL queries for reporting.",
        "1 year of experience working on small projects, supported the "
        "team with data analysis in Excel and basic Python scripting.",
        "Strong communication skills and willingness to learn new "
        "technologies such as Flask and machine learning.",
    ],
    1,
)

# --- Candidate 4: low match (different domain) ---
build_resume(
    "Resume4_Karan_Mehta.pdf",
    "Karan Mehta",
    "Marketing professional with 6 years of experience in digital marketing "
    "and content strategy.",
    ["Marketing", "SEO", "Content Writing", "Social Media Marketing", "Excel"],
    [
        "Marketing Manager, BrandHouse (2018-Present): Led social media "
        "marketing campaigns, managed a team of content writers, and "
        "improved SEO rankings for client websites.",
        "6 years of experience in marketing and business development, "
        "strong presentation and negotiation skills.",
        "Coordinated cross-functional marketing projects and trained "
        "junior marketing associates.",
    ],
    6,
)

print("\nAll sample resumes generated successfully.")
