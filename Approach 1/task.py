import streamlit as st
import pdfplumber
import re
import string
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI
import plotly.graph_objects as go
from fpdf import FPDF

nltk.download('stopwords')
STOP_WORDS = set(stopwords.words('english'))

# OpenAI setup
client = OpenAI(api_key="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")  # Insert your API key

# ========== FUNCTIONS ==========

def extract_text_from_pdf(uploaded_file):
    full_text = []
    with pdfplumber.open(uploaded_file) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                full_text.append(text)
            else:
                st.warning(f"⚠ Page {i+1} has no readable text. PDF might be poorly formatted.")
    return ' '.join(full_text)

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text.strip()

def remove_stopwords(text):
    words = text.split()
    return ' '.join([w for w in words if w not in STOP_WORDS])

def expand_abbreviations_with_gpt(text):
    prompt = (
        "You are an expert in technical and professional abbreviation expansion.\n"
    "Expand *all* abbreviations and acronyms in the following text to their complete full forms.\n"
    "For every abbreviation, write it in the format: 'Full Form (Abbreviation)'.\n"
    "For example, 'HTML' should become 'HyperText Markup Language (HTML)', 'CEO' should become 'Chief Executive Officer (CEO)'.\n"
    "This includes technical (e.g., HTML, XML, DSA, ML, DL), general (e.g., CEO, APR), and job-related acronyms (e.g., SE).\n"
    "Do *not* skip any abbreviations. Do *not* change any original content or formatting except for abbreviation expansion.\n\n"
    f"Text:\n{text}"
    )
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return response.choices[0].message.content.strip()

def extract_conceptual_section(text, concept):
    prompts = {
        "skills": "Extract all relevant SKILLS such as programming languages, tools, frameworks, technologies used. Also include relevant CERTIFICATIONS and key PROJECTS that demonstrate technical skills.",
        "experience": "Extract all relevant WORK EXPERIENCE including job roles, companies, responsibilities, and durations. Include internships, notable projects, and certifications that are part of work experience.",
        "education": "Extract all relevant EDUCATION details including degrees, institutions, and years."
    }
    
    prompt = prompts[concept] + f"\n\nText:\n{text}"
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        gpt_output = response.choices[0].message.content.strip()
        
        # If GPT output is too short or generic, use fallback
        if len(gpt_output) < 50 or "not found" in gpt_output.lower():
            return fallback_extract_section(text, concept)
        return gpt_output
    except Exception as e:
        st.warning(f"⚠ GPT extraction failed for {concept}. Using fallback logic.")
        return fallback_extract_section(text, concept)

def analyze_gap(resume_section, jd_section, concept):
    prompt = (
        f"Compare the resume and job description based on {concept}. "
        f"Summarize whether any key requirements in the JD are missing in the resume.\n\n"
        f"Resume {concept}:\n{resume_section}\n\n"
        f"JD {concept}:\n{jd_section}\n"
    )
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return response.choices[0].message.content.strip()

def get_embedding(text, model="text-embedding-ada-002"):
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

def keyword_overlap_score(resume_text, jd_text):
    resume_tokens = set(re.findall(r'\b\w+\b', resume_text.lower()))
    jd_tokens = set(re.findall(r'\b\w+\b', jd_text.lower()))
    overlap = resume_tokens & jd_tokens
    return len(overlap) / max(len(jd_tokens), 1)

def gpt_judgment_score(resume_section, jd_section, concept):
    prompt = f"""
You are an expert job screener.

Evaluate how well the resume matches the job description *in terms of {concept}*.
Give a match score between 0.0 (completely mismatched) and 1.0 (perfect match).
Respond only with the score number, nothing else.

Resume {concept}:
{resume_section}

JD {concept}:
{jd_section}
"""
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0
    )
    score_str = response.choices[0].message.content.strip()
    try:
        score = float(score_str)
        if 0.0 <= score <= 1.0:
            return score
    except:
        pass
    return 0.0


def compute_similarity(embedding1, embedding2):
    return cosine_similarity([embedding1], [embedding2])[0][0]

def get_verdict(score):
    if score >= 0.85:
        return "✅ Strong Match"
    elif score >= 0.6:
        return "⚠ Partial Match"
    else:
        return "❌ Low Match"

import plotly.graph_objects as go

def get_color(score):
    if score >= 0.85:
        return 'green'
    elif score >= 0.6:
        return 'orange'
    else:
        return 'red'

def donut_chart(label, score):
    fig = go.Figure(data=[go.Pie(
        labels=[f'{label} Match', 'Remaining'],
        values=[round(score*100), 100 - round(score*100)],
        hole=0.6,
        marker_colors=[get_color(score), 'lightgray'],
        textinfo='label+percent',
        sort=False
    )])
    fig.update_layout(
        showlegend=False,
        margin=dict(t=20, b=20, l=20, r=20),
        width=200,
        height=200
    )
    return fig

def generate_pdf_report(scores, gaps):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Resume-JD Match Report", ln=True, align="C")
    pdf.ln(10)

    for label, score in scores.items():
        pdf.cell(200, 10, txt=f"{label} Score: {score:.2f}", ln=True)

    pdf.ln(5)
    for concept, gap in gaps.items():
        pdf.multi_cell(0, 10, f"Gap Analysis - {concept.capitalize()}:\n{gap}\n")

    return pdf.output(dest='S').encode('latin-1')

def fallback_extract_section(text, concept):
    if concept == "skills":
        matches = re.findall(r"(skills|technologies|tools)[\s:]*([\s\S]{0,300})", text, re.IGNORECASE)
    elif concept == "experience":
        matches = re.findall(r"(experience|employment|work history)[\s:]*([\s\S]{0,800})", text, re.IGNORECASE)
    elif concept == "education":
        matches = re.findall(r"(education|qualifications|academic)[\s:]*([\s\S]{0,500})", text, re.IGNORECASE)
    else:
        matches = []
    if matches:
        return "\n".join([m[1].strip() for m in matches])
    else:
        return "Not found via fallback."

# ========== STREAMLIT UI ==========

st.set_page_config(page_title="Resume-JD Matcher", layout="wide")
st.title("🧠 TalentAlign AI🤖 : Resume & JD Matcher")
st.write("Upload your resume and job description (PDF) to analyze semantic match based on skills, experience, and education.")

#resume_file = st.file_uploader("📄 Upload Resume", type=["pdf"])
#jd_file = st.file_uploader("🧾 Upload Job Description", type=["pdf"])
# Initialize session state
if 'resume_file' not in st.session_state:
    st.session_state.resume_file = None
if 'jd_file' not in st.session_state:
    st.session_state.jd_file = None
if 'start_match' not in st.session_state:
    st.session_state.start_match = False

# Uploaders
# Uploaders
resume_upload = st.file_uploader("📄 Upload Resume", type=["pdf"], key="resume_file_uploader")
jd_upload = st.file_uploader("🧾 Upload Job Description", type=["pdf"], key="jd_file_uploader")

if resume_upload:
    st.session_state.resume_file = resume_upload
    st.success(f"📄 Resume Uploaded: {resume_upload.name}")
if jd_upload:
    st.session_state.jd_file = jd_upload
    st.success(f"🧾 JD Uploaded: {jd_upload.name}")

# Buttons
col_a, = st.columns(1)
with col_a:
    if st.button("🚀 Start Match"):
        if st.session_state.resume_file and st.session_state.jd_file:
            st.session_state.start_match = True
        else:
            st.warning("Please upload both Resume and JD before starting match.")
if st.session_state.resume_file is None:
    st.info("📄 Resume not uploaded yet.")
if st.session_state.jd_file is None:
    st.info("🧾 JD not uploaded yet.")


with st.expander("⚖ Customize Weightage (default: Skills 40%, Experience 40%, Education 20%)"):
    skills_weight = st.slider("Skills Weight", 0.0, 1.0, 0.4, 0.05)
    exp_weight = st.slider("Experience Weight", 0.0, 1.0, 0.4, 0.05)
    edu_weight = st.slider("Education Weight", 0.0, 1.0, 0.2, 0.05)

    total = skills_weight + exp_weight + edu_weight
    if not np.isclose(total, 1.0):
        st.error("⚠ Weights must add up to 1.0")
        st.stop()

if st.session_state.start_match:
    resume_file = st.session_state.resume_file
    jd_file = st.session_state.jd_file
    with st.spinner("🧠 Processing documents..."):

        resume_text = extract_text_from_pdf(resume_file)
        jd_text = extract_text_from_pdf(jd_file)
        if not resume_text.strip():
            st.error("❌ Could not extract any text from the resume. Try uploading a properly formatted PDF.")
            st.stop()
        if not jd_text.strip():
            st.error("❌ Could not extract any text from the job description. Try uploading a properly formatted PDF.")
            st.stop()

        expanded_resume = expand_abbreviations_with_gpt(resume_text)
        cleaned_jd = preprocess_text(jd_text)

        cleaned_resume = preprocess_text(expanded_resume)
        expanded_jd = expand_abbreviations_with_gpt(cleaned_jd)

        final_resume = remove_stopwords(expanded_resume)
        final_jd = remove_stopwords(expanded_jd)

        resume_skills = extract_conceptual_section(final_resume, "skills")
        jd_skills = extract_conceptual_section(final_jd, "skills")

        resume_exp = extract_conceptual_section(final_resume, "experience")
        jd_exp = extract_conceptual_section(final_jd, "experience")

        resume_edu = extract_conceptual_section(final_resume, "education")
        jd_edu = extract_conceptual_section(final_jd, "education")

        # --- Skill Match Scoring (Hybrid) ---

        # 1. Semantic score via embedding
        semantic_skill_score = compute_similarity(get_embedding(resume_skills), get_embedding(jd_skills))
        overlap_skill_score = keyword_overlap_score(resume_skills, jd_skills)
        gpt_skill_score = gpt_judgment_score(resume_skills, jd_skills, "skills")
        skills_score = 0.5 * semantic_skill_score + 0.3 * overlap_skill_score + 0.2 * gpt_skill_score

        # --- Experience Match Scoring (Hybrid) ---
        semantic_exp_score = compute_similarity(get_embedding(resume_exp), get_embedding(jd_exp))
        overlap_exp_score = keyword_overlap_score(resume_exp, jd_exp)
        gpt_exp_score = gpt_judgment_score(resume_exp, jd_exp, "experience")
        exp_score = 0.5 * semantic_exp_score + 0.3 * overlap_exp_score + 0.2 * gpt_exp_score

        # --- Education Match Scoring (Hybrid) ---
        semantic_edu_score = compute_similarity(get_embedding(resume_edu), get_embedding(jd_edu))
        overlap_edu_score = keyword_overlap_score(resume_edu, jd_edu)
        gpt_edu_score = gpt_judgment_score(resume_edu, jd_edu, "education")
        edu_score = 0.5 * semantic_edu_score + 0.3 * overlap_edu_score + 0.2 * gpt_edu_score

        overall_score = round((skills_weight * skills_score + exp_weight * exp_score + edu_weight * edu_score), 2)
        match_verdict = get_verdict(overall_score)

        # Gap Analysis
        skill_gap = analyze_gap(resume_skills, jd_skills, "skills")
        exp_gap = analyze_gap(resume_exp, jd_exp, "experience")
        edu_gap = analyze_gap(resume_edu, jd_edu, "education")

        scores = {"Skills": skills_score, "Experience": exp_score, "Education": edu_score, "Overall": overall_score}
        gaps = {"skills": skill_gap, "experience": exp_gap, "education": edu_gap}

    st.success("✅ Match Completed!")


    # 🎯 Visual Match Summary
    st.subheader("🎯 Visual Match Summary")

# First row: skills, experience, education (smaller donuts)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.plotly_chart(donut_chart("Skills", skills_score), use_container_width=True)
    with col2:
        st.plotly_chart(donut_chart("Experience", exp_score), use_container_width=True)
    with col3:
        st.plotly_chart(donut_chart("Education", edu_score), use_container_width=True)

    # Second row: bigger donut for overall
    st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
    st.plotly_chart(
        go.Figure(data=[go.Pie(
            labels=[f'Overall Match', 'Remaining'],
            values=[round(overall_score*100), 100 - round(overall_score*100)],
            hole=0.6,
            marker_colors=[get_color(overall_score), 'lightgray'],
            textinfo='label+percent',
            sort=False
        )]).update_layout(
            showlegend=False,
            margin=dict(t=20, b=20, l=20, r=20),
            width=350,
            height=350,
        ),
        use_container_width=True
    )
    st.markdown("</div>", unsafe_allow_html=True)


# 📊 Match Breakdown
    st.subheader("📊 Match Breakdown")

# First row: 3 metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("🛠 Skills", f"{skills_score:.2f}")
    with st.expander("🔍 Skills Scoring Details"):
        st.write(f"🧠 Semantic Score: {semantic_skill_score:.2f}")
        st.write(f"🧩 Keyword Overlap Score: {overlap_skill_score:.2f}")
        st.write(f"🤖 GPT Judgment Score: {gpt_skill_score:.2f}")
    m2.metric("🧠 Experience", f"{exp_score:.2f}")
    with st.expander("🔍 Experience Scoring Details"):
        st.write(f"🧠 Semantic Score: {semantic_exp_score:.2f}")
        st.write(f"🧩 Keyword Overlap Score: {overlap_exp_score:.2f}")
        st.write(f"🤖 GPT Judgment Score: {gpt_exp_score:.2f}")

    m3.metric("🎓 Education", f"{edu_score:.2f}")
    with st.expander("🔍 Education Scoring Details"):
        st.write(f"🧠 Semantic Score: {semantic_edu_score:.2f}")
        st.write(f"🧩 Keyword Overlap Score: {overlap_edu_score:.2f}")
        st.write(f"🤖 GPT Judgment Score: {gpt_edu_score:.2f}")

# Second row: overall metric
    _, m4, _ = st.columns([1, 1, 1])  # center it
    m4.metric("🏁 Overall", f"{overall_score:.2f} ({match_verdict})")
    with st.expander("🧪 Matched Skills"):
        st.text_area("Resume Skills", resume_skills, height=150)
        st.text_area("JD Skills", jd_skills, height=150)
        st.markdown(f"🕵‍♀ *Gap Analysis:* {skill_gap}")

    with st.expander("🧠 Matched Experience"):
        st.text_area("Resume Experience", resume_exp, height=200)
        st.text_area("JD Experience", jd_exp, height=200)
        st.markdown(f"🕵‍♂ *Gap Analysis:* {exp_gap}")

    with st.expander("🎓 Matched Education"):
        st.text_area("Resume Education", resume_edu, height=150)
        st.text_area("JD Education", jd_edu, height=150)
        st.markdown(f"📘 *Gap Analysis:* {edu_gap}")
        
    with st.expander("📄 Full Resume & JD"):
        st.subheader("📄 Resume")
        st.text_area("Raw Resume Text", resume_text, height=200)
        st.text_area("Expanded Resume", final_resume, height=200)

        st.subheader("📄 Job Description")
        st.text_area("Raw JD Text", jd_text, height=200)
        st.text_area("Expanded JD", final_jd, height=200)
    
    st.subheader("📥 Download Match Report")
    pdf_bytes = generate_pdf_report(scores, gaps)
    st.download_button("📄 Download Report as PDF", data=pdf_bytes, file_name="match_report.pdf", mime="application/pdf")