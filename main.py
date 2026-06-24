import streamlit as st
from pypdf import PdfReader
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    nlp = spacy.load("en_core_web_sm")
except:
    import os
    os.system("python -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

SKILLS_BANK = [
    "python", "java", "c++", "javascript", "typescript", "html", "css",
    "sql", "nosql", "mongodb", "postgresql", "mysql", "aws", "azure", "gcp",
    "docker", "kubernetes", "git", "github", "ci/cd", "machine learning",
    "deep learning", "nlp", "tableau", "power bi", "excel", "react", "node.js"
]

def extract_text_from_pdf(pdf_file):
    text = ""
    try:
        reader = PdfReader(pdf_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        st.error(f"Error reading PDF:{e}")
    return text

def extract_skills(text):
    doc = nlp(text.lower())
    tokens = [token.text for token in doc if not token.is_stop and not token.is_punct]
    found_skills = set()
    for token in tokens:
        if token in SKILLS_BANK:
            found_skills.add(token)
            
    text_lower = text.lower()
    for skill in SKILLS_BANK:
        if " " in skill and skill in text_lower:
            found_skills.add(skill)
    return sorted(list(found_skills))

def calculate_match_score(resume_text, job_desc_text):
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([resume_text, job_desc_text])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    return round(float(similarity[0][0]) * 100, 2)

st.set_page_config(page_title="AI Resume Reviewer", page_icon="📄", layout="wide")

st.title("📄 Smart AI Resume Reviewer & Matcher")
st.write("Upload your resume and paste a job description to analyze your compatibility instantly.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Step 1: Upload Resume")
    uploaded_file = st.file_uploader("Upload your resume (PDF format)", type=["pdf"])

with col2:
    st.subheader("Step 2: Paste Job Description")
    job_description = st.text_area("Paste the target job description here", height=200)

if st.button("Analyze Resume Compatibility", type="primary"):
    if uploaded_file is not None and job_description.strip() != "":
        with st.spinner("Processing documents with AI..."):
            resume_text = extract_text_from_pdf(uploaded_file)
            if resume_text.strip() == "":
                st.error("Could not extract text from the PDF. Ensure it is not a scanned image.")
            else:
                match_score = calculate_match_score(resume_text, job_description)
                resume_skills = extract_skills(resume_text)
                job_skills = extract_skills(job_description)
                missing_skills = [skill for skill in job_skills if skill not in resume_skills]
                
                st.success("Analysis Complete!")
                st.metric(label="Overall Match Score", value=f"{match_score}%")
                if match_score >= 70:
                    st.balloons()
                
                res_col1, res_col2 = st.columns(2)
                with res_col1:
                    st.markdown("### 🏆 Your Identified Skills")
                    if resume_skills:
                        st.write(", ".join([s.title() for s in resume_skills]))
                    else:
                        st.write("No matching skills found in the profile.")
                with res_col2:
                    st.markdown("### ⚠️ Suggested Keywords to Add")
                    if missing_skills:
                        st.write(", ".join([s.title() for s in missing_skills]))
                    else:
                        st.write("Great job! Your resume covers the key terms detected in the job post.")
    else:
        st.warning("Please provide both an uploaded PDF resume and a valid job description.")
