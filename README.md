
# TalentAlign AI - Intelligent Resume Matching Platform

A comprehensive AI-powered recruitment platform that streamlines the hiring process by intelligently matching resumes with job descriptions, reducing manual effort, and improving candidate-job alignment.

##  Features

### Role-based Use Cases

* *HR Officials / Recruiters*: Upload job descriptions (JDs), view top candidate matches, analyze missing skills, manage bulk JDs
* *Job Seekers*: Upload resumes, receive top 5 JD matches instantly, get skill-gap reports, receive notifications

### Core Functionality

* *Resume Parsing*: Extracts skills, education, and experience from resumes
* *AI-Powered JD Matching*: Ranks top 5 relevant job descriptions
* *Skill Gap Analysis*: Identifies missing or weak skills
* *Bulk JD Upload & Management*: Upload, update, and delete job descriptions
* *Semantic Search*: Vector-based candidate/job matching (beyond keywords)
* *Email Notifications*: Sends match results and reports automatically
* *Responsive Design*: Modern, mobile-friendly UI with React + Tailwind

##  Tech Stack

### Frontend

* *React.js* (Interactive UI)
* *Tailwind CSS* (Responsive styling)

### Backend

* *Python (Flask / Streamlit)*
* *Sentence Transformers* for embeddings
* *OpenAI GPT API* for skill gap analysis
* *Qdrant Vector DB* for semantic search
* *pdfplumber* for resume parsing
* *Cosine Similarity* for scoring

##  Installation

1. *Clone the repository*

bash
git clone <repository-url>
cd talentalign-ai


2. *Install dependencies*

bash
pip install -r requirements.txt
npm install


3. *Set up environment variables*
   Create a .env file:

env
OPENAI_API_KEY=your-openai-api-key
QDRANT_URL=http://localhost:6333
FLASK_APP=app.py


4. *Start the application*

For backend:

bash
flask run


For frontend:

bash
npm run dev



##  Usage Guide

### For Job Seekers

1. Upload your resume through the interface
2. Instantly receive *Top 5 JD Matches* with scores
3. Review *missing skills analysis* for improvement
4. Get a *detailed match report via email*

### For HR Officials

1. Upload or bulk upload job descriptions
2. View ranked candidate matches
3. Manage JDs (add/update/delete)
4. Send automated notifications to candidates



##  Workflow

### Matching Lifecycle

1. *Resume Upload* → Extracted & parsed
2. *Skill Normalization* → Standardize skill names
3. *Semantic Embedding* → Vectorize JD & resume
4. *Similarity Scoring* → Rank JDs by match score
5. *Results Delivery* → Display top 5 JDs & send email report

### Data Flow

* *Candidates* upload resumes → parsed & stored in Qdrant
* *HR* uploads JDs → vectorized & stored
* *System* calculates semantic similarity → provides matches & insights


## 🔧 Development

bash
# Install dependencies
pip install -r requirements.txt
npm install

# Run backend
flask run

# Run frontend
npm run dev



Do you want me to also generate this as a **downloadable README.md file** like I did for ReliefConnect?
