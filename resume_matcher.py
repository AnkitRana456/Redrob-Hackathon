"""
=============================================================================
  Redrob AI Campus Hackathon — Resume Matching Engine
  Author : Arjun / Hackathon Participant
  Stack  : Pure Python (math, collections, re — NO external libraries)
=============================================================================

WORKFLOW
  Step 1 → Normalize Skills   (alias map + multi-word before single-word)
  Step 2 → Deduplicate Skills (unique canonical skills per resume / JD)
  Step 3 → Build Vocabulary   (from resumes only, sorted alphabetically)
  Step 4 → Compute TF-IDF    (for resumes only)
  Step 5 → Build JD Vectors   (binary, mapped over resume vocabulary)
  Step 6 → Cosine Similarity & Ranking (Top-3 per JD, alpha tie-break)
=============================================================================
"""

import math
import re
from collections import defaultdict


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------

RESUMES_RAW = [
    ("01", "Arjun Sharma",     "Pyhton, Machine Learning, SQL, pandas, numpy, Deep-learning"),
    ("02", "Priya Nair",       "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"),
    ("03", "Rahul Gupta",      "Java, Spring Boot, MySql, Microservices, Docker, kubernates"),
    ("04", "Sneha Patel",      "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"),
    ("05", "Vikram Singh",     "C++, Algoritms, Data Structure, competitive programming, python"),
    ("06", "Ananya Krishnan",  "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"),
    ("07", "Karan Mehta",      "Python, Sklearn, XGboost, feature engineering, SQL, tableau"),
    ("08", "Deepika Rao",      "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"),
    ("09", "Aditya Kumar",     "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"),
    ("10", "Meera Iyer",       "python, R, statistics, ML, regression, clustering, Power-BI"),
]

JDS_RAW = [
    ("JD-1", "Kakao",  "ML Engineer",
     "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization",
     "NLP, BERT, Feature Engineering, Statistics"),

    ("JD-2", "Naver",  "Backend Engineer",
     "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes",
     "REST API, CI/CD, Redis"),

    ("JD-3", "Line",   "Frontend Engineer",
     "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS",
     "Node.js, GraphQL, Redux, Jest, AWS"),
]

# ---------------------------------------------------------------------------
# SKILL ALIASES MAP  (exactly as provided in the problem statement)
# ---------------------------------------------------------------------------

SKILL_ALIASES = {
    "python": "python",
    "pyhton": "python",
    "java": "java",
    "javascript": "javascript",
    "javascrpit": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "typescrpit": "typescript",
    "c++": "cpp",
    "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    "machinelearning": "machine_learning",
    "machine learning": "machine_learning",
    "ml": "machine_learning",
    "sklearn": "machine_learning",
    "deeplearning": "deep_learning",
    "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow",
    "pytorch": "pytorch",
    "keras": "keras",
    "nlp": "nlp",
    "bert": "bert",
    "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics",
    "stats": "statistics",
    "regression": "regression",
    "clustering": "clustering",
    "data-viz": "data_visualization",
    "data visualization": "data_visualization",
    "data viz": "data_visualization",
    "matplotlib": "data_visualization",
    "tableau": "data_visualization",
    "power-bi": "data_visualization",
    "power bi": "data_visualization",
    "powerbi": "data_visualization",
    "pandas": "pandas",
    "numpy": "numpy",
    "react": "react",
    "reacts": "react",
    "reactjs": "react",
    "vue": "vue",
    "vue.js": "vue",
    "vuejs": "vue",
    "redux": "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html": "html_css",
    "css": "html_css",
    "jest": "jest",
    "graphql": "graphql",
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot",
    "springboot": "spring_boot",
    "rest api": "rest_api",
    "rest": "rest_api",
    "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql",
    "mysql": "mysql",
    "mysq": "mysql",
    "postgresql": "postgresql",
    "postgres": "postgresql",
    "mongodb": "mongodb",
    "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s": "kubernetes",
    "ci/cd": "ci_cd",
    "cicd": "ci_cd",
    "ci cd": "ci_cd",
    "aws": "aws",
    "android": "android",
    "firebase": "firebase",
    "algorithms": "algorithms",
    "algoritms": "algorithms",
    "data structure": "data_structures",
    "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}

# Pre-compute multi-word keys (length > 1 when split) — longest first for
# greedy matching so "spring boot" is tried before "spring" or "boot".
MULTI_WORD_KEYS = sorted(
    [k for k in SKILL_ALIASES if len(k.split()) > 1],
    key=lambda x: -len(x.split())
)
SINGLE_WORD_KEYS = [k for k in SKILL_ALIASES if len(k.split()) == 1]


# ---------------------------------------------------------------------------
# STEP 1 & 2 — Normalize + Deduplicate Skills
# ---------------------------------------------------------------------------

def normalize_skills(raw_skill_string: str) -> list:
    """
    Given a comma-separated raw skill string:
      1. Split by comma.
      2. Lowercase each token and strip whitespace.
      3. Try to match multi-word phrases first (greedy, longest first).
      4. Then match single-word tokens.
      5. Discard tokens not in SKILL_ALIASES.
      6. Return a deduplicated list of canonical skill names (order preserved,
         first occurrence wins — duplicates removed).
    """
    # Split raw string into individual comma-separated tokens
    raw_tokens = [t.strip().lower() for t in raw_skill_string.split(",")]

    canonical_skills = []

    for token in raw_tokens:
        matched = False

        # --- Try multi-word alias keys first ---
        for phrase in MULTI_WORD_KEYS:
            if token == phrase:
                canonical_skills.append(SKILL_ALIASES[phrase])
                matched = True
                break

        # --- If no multi-word match, try single-word alias keys ---
        if not matched:
            if token in SKILL_ALIASES:
                canonical_skills.append(SKILL_ALIASES[token])
                matched = True

        # Tokens not found in SKILL_ALIASES are silently discarded (per spec)

    # --- Step 2: Deduplicate while preserving insertion order ---
    seen = set()
    deduped = []
    for skill in canonical_skills:
        if skill not in seen:
            seen.add(skill)
            deduped.append(skill)

    return deduped


# ---------------------------------------------------------------------------
# STEP 3 — Build Vocabulary (from resumes only, sorted alphabetically)
# ---------------------------------------------------------------------------

def build_vocabulary(resume_skill_lists: list) -> list:
    """
    Collect every unique canonical skill that appears across all resumes and
    return a sorted (alphabetical) vocabulary list.
    """
    vocab_set = set()
    for skills in resume_skill_lists:
        vocab_set.update(skills)
    return sorted(vocab_set)


# ---------------------------------------------------------------------------
# STEP 4 — Compute TF-IDF Vectors for Resumes
# ---------------------------------------------------------------------------

def compute_tfidf_vectors(resume_skill_lists: list, vocabulary: list) -> list:
    """
    For each resume:
      TF  = 1 / (total unique valid skills in that resume)
      IDF = ln( 10 / number of resumes that contain the skill )
      TF-IDF = TF * IDF

    Returns a list of dicts: { skill: tfidf_score }
    Only skills present in the resume get a non-zero score;
    the final vector is over the full vocabulary.
    """
    N = len(resume_skill_lists)  # = 10

    # Count how many resumes contain each skill
    doc_freq = defaultdict(int)
    for skills in resume_skill_lists:
        for skill in skills:
            doc_freq[skill] += 1

    tfidf_vectors = []

    for skills in resume_skill_lists:
        n_skills = len(skills)          # total unique valid skills in this resume
        tf = 1.0 / n_skills if n_skills > 0 else 0.0

        vector = {}
        for skill in vocabulary:
            if skill in skills:
                idf = math.log(N / doc_freq[skill])   # natural log, no smoothing
                vector[skill] = tf * idf
            else:
                vector[skill] = 0.0

        tfidf_vectors.append(vector)

    return tfidf_vectors


# ---------------------------------------------------------------------------
# STEP 5 — Build Binary JD Vectors (mapped over resume vocabulary)
# ---------------------------------------------------------------------------

def build_jd_vector(jd_required: str, jd_preferred: str, vocabulary: list) -> dict:
    """
    Combine required + preferred skills, normalize them, then build a binary
    vector (1 if skill in JD, 0 otherwise) over the resume vocabulary.
    """
    combined_raw = jd_required + ", " + jd_preferred
    jd_skills = set(normalize_skills(combined_raw))

    vector = {}
    for skill in vocabulary:
        vector[skill] = 1 if skill in jd_skills else 0

    return vector


# ---------------------------------------------------------------------------
# STEP 6 — Cosine Similarity
# ---------------------------------------------------------------------------

def cosine_similarity(vec_a: dict, vec_b: dict, vocabulary: list) -> float:
    """
    Cosine similarity = dot(A, B) / (||A|| * ||B||)

    vec_a : JD binary vector
    vec_b : Resume TF-IDF vector
    Both vectors are dicts keyed by the shared vocabulary.
    """
    dot_product = 0.0
    norm_a = 0.0
    norm_b = 0.0

    for skill in vocabulary:
        a = vec_a.get(skill, 0.0)
        b = vec_b.get(skill, 0.0)
        dot_product += a * b
        norm_a += a * a
        norm_b += b * b

    norm_a = math.sqrt(norm_a)
    norm_b = math.sqrt(norm_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# MAIN — Wire everything together and print results
# ---------------------------------------------------------------------------

def main():
    # ── Step 1 & 2: Normalize + Deduplicate skills for every resume ──────────
    resume_data = []
    for rid, name, raw_skills in RESUMES_RAW:
        skills = normalize_skills(raw_skills)
        resume_data.append((rid, name, skills))

    resume_skill_lists = [skills for _, _, skills in resume_data]

    # ── Step 3: Build shared vocabulary from resumes ─────────────────────────
    vocabulary = build_vocabulary(resume_skill_lists)

    # ── Step 4: Compute TF-IDF vectors for each resume ───────────────────────
    tfidf_vectors = compute_tfidf_vectors(resume_skill_lists, vocabulary)

    # ── Step 5 & 6: Build JD vectors, compute cosine similarity, rank ────────
    all_scores = []

    for jd_id, company, role, required, preferred in JDS_RAW:
        jd_vector = build_jd_vector(required, preferred, vocabulary)

        # Score every resume against this JD
        for i, (rid, name, _) in enumerate(resume_data):
            sim = cosine_similarity(jd_vector, tfidf_vectors[i], vocabulary)
            all_scores.append({
                "score": sim,
                "name": name,
                "jd_id": jd_id,
                "company": company,
                "role": role
            })

    # Sort globally: descending by score; tie-break ascending by name, then by jd_id
    all_scores.sort(key=lambda x: (-round(x["score"], 2), x["name"], x["jd_id"]))

    # Greedy Assignment: Ensure a candidate is assigned to ONLY ONE JD
    assigned_candidates = set()
    jd_assignments = {jd[0]: [] for jd in JDS_RAW}

    for item in all_scores:
        jd_id = item["jd_id"]
        name = item["name"]
        score = item["score"]

        # Assign if candidate is free AND this JD still needs candidates (up to 3)
        if name not in assigned_candidates and len(jd_assignments[jd_id]) < 3:
            jd_assignments[jd_id].append((name, score))
            assigned_candidates.add(name)

    results = []
    for jd_id, company, role, _, _ in JDS_RAW:
        top3 = jd_assignments[jd_id]
        results.append((jd_id, company, role, top3))

    # ── Output ────────────────────────────────────────────────────────────────
    for jd_id, company, role, top3 in results:
        print(jd_id)
        print(f"{company} ({role})")
        line = ", ".join(f"{name} ({round(score, 2):.2f})" for name, score in top3)
        print(line)
        print()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    main()
