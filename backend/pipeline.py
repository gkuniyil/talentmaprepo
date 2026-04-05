"""
Talent Map - NLP Pipeline
===========================
The core of the project: TF-IDF vectorization + cosine similarity ranking.

FAANG INTERVIEW CHEAT SHEET:
─────────────────────────────────────────────────────────────────
TF-IDF:
  TF(t,d)     = freq of term t in doc d / total terms in d
  IDF(t)      = log((1 + N) / (1 + df(t))) + 1  [sklearn smoothed]
  TF-IDF(t,d) = TF * IDF  → upweights rare, specific terms

Cosine Similarity:
  sim(A, B) = (A · B) / (||A|| × ||B||)
  - Range: [0, 1] for non-negative TF-IDF vectors
  - Length-invariant: a 2-page resume and a 10-page one are comparable
  - O(n·d) per query where n=docs, d=vocab size

Why TF-IDF over BM25?
  - TF-IDF: simple, fast, sklearn native
  - BM25: saturates TF (prevents "spam" terms dominating) — better for long docs
  - For FAANG: mention both and say "BM25 is generally superior for longer docs"

Why TF-IDF over BERT embeddings?
  - TF-IDF: interpretable, fast, no GPU needed, no fine-tuning
  - BERT: captures semantic meaning ("software engineer" ≈ "SWE"), but black box
  - Hybrid approach (re-rank TF-IDF with BERT) is production best practice

Data Pipeline Pattern (important for system design):
  1. Ingest raw text
  2. Preprocess (lowercase, remove punctuation, stop words)
  3. Vectorize (fit on corpus, transform each doc)
  4. Index (store vectors for fast retrieval)
  5. Query (transform query, compute similarity, rank)
─────────────────────────────────────────────────────────────────
"""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple

# ─── Sample Dataset ───────────────────────────────────────────────────────────
# In production: load from S3, database, or data lake (Spark, Databricks, etc.)

SAMPLE_RESUMES = [
    """
    Software Engineer with 3 years of experience in Python, Django, and REST APIs.
    Proficient in machine learning with scikit-learn and TensorFlow. Built scalable
    microservices on AWS using Docker and Kubernetes. Strong background in SQL and
    PostgreSQL. Experience with CI/CD pipelines using GitHub Actions. Led a team of
    5 engineers to deliver a recommendation system serving 1M+ users.
    """,
    """
    Data Scientist specializing in NLP and deep learning. Expert in PyTorch, Hugging Face
    Transformers, and BERT fine-tuning. Built text classification models achieving 94% F1
    score. Experienced in data pipelines with Apache Spark and Airflow. Python, R, SQL.
    Published 2 research papers on transformer architectures. PhD in Computer Science.
    """,
    """
    Frontend Engineer with 5 years building React.js and TypeScript applications.
    Strong expertise in state management (Redux, Zustand), performance optimization,
    and accessibility (WCAG 2.1). Experience with Node.js backends and GraphQL APIs.
    Built design systems used by 20+ product teams. Familiar with CI/CD and agile workflows.
    """,
    """
    Full Stack Developer skilled in Java Spring Boot, React, and PostgreSQL. Experience
    building fintech applications with strict compliance and security requirements.
    Implemented OAuth2 authentication and role-based access control. Familiar with
    Kafka for event streaming and Redis for caching. AWS Certified Solutions Architect.
    """,
    """
    Machine Learning Engineer with focus on computer vision. Expert in PyTorch, OpenCV,
    and YOLO object detection. Deployed real-time ML models using FastAPI and Docker.
    Experience optimizing model inference with ONNX and TensorRT. Built training pipelines
    on GPU clusters. Strong Python and C++ skills. Kaggle Grandmaster.
    """,
]

SAMPLE_JOB_DESCRIPTIONS = [
    """
    Senior Backend Engineer - Python/FastAPI
    We are looking for a backend engineer with strong Python skills. Must have experience
    with FastAPI or Django REST framework, PostgreSQL, Redis, and AWS. Familiarity with
    Docker, Kubernetes, and CI/CD pipelines required. Nice to have: experience with
    machine learning model deployment and REST API design at scale. 3+ years experience.
    """,
    """
    NLP / Machine Learning Engineer
    Join our AI team to build state-of-the-art language models. Requirements: PyTorch,
    Hugging Face Transformers, experience fine-tuning LLMs, strong Python skills.
    Responsibilities include building data pipelines, training NLP models, and deploying
    to production. PhD or Master's in CS/ML preferred. TF-IDF, BERT, cosine similarity knowledge a plus.
    """,
    """
    Frontend Software Engineer - React.js
    Build the next generation of our user-facing products. Required: React.js, TypeScript,
    GraphQL, performance optimization, and component library development. Experience with
    accessibility standards and design systems strongly preferred. 4+ years experience with
    modern JavaScript frameworks.
    """,
    """
    Data Engineer - Big Data & Pipelines
    Design and maintain scalable data pipelines. Requirements: Apache Spark, Airflow,
    Python, SQL, and cloud platforms (AWS/GCP). Experience with data warehousing (Snowflake,
    Redshift) and streaming (Kafka) preferred. Strong understanding of ETL processes.
    """,
]

# ─── Preprocessing ────────────────────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """
    Clean raw text before vectorization.
    
    INTERVIEW: Good preprocessing is often more impactful than model choice.
    Steps here: lowercase → remove special chars → collapse whitespace
    
    Production additions: stemming (PorterStemmer), lemmatization (spaCy),
    domain-specific stop words (e.g., "experience", "years" are noise in resumes)
    """
    text = text.lower()                                    # normalize case
    text = re.sub(r'[^a-z0-9\s]', ' ', text)              # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()               # collapse whitespace
    return text

# ─── Pipeline Class ───────────────────────────────────────────────────────────

class TalentMapPipeline:
    """
    End-to-end NLP pipeline for resume-job matching.
    
    Design Pattern: Fit once, transform many times (sklearn convention).
    - fit()       : learns vocabulary and IDF weights from corpus
    - transform() : converts new text into TF-IDF vector (no re-fitting)
    - rank()      : query → vector → cosine sim → sorted results
    
    INTERVIEW: This is the "offline" vs "online" split in ML systems:
    - Offline: fit TF-IDF on corpus (expensive, done periodically)
    - Online:  transform + rank at query time (fast, per-request)
    """

    def __init__(self):
        # TfidfVectorizer params — know these for interviews:
        # max_features: vocab size cap (memory/speed tradeoff)
        # ngram_range: (1,2) captures "machine learning" as one term
        # min_df: ignore terms appearing in < N docs (reduces noise)
        # max_df: ignore terms in > X% of docs (removes stop-word-like terms)
        # sublinear_tf: apply log(1+tf) — dampens effect of repeated terms
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),      # unigrams + bigrams
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,       # log normalization for TF
            stop_words='english',
        )
        self.corpus: List[str] = []           # raw texts
        self.processed_corpus: List[str] = [] # preprocessed texts
        self.tfidf_matrix = None              # shape: (n_docs, vocab_size)
        self.labels: List[str] = []           # "Resume" or "Job Description"
        self.is_fitted = False

    def fit(self, documents: List[str], labels: List[str] = None):
        """
        Fit the TF-IDF vectorizer on the full corpus.
        
        INTERVIEW: sklearn's fit_transform is equivalent to fit() + transform()
        but more efficient (single pass). Separate fit/transform matters when
        you need to transform new docs without changing the vocabulary.
        """
        self.corpus = documents
        self.processed_corpus = [preprocess_text(doc) for doc in documents]

        # Assign labels (Resumes first, then JDs — matches SAMPLE_* order)
        if labels:
            self.labels = labels
        else:
            n_resumes = len(SAMPLE_RESUMES)
            self.labels = (
                ["Resume"] * min(n_resumes, len(documents)) +
                ["Job Description"] * max(0, len(documents) - n_resumes)
            )

        # fit_transform: learns IDF from corpus AND transforms all docs in one shot
        # Result shape: (n_docs, n_features) — sparse matrix (most entries = 0)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.processed_corpus)
        self.is_fitted = True

    def _get_top_keywords(self, text: str, top_n: int = 6) -> List[str]:
        """
        Extract the most important TF-IDF keywords from a piece of text.
        
        INTERVIEW: This is what makes TF-IDF interpretable — you can show
        which terms drove the similarity score. BERT/neural methods can't do this.
        """
        processed = preprocess_text(text)
        vec = self.vectorizer.transform([processed])               # sparse (1, vocab)
        
        # Get feature names (vocabulary) and scores
        feature_names = np.array(self.vectorizer.get_feature_names_out())
        scores = vec.toarray()[0]                                  # dense array
        
        # Argsort descending — O(n log n) but vocab is bounded by max_features
        top_indices = scores.argsort()[::-1][:top_n]
        top_keywords = [feature_names[i] for i in top_indices if scores[i] > 0]
        return top_keywords

    def rank(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Rank all corpus documents by cosine similarity to the query.
        
        Time complexity: O(n * d) where n = num docs, d = vocab size
        Space complexity: O(n) for similarity scores
        
        INTERVIEW: For large corpora (millions of docs), use approximate nearest
        neighbors (FAISS, ScaNN, Annoy) — exact cosine sim doesn't scale.
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fit() before ranking")

        # Transform query into TF-IDF vector using the FITTED vocabulary
        # (no re-fitting — new terms not in vocab are simply ignored)
        query_vec = self.vectorizer.transform([preprocess_text(query)])

        # Cosine similarity: query (1, vocab) vs all docs (n_docs, vocab)
        # Result shape: (1, n_docs) — each value in [0, 1]
        scores = cosine_similarity(query_vec, self.tfidf_matrix)[0]

        # Rank by score descending — argsort trick is O(n log n)
        ranked_indices = scores.argsort()[::-1][:top_k]

        results = []
        for rank_pos, idx in enumerate(ranked_indices):
            results.append({
                "id": int(idx),
                "text": self.corpus[idx],
                "score": float(round(scores[idx], 4)),
                "label": self.labels[idx],
                "highlights": self._get_top_keywords(self.corpus[idx]),
            })
        return results

    def analyze_pair(self, resume: str, job_description: str) -> Dict:
        """
        Deep pairwise analysis: score + keyword breakdown for one resume + one JD.
        
        INTERVIEW: "Shared keywords" = intersection of top TF-IDF terms.
        This drives the "gap analysis" feature — tell candidates what to add.
        """
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fit() before analysis")

        # Vectorize both texts with the fitted vocabulary
        resume_vec = self.vectorizer.transform([preprocess_text(resume)])
        jd_vec     = self.vectorizer.transform([preprocess_text(job_description)])

        # Single cosine similarity between two vectors
        score = float(cosine_similarity(resume_vec, jd_vec)[0][0])

        resume_keywords = set(self._get_top_keywords(resume, top_n=10))
        job_keywords    = set(self._get_top_keywords(job_description, top_n=10))
        shared          = list(resume_keywords & job_keywords)

        # Simple thresholds — in production, calibrate on labeled match data
        if score >= 0.25:
            verdict = "Strong Match ✅"
        elif score >= 0.10:
            verdict = "Moderate Match ⚠️"
        else:
            verdict = "Weak Match ❌"

        return {
            "score": round(score, 4),
            "shared_keywords": shared,
            "resume_keywords": list(resume_keywords - job_keywords),
            "job_keywords": list(job_keywords - resume_keywords),
            "verdict": verdict,
        }

    def get_stats(self) -> Dict:
        """Corpus and vocabulary statistics for debugging and monitoring."""
        if not self.is_fitted:
            return {"error": "Pipeline not fitted"}
        return {
            "total_documents": len(self.corpus),
            "vocabulary_size": len(self.vectorizer.vocabulary_),
            "resumes": self.labels.count("Resume"),
            "job_descriptions": self.labels.count("Job Description"),
            "matrix_shape": list(self.tfidf_matrix.shape),
            "matrix_density": float(
                self.tfidf_matrix.nnz / (self.tfidf_matrix.shape[0] * self.tfidf_matrix.shape[1])
            ),  # % non-zero entries — TF-IDF matrices are very sparse (~1-5%)
        }