"""
Talent Map - FastAPI Backend
==============================
FAANG Interview Notes:
- FastAPI uses Python type hints + Pydantic for auto validation & docs (/docs endpoint)
- ASGI (Async Server Gateway Interface) = handles async requests natively
- Middleware order matters: CORS must wrap the app before any route handlers
- TF-IDF = Term Frequency * Inverse Document Frequency (penalizes common words)
- Cosine similarity = dot(A,B) / (||A|| * ||B||) — ranges [-1, 1], 1 = identical
- sklearn's TfidfVectorizer handles tokenization, stop words, and normalization
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import io
from PyPDF2 import PdfReader

# Import our NLP pipeline module
from pipeline import TalentMapPipeline, SAMPLE_RESUMES, SAMPLE_JOB_DESCRIPTIONS

# ─── App Setup ────────────────────────────────────────────────────────────────
# FastAPI auto-generates OpenAPI (Swagger) docs at /docs — huge for FAANG demos
app = FastAPI(
    title="Talent Map API",
    description="NLP-powered resume ↔ job description ranking engine",
    version="1.0.0",
)

# CORS: allows the React frontend (running on different port) to call this API
# In production: replace ["*"] with your actual frontend domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # wildcard = allow all origins (dev only)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global Pipeline Instance ─────────────────────────────────────────────────
# INTERVIEW TIP: In real systems, initialize expensive objects ONCE at startup,
# not per-request. This avoids re-fitting TF-IDF on every call.
pipeline = TalentMapPipeline()
pipeline.fit(SAMPLE_RESUMES + SAMPLE_JOB_DESCRIPTIONS)  # fit on all docs

# ─── Request / Response Models (Pydantic) ─────────────────────────────────────
# Pydantic validates types at runtime and generates JSON schema automatically.
# INTERVIEW: Pydantic v2 uses Rust under the hood — ~5-50x faster than v1

class RankRequest(BaseModel):
    query: str                         # job description or resume text
    top_k: Optional[int] = 5          # how many results to return

class RankResult(BaseModel):
    id: int
    text: str
    score: float                       # cosine similarity score [0, 1]
    label: str                         # e.g. "Resume" or "Job Description"
    highlights: List[str]              # top TF-IDF keywords for explainability

class RankResponse(BaseModel):
    query: str
    results: List[RankResult]
    total_docs: int

class AnalyzeRequest(BaseModel):
    resume: str
    job_description: str

class AnalyzeResponse(BaseModel):
    score: float
    shared_keywords: List[str]
    resume_keywords: List[str]
    job_keywords: List[str]
    verdict: str                       # "Strong Match", "Moderate", "Weak"

# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Health check — always have one for load balancers / k8s probes."""
    return {"status": "ok", "message": "Talent Map API is running"}

@app.get("/documents")
def get_documents():
    """
    Returns all indexed documents (resumes + JDs).
    INTERVIEW: In production this would query a database (Postgres, Mongo, etc.)
    """
    docs = []
    for i, text in enumerate(SAMPLE_RESUMES):
        docs.append({"id": i, "label": "Resume", "text": text, "preview": text[:120] + "..."})
    for j, text in enumerate(SAMPLE_JOB_DESCRIPTIONS):
        docs.append({"id": len(SAMPLE_RESUMES) + j, "label": "Job Description", "text": text, "preview": text[:120] + "..."})
    return {"documents": docs, "total": len(docs)}

@app.post("/rank", response_model=RankResponse)
def rank_documents(request: RankRequest):
    """
    Core endpoint: given a query (resume or JD), rank all indexed docs by TF-IDF cosine similarity.

    INTERVIEW NOTES on TF-IDF:
    - TF(t, d)  = count(t in d) / total_words(d)
    - IDF(t)    = log(N / df(t))  where df = docs containing term t
    - TF-IDF(t, d) = TF * IDF   → high for rare but relevant terms
    - Cosine similarity is direction-based, so doc length doesn't skew results
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    results = pipeline.rank(request.query, top_k=request.top_k)
    return RankResponse(
        query=request.query,
        results=results,
        total_docs=len(SAMPLE_RESUMES) + len(SAMPLE_JOB_DESCRIPTIONS),
    )

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_match(request: AnalyzeRequest):
    """
    Deep-dive: compare a specific resume vs. a specific job description.
    Returns score + keyword breakdown for explainability.

    INTERVIEW: Explainability is critical in ML systems — "why did the model rank X?"
    TF-IDF is inherently interpretable (vs. black-box embeddings like BERT).
    """
    if not request.resume.strip() or not request.job_description.strip():
        raise HTTPException(status_code=400, detail="Resume and job description cannot be empty")

    result = pipeline.analyze_pair(request.resume, request.job_description)
    return result

@app.get("/stats")
def get_stats():
    """
    Vocabulary and corpus statistics.
    INTERVIEW: Knowing corpus stats helps debug model quality (sparse vocab = bad results)
    """
    return pipeline.get_stats()

@app.post("/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)):
    """
    Accepts a PDF file upload, extracts and returns the raw text.
    
    INTERVIEW NOTES:
    - UploadFile = FastAPI's type for file uploads (multipart/form-data)
    - async/await: file reading is I/O bound so we use async to not block
      other requests while waiting for the file to be read
    - io.BytesIO: wraps raw bytes into a file-like object that PyPDF2 can read
    - In production: you'd upload to S3 and process asynchronously via a queue
      (SQS + Lambda) rather than processing inline in the request
    """
    # Validate it's actually a PDF before doing anything
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")

    try:
        # Read the raw bytes from the uploaded file
        contents = await file.read()
        
        # Wrap bytes in BytesIO so PyPDF2 can treat it like a file on disk
        # INTERVIEW: BytesIO lets you work with bytes in memory without
        # writing to disk — faster and cleaner for small files
        pdf_reader = PdfReader(io.BytesIO(contents))
        
        # Loop through every page and extract text
        # PyPDF2 processes one page at a time
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        
        if not text.strip():
            raise HTTPException(
                status_code=422, 
                detail="Could not extract text — PDF may be scanned/image-based"
            )
        
        return {"text": text.strip(), "pages": len(pdf_reader.pages)}

    except HTTPException:
        raise  # re-raise our own errors as-is
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {str(e)}")

# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # uvicorn = ASGI server. workers > 1 for production (use gunicorn + uvicorn workers)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
