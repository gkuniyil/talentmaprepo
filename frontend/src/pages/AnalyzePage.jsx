/**
 * AnalyzePage.jsx — Deep Pairwise Analysis
 * ============================================================
 * Compare one specific resume vs one specific job description.
 * Shows: similarity score, shared keywords, gaps (what's missing).
 *
 * FAANG NOTES:
 * - "Explainability" / "Interpretability" is a hot topic in ML system design.
 *   TF-IDF is naturally interpretable — you can show exactly WHY the score is X.
 * - In production: add SHAP values, LIME, or attention visualization for neural models.
 * - File uploads use multipart/form-data NOT application/json
 * - Hidden input pattern: invisible file input triggered by a styled label
 * ============================================================
 */

import { useState } from "react";
import { useApi } from "../hooks/useApi";
import KeywordChip from "../components/KeywordChip";
import ScoreBar from "../components/ScoreBar";

// Sample data for demo — matches the backend's SAMPLE_* arrays
const SAMPLE_RESUME = `Software Engineer with 3 years of experience in Python, Django, and REST APIs.
Proficient in machine learning with scikit-learn and TensorFlow. Built scalable
microservices on AWS using Docker and Kubernetes. Strong background in SQL and
PostgreSQL. Experience with CI/CD pipelines using GitHub Actions.`;

const SAMPLE_JD = `Senior Backend Engineer - Python/FastAPI. We are looking for a backend engineer
with strong Python skills. Must have experience with FastAPI or Django REST framework,
PostgreSQL, Redis, and AWS. Familiarity with Docker, Kubernetes, and CI/CD pipelines
required. 3+ years experience.`;

export default function AnalyzePage() {
  const [resume, setResume] = useState("");
  const [jd, setJd]         = useState("");

  // NEW: state for PDF upload flow
  const [uploading, setUploading]     = useState(false);
  const [uploadError, setUploadError] = useState(null);

  const { data, loading, error, execute } = useApi("/analyze", "POST");

  const handleAnalyze = () => {
    if (!resume.trim() || !jd.trim()) return;
    execute({ resume, job_description: jd });
  };

  const fillSample = () => {
    setResume(SAMPLE_RESUME);
    setJd(SAMPLE_JD);
  };

  // NEW: handles PDF file selection and sends to backend
  const handlePdfUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setUploading(true);
    setUploadError(null);

    try {
      // FormData is how you send files over HTTP — not JSON
      // INTERVIEW: File uploads use multipart/form-data encoding,
      // not application/json. The browser handles encoding automatically
      // when you pass FormData to fetch.
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch("http://localhost:8000/extract-pdf", {
        method: "POST",
        body: formData,
        // IMPORTANT: do NOT set Content-Type header manually here.
        // Browser sets it automatically with the correct boundary string
        // for multipart/form-data. Setting it manually breaks the upload.
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Upload failed");
      }

      const data = await res.json();
      setResume(data.text); // auto-fills the resume text box

    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
      // Reset input so same file can be re-uploaded if needed
      e.target.value = "";
    }
  };

  return (
    <div className="page">
      <div className="page-header">
        <h2 className="page-title">Deep Analysis</h2>
        <p className="page-desc">
          Compare a specific resume against a job description. Get a match score,
          shared keywords, and a gap analysis showing what's missing.
        </p>
      </div>

      {/* ── Two-Column Input ── */}
      <div className="dual-input">

        {/* ── Resume Column — NOW HAS PDF UPLOAD ── */}
        <div className="input-col">
          <label className="input-label">◈ Resume</label>

          {/* Hidden input pattern — real file input is invisible,
              triggered by clicking the styled label below it.
              This gives full control over button appearance. */}
          <div style={{ marginBottom: "0.5rem", display: "flex", alignItems: "center", gap: "0.75rem" }}>
            <input
              type="file"
              accept=".pdf"
              id="pdf-upload"
              style={{ display: "none" }}
              onChange={handlePdfUpload}
            />
            <label
              htmlFor="pdf-upload"
              style={{
                cursor: uploading ? "not-allowed" : "pointer",
                background: "transparent",
                border: "1px solid var(--border-light)",
                borderRadius: "var(--radius)",
                padding: "0.4rem 0.875rem",
                fontFamily: "var(--font-mono)",
                fontSize: "0.7rem",
                color: uploading ? "var(--text-muted)" : "var(--text-secondary)",
                transition: "border-color 0.15s, color 0.15s",
              }}
            >
              {uploading ? "Extracting…" : "⌖ Upload PDF Resume"}
            </label>

            {/* Show error inline next to the button if upload fails */}
            {uploadError && (
              <span style={{ color: "var(--red)", fontFamily: "var(--font-mono)", fontSize: "0.7rem" }}>
                {uploadError}
              </span>
            )}
          </div>

          <textarea
            className="text-area"
            value={resume}
            onChange={(e) => setResume(e.target.value)}
            placeholder="Paste resume text here or upload a PDF above…"
            rows={10}
          />
        </div>

        <div className="input-divider">vs</div>

        {/* ── JD Column — unchanged ── */}
        <div className="input-col">
          <label className="input-label">◉ Job Description</label>
          <textarea
            className="text-area"
            value={jd}
            onChange={(e) => setJd(e.target.value)}
            placeholder="Paste job description here…"
            rows={10}
          />
        </div>
      </div>

      <div className="analyze-controls">
        <button className="btn-secondary" onClick={fillSample}>
          Load Sample Data
        </button>
        <button
          className="btn-primary"
          onClick={handleAnalyze}
          disabled={loading || !resume.trim() || !jd.trim()}
        >
          {loading ? "Analyzing…" : "◈ Analyze Match"}
        </button>
      </div>

      {error && (
        <div className="error-banner">
          ⚠ {error} — Make sure the FastAPI backend is running on port 8000
        </div>
      )}

      {/* ── Analysis Results ── */}
      {data && (
        <div className="analysis-results">
          {/* Verdict Banner */}
          <div className={`verdict-banner ${getVerdictClass(data.score)}`}>
            <span className="verdict-score">{(data.score * 100).toFixed(1)}%</span>
            <div>
              <div className="verdict-text">{data.verdict}</div>
              <ScoreBar score={data.score} wide />
            </div>
          </div>

          {/* Keyword Grid */}
          <div className="keyword-grid">
            <KeywordSection
              title="✓ Shared Keywords"
              subtitle="Appear in both — strong alignment signals"
              keywords={data.shared_keywords}
              type="shared"
            />
            <KeywordSection
              title="△ Resume Only"
              subtitle="In resume but not in JD — extra skills"
              keywords={data.resume_keywords}
              type="resume"
            />
            <KeywordSection
              title="✗ JD Gaps"
              subtitle="In JD but not resume — consider adding"
              keywords={data.job_keywords}
              type="gap"
            />
          </div>
        </div>
      )}
    </div>
  );
}

function KeywordSection({ title, subtitle, keywords, type }) {
  return (
    <div className={`keyword-section kw-${type}`}>
      <h4 className="kw-title">{title}</h4>
      <p className="kw-subtitle">{subtitle}</p>
      <div className="kw-chips">
        {keywords.length === 0
          ? <span className="kw-empty">None</span>
          : keywords.map((kw) => <KeywordChip key={kw} word={kw} type={type} />)
        }
      </div>
    </div>
  );
}

function getVerdictClass(score) {
  if (score >= 0.25) return "verdict-strong";
  if (score >= 0.10) return "verdict-moderate";
  return "verdict-weak";
}