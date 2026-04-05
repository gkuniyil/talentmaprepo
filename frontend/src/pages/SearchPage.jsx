/**
 * SearchPage.jsx — TF-IDF Ranking Interface
 * ============================================================
 * Renders the main search experience:
 *  1. Query input (job description or resume text)
 *  2. Quick-fill buttons from sample data
 *  3. Ranked results with similarity scores and keyword highlights
 *
 * FAANG NOTES:
 * - Controlled inputs: value driven by state, onChange updates state
 * - Conditional rendering: {condition && <Component />} OR ternary
 * - List rendering: .map() with unique key prop (never use array index as key
 *   if list can reorder — use stable IDs)
 * ============================================================
 */

import { useState } from "react";
import { useApi } from "../hooks/useApi";
import ScoreBar from "../components/ScoreBar";
import KeywordChip from "../components/KeywordChip";

// Sample queries for quick demo — in production these come from the backend
const SAMPLE_QUERIES = [
  { label: "Python Backend Role", text: "Senior backend engineer with Python, FastAPI, PostgreSQL, Docker, AWS, and REST API design experience" },
  { label: "NLP Engineer Role",   text: "Machine learning engineer with PyTorch, Hugging Face, BERT fine-tuning, and NLP pipeline experience" },
  { label: "React Frontend Role", text: "Frontend engineer expert in React.js TypeScript Redux performance optimization and accessibility" },
];

export default function SearchPage() {
  // Controlled component state — React owns the input value
  const [query, setQuery]   = useState("");
  const [topK, setTopK]     = useState(5);
  const [hasSearched, setHasSearched] = useState(false);

  // Custom hook gives us: data (results), loading, error, execute (trigger fn)
  const { data, loading, error, execute } = useApi("/rank", "POST");

  const handleSearch = async () => {
    if (!query.trim()) return;
    setHasSearched(true);
    await execute({ query, top_k: topK });
  };

  // Allow search on Enter key — common UX pattern
  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSearch();
    }
  };

  return (
    <div className="page">
      <div className="page-header">
        <h2 className="page-title">Search & Rank</h2>
        <p className="page-desc">
          Enter a job description or resume — the engine ranks all indexed documents
          by TF-IDF cosine similarity and returns the closest matches.
        </p>
      </div>

      {/* ── Query Input ── */}
      <div className="search-box">
        <textarea
          className="query-input"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Paste a job description or resume here…  (Shift+Enter for newline, Enter to search)"
          rows={5}
        />

        <div className="search-controls">
          {/* Top-K selector */}
          <div className="topk-control">
            <label className="control-label">Results</label>
            <select
              className="topk-select"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
            >
              {[3, 5, 8].map(n => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </div>

          <button
            className="btn-primary"
            onClick={handleSearch}
            disabled={loading || !query.trim()}
          >
            {loading ? "Ranking…" : "⌖ Rank Documents"}
          </button>
        </div>

        {/* Quick-fill sample queries */}
        <div className="sample-queries">
          <span className="sample-label">Try:</span>
          {SAMPLE_QUERIES.map((q) => (
            <button
              key={q.label}
              className="sample-chip"
              onClick={() => setQuery(q.text)}
            >
              {q.label}
            </button>
          ))}
        </div>
      </div>

      {/* ── Error State ── */}
      {error && (
        <div className="error-banner">
          ⚠ {error} — Make sure the FastAPI backend is running on port 8000
        </div>
      )}

      {/* ── Results ── */}
      {data && data.results && (
        <div className="results-section">
          <div className="results-header">
            <h3 className="results-title">
              Top {data.results.length} matches from {data.total_docs} documents
            </h3>
          </div>

          <div className="results-list">
            {data.results.map((result, idx) => (
              /**
               * INTERVIEW: key must be stable and unique within the list.
               * Using result.id (database ID) is better than array index
               * because if results reorder, React can reuse DOM nodes correctly.
               */
              <ResultCard key={result.id} result={result} rank={idx + 1} />
            ))}
          </div>
        </div>
      )}

      {/* ── Empty State ── */}
      {!hasSearched && !loading && (
        <div className="empty-state">
          <div className="empty-icon">◈</div>
          <p>Enter a query above to rank resumes and job descriptions</p>
        </div>
      )}
    </div>
  );
}

/**
 * ResultCard — displays a single ranked document.
 * Kept as a separate component for reusability and readability.
 * INTERVIEW: Small, single-responsibility components are easier to test.
 */
function ResultCard({ result, rank }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className={`result-card ${result.label === "Resume" ? "card-resume" : "card-jd"}`}>
      <div className="card-header">
        {/* Rank badge */}
        <div className="rank-badge">#{rank}</div>

        {/* Document type label */}
        <span className={`doc-label ${result.label === "Resume" ? "label-resume" : "label-jd"}`}>
          {result.label}
        </span>

        {/* Similarity score */}
        <div className="score-section">
          <span className="score-value">{(result.score * 100).toFixed(1)}%</span>
          <ScoreBar score={result.score} />
        </div>
      </div>

      {/* Keyword highlights */}
      {result.highlights.length > 0 && (
        <div className="keywords-row">
          {result.highlights.map((kw) => (
            <KeywordChip key={kw} word={kw} />
          ))}
        </div>
      )}

      {/* Document text preview */}
      <div className="card-text">
        {expanded ? result.text : result.text.substring(0, 200) + "…"}
        <button className="expand-btn" onClick={() => setExpanded(!expanded)}>
          {expanded ? "Show less" : "Show more"}
        </button>
      </div>
    </div>
  );
}