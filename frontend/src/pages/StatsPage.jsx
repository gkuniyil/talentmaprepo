/**
 * StatsPage.jsx — Corpus & Vocabulary Statistics
 * ============================================================
 * Displays metadata about the TF-IDF corpus:
 * - Document counts
 * - Vocabulary size
 * - Matrix sparsity (key ML concept)
 *
 * FAANG NOTE on Sparsity:
 * TF-IDF matrices are extremely sparse — most words appear in only a few docs.
 * A 1000-doc corpus with 5000-word vocab might have only 2-5% non-zero entries.
 * sklearn stores these as CSR (Compressed Sparse Row) matrices — O(nnz) space
 * vs O(n*d) for dense. CRITICAL for scalability.
 * ============================================================
 */

import { useEffect, useState } from "react";
import { API_BASE } from "../hooks/useApi";

export default function StatsPage() {
  const [stats, setStats]     = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState(null);

  // Fetch stats on mount — direct fetch for variety (vs useApi hook)
  useEffect(() => {
    fetch(`${API_BASE}/stats`)
      .then(r => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setStats)
      .catch(e => setError(e.message))
      .finally(() => setLoading(false));

    // No cleanup needed (no subscriptions/timers) — return nothing
  }, []); // [] = run once on mount

  if (loading) return <div className="loading-state">Loading stats…</div>;
  if (error)   return <div className="error-banner">⚠ {error} — Is the backend running?</div>;
  if (!stats)  return null;

  const sparsityPct = ((1 - stats.matrix_density) * 100).toFixed(1);
  const densityPct  = (stats.matrix_density * 100).toFixed(2);

  return (
    <div className="page">
      <div className="page-header">
        <h2 className="page-title">Corpus Stats</h2>
        <p className="page-desc">
          Metadata about the TF-IDF index. Sparsity and vocabulary size directly
          impact memory usage and query latency at scale.
        </p>
      </div>

      {/* Stat Cards */}
      <div className="stats-grid">
        <StatCard
          value={stats.total_documents}
          label="Total Documents"
          sub="resumes + job descriptions"
          icon="◈"
        />
        <StatCard
          value={stats.resumes}
          label="Resumes Indexed"
          sub="candidate profiles"
          icon="▣"
        />
        <StatCard
          value={stats.job_descriptions}
          label="Job Descriptions"
          sub="open positions"
          icon="◉"
        />
        <StatCard
          value={stats.vocabulary_size.toLocaleString()}
          label="Vocabulary Size"
          sub="unique tokens (unigrams + bigrams)"
          icon="⌖"
        />
      </div>

      {/* TF-IDF Matrix Info */}
      <div className="matrix-section">
        <h3 className="section-title">TF-IDF Matrix</h3>
        <div className="matrix-info">
          <div className="matrix-shape">
            Shape: <code>{stats.matrix_shape[0]} × {stats.matrix_shape[1]}</code>
            <span className="matrix-hint"> (docs × vocab)</span>
          </div>

          {/* Sparsity visualization */}
          <div className="sparsity-row">
            <span className="sparsity-label">Density</span>
            <div className="sparsity-bar-bg">
              <div
                className="sparsity-bar-fill"
                style={{ width: `${Math.min(densityPct * 10, 100)}%` }}
              />
            </div>
            <span className="sparsity-pct">{densityPct}% non-zero</span>
          </div>
          <p className="sparsity-note">
            {sparsityPct}% of entries are zero — sklearn stores this as a CSR
            (Compressed Sparse Row) matrix, using O(nnz) memory instead of O(n×d).
            At scale (millions of docs), this distinction is critical.
          </p>
        </div>
      </div>

      {/* Interview Cheat Sheet */}
      <div className="cheatsheet">
        <h3 className="section-title">⌖ Interview Cheat Sheet</h3>
        <div className="cheat-grid">
          {CHEAT_ITEMS.map((item) => (
            <div key={item.term} className="cheat-card">
              <div className="cheat-term">{item.term}</div>
              <div className="cheat-def">{item.def}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function StatCard({ value, label, sub, icon }) {
  return (
    <div className="stat-card">
      <div className="stat-icon">{icon}</div>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      <div className="stat-sub">{sub}</div>
    </div>
  );
}

const CHEAT_ITEMS = [
  { term: "TF-IDF",           def: "TF(t,d) × IDF(t). High for rare, specific terms. Low for common words like 'the'." },
  { term: "Cosine Similarity", def: "dot(A,B) / (‖A‖·‖B‖). Direction-based, length-invariant. Range [0,1] for TF-IDF." },
  { term: "Sparse Matrix",     def: "CSR format stores only non-zero entries. O(nnz) vs O(n·d) for dense." },
  { term: "Bigrams",           def: "ngram_range=(1,2) captures 'machine learning' as single term — improves precision." },
  { term: "Sublinear TF",      def: "log(1+tf) dampens repeated terms. Prevents 'python python python' from dominating." },
  { term: "BM25 vs TF-IDF",    def: "BM25 saturates TF (better for long docs). TF-IDF simpler. Both are bag-of-words." },
  { term: "FAISS",             def: "Facebook AI Similarity Search. Approximate nearest neighbors for billion-scale retrieval." },
  { term: "fit vs transform",  def: "fit() learns from corpus (offline). transform() converts new text using learned vocab (online)." },
];