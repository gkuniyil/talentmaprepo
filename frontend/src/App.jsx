/**
 * Talent Map - React Frontend
 * ============================================================
 * FAANG INTERVIEW NOTES:
 *
 * React Core Concepts to Know:
 * - useState: local component state, triggers re-render on change
 * - useEffect: side effects (API calls, subscriptions) after render
 *   - [] dependency array = run once on mount (like componentDidMount)
 *   - [dep] = run when dep changes
 *   - return fn = cleanup (like componentWillUnmount)
 * - useCallback: memoize functions so child components don't re-render
 * - useMemo: memoize expensive computed values
 * - Context API: global state without prop-drilling (lightweight Redux)
 *
 * Component Patterns:
 * - Container/Presentational split: containers fetch data, presentational renders it
 * - Lifting state up: share state by moving it to nearest common ancestor
 * - Controlled components: form inputs driven by React state (value + onChange)
 *
 * Performance:
 * - React.memo: skip re-render if props haven't changed
 * - Key prop on lists: helps React's diffing algorithm (reconciliation)
 * - Avoid anonymous functions in JSX renders (creates new fn each render)
 * ============================================================
 */

import { useState } from "react";
import SearchPage from "./pages/SearchPage";
import AnalyzePage from "./pages/AnalyzePage";
import StatsPage from "./pages/StatsPage";
import "./App.css";

// Simple hash-based router — in production use React Router v6
const TABS = [
  { id: "search",  label: "Search & Rank",   icon: "⌖" },
  { id: "analyze", label: "Deep Analysis",    icon: "◈" },
  { id: "stats",   label: "Corpus Stats",     icon: "◉" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("search");

  return (
    <div className="app">
      {/* ── Header ── */}
      <header className="app-header">
        <div className="header-brand">
          <span className="brand-icon">◈</span>
          <div>
            <h1 className="brand-title">TALENT MAP</h1>
            <p className="brand-sub">TF-IDF · Cosine Similarity · FastAPI · React</p>
          </div>
        </div>

        {/* ── Tab Navigation ── */}
        <nav className="tab-nav">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <span className="tab-icon">{tab.icon}</span>
              {tab.label}
            </button>
          ))}
        </nav>
      </header>

      {/* ── Main Content ── */}
      <main className="app-main">
        {activeTab === "search"  && <SearchPage  />}
        {activeTab === "analyze" && <AnalyzePage />}
        {activeTab === "stats"   && <StatsPage   />}
      </main>

      <footer className="app-footer">
        <span>Talent Map · Python + FastAPI + React · TF-IDF NLP Pipeline</span>
      </footer>
    </div>
  );
}