/**
 * ScoreBar.jsx — Animated similarity score progress bar
 *
 * FAANG: Reusable "dumb" (presentational) components — takes props, renders UI.
 * No internal state, no side effects. Easy to test in isolation.
 */
export default function ScoreBar({ score, wide = false }) {
  const pct = Math.min(score * 100, 100);

  // Color thresholds — same logic as backend verdict
  const color =
    pct >= 25 ? "var(--green)"  :
    pct >= 10 ? "var(--amber)"  :
                "var(--red)";

  return (
    <div className={`score-bar-bg ${wide ? "score-bar-wide" : ""}`}>
      <div
        className="score-bar-fill"
        style={{
          width: `${pct * (wide ? 1 : 4)}%`,  // scale for readability in small bars
          maxWidth: "100%",
          backgroundColor: color,
        }}
      />
    </div>
  );
}