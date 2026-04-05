/**
 * KeywordChip.jsx — Displays a single TF-IDF keyword token
 * type: "shared" | "resume" | "gap" | undefined (default/neutral)
 */
export default function KeywordChip({ word, type }) {
  return (
    <span className={`keyword-chip kw-chip-${type || "default"}`}>
      {word}
    </span>
  );
}