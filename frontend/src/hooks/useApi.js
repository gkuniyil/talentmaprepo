/**
 * useApi.js — Custom React Hook for API Calls
 * ============================================================
 * FAANG INTERVIEW: Custom hooks are one of the most important React patterns.
 *
 * Rules of Hooks:
 * 1. Only call hooks at top level (not inside loops, conditions, or nested fns)
 * 2. Only call hooks from React functions (components or other hooks)
 * 3. Hook name MUST start with "use" — React linter enforces this
 *
 * Why custom hooks?
 * - Extract and REUSE stateful logic across components
 * - Keep components clean (just rendering logic)
 * - Composable — hooks can call other hooks
 *
 * This hook encapsulates: loading state, error handling, and data state
 * — a pattern you'll see in every production React codebase.
 * ============================================================
 */

import { useState, useCallback } from "react";

const API_BASE = "http://localhost:8000";  // FastAPI server URL

/**
 * Generic fetch wrapper with loading/error state management.
 * 
 * Returns: { data, loading, error, execute }
 * - execute: function to trigger the API call with any args
 * - useCallback: prevents this fn from being recreated on every render
 *   (important when passed as a prop to child components → avoids infinite loops)
 */
export function useApi(endpoint, method = "GET") {
  const [data, setData]       = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  // useCallback memoizes the function — only recreated if endpoint/method changes
  const execute = useCallback(async (body = null) => {
    setLoading(true);
    setError(null);

    try {
      const options = {
        method,
        headers: { "Content-Type": "application/json" },
      };

      // Only include body for non-GET requests
      if (body && method !== "GET") {
        options.body = JSON.stringify(body);
      }

      const res = await fetch(`${API_BASE}${endpoint}`, options);

      // INTERVIEW: Always check response.ok before parsing JSON
      // .ok = status in [200, 299]. Fetch does NOT throw on 4xx/5xx!
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }

      const json = await res.json();
      setData(json);
      return json;  // also return for one-off use in event handlers

    } catch (err) {
      // Network errors (CORS, server down) also land here
      setError(err.message || "Unknown error");
      return null;
    } finally {
      // finally always runs — ensures loading resets even on error
      setLoading(false);
    }
  }, [endpoint, method]);

  return { data, loading, error, execute };
}

/**
 * Simplified hook for fetching data on mount (GET requests).
 * Wraps useApi and automatically triggers on component mount.
 */
export function useFetch(endpoint) {
  const { data, loading, error, execute } = useApi(endpoint, "GET");

  // useEffect with [] = runs once after initial render (componentDidMount equivalent)
  // INTERVIEW: If you put `execute` in deps array and it's not memoized with
  // useCallback, you get an infinite loop: render → effect → setState → render...
  const [hasFetched, setHasFetched] = useState(false);
  if (!hasFetched) {
    setHasFetched(true);
    execute();
  }

  return { data, loading, error, refetch: execute };
}

export { API_BASE };