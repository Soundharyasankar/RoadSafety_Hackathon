export const LATEST_ANALYSIS_KEY = 'roadguard.latestAnalysis';

function isSummary(summary) {
  return summary && typeof summary === 'object' && !Array.isArray(summary);
}

export function readLatestAnalysis() {
  try {
    const stored = JSON.parse(localStorage.getItem(LATEST_ANALYSIS_KEY) || 'null');
    return stored
      && typeof stored === 'object'
      && stored.status === 'completed'
      && typeof stored.analysis_id === 'string'
      && isSummary(stored.summary)
      ? stored
      : null;
  } catch {
    return null;
  }
}

export function persistCompletedAnalysis(job) {
  const compact = {
    analysis_id: job.analysis_id,
    status: job.status,
    original_filename: job.original_filename,
    completed_at: job.completed_at,
    summary: job.summary
  };
  try {
    localStorage.setItem(LATEST_ANALYSIS_KEY, JSON.stringify(compact));
  } catch {
    // The dashboard can still use the in-memory result when storage is unavailable.
  }
}
