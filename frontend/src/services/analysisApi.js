const configuredBase = import.meta.env.VITE_API_BASE_URL || import.meta.env.VITE_API_URL || 'http://localhost:4000/api';
export const API_BASE_URL = configuredBase.replace(/\/+$/, '').endsWith('/api')
  ? configuredBase.replace(/\/+$/, '')
  : `${configuredBase.replace(/\/+$/, '')}/api`;

export const MAX_VIDEO_UPLOAD_BYTES = Number(import.meta.env.VITE_MAX_VIDEO_UPLOAD_BYTES) || 100 * 1024 * 1024;

async function readError(response) {
  try {
    const body = await response.json();
    return body?.error || body?.detail || `Request failed with status ${response.status}`;
  } catch {
    return `Request failed with status ${response.status}`;
  }
}

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, options);
  if (!response.ok) {
    const error = new Error(await readError(response));
    error.status = response.status;
    throw error;
  }
  return response.json();
}

export function createAnalysisJob(file, signal) {
  const form = new FormData();
  form.append('video', file, file.name);
  return requestJson('/analysis-jobs', { method: 'POST', body: form, signal });
}

export function getAnalysisJob(analysisId, signal) {
  return requestJson(`/analysis-jobs/${encodeURIComponent(analysisId)}`, { signal });
}

export function getAnalysisResult(analysisId, signal) {
  return requestJson(`/analysis-jobs/${encodeURIComponent(analysisId)}/result`, { signal });
}

export async function downloadAnalysisArtifact(analysisId, artifactPath, signal) {
  const response = await fetch(
    `${API_BASE_URL}/analysis-jobs/${encodeURIComponent(analysisId)}/${artifactPath}`,
    { signal }
  );
  if (!response.ok) {
    const error = new Error(await readError(response));
    error.status = response.status;
    throw error;
  }
  const blob = await response.blob();
  const disposition = response.headers.get('content-disposition') || '';
  const filename = disposition.match(/filename="([^"]+)"/i)?.[1] || 'roadguard-analysis-download';
  return { blob, filename };
}
