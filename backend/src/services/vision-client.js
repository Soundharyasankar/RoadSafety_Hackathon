import fs from 'node:fs';
import { once } from 'node:events';
import { Readable } from 'node:stream';
import { randomUUID } from 'node:crypto';

const SAFE_ANALYSIS_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const REPORT_TYPES = new Set(['json', 'candidate-events-csv', 'hotspot-zones-csv']);
const SAFE_CONTENT_DISPOSITION = /^attachment;\s*filename="([A-Za-z0-9._-]{1,200})"$/i;

export class VisionServiceError extends Error {
  constructor(message, status = 503) {
    super(message);
    this.name = 'VisionServiceError';
    this.status = status;
  }
}

export function isSafeAnalysisId(value) {
  return typeof value === 'string' && SAFE_ANALYSIS_ID.test(value);
}

function safeError(status) {
  if (status === 404) return new VisionServiceError('analysis job not found', 404);
  if (status === 409) return new VisionServiceError('analysis is not complete', 409);
  if (status === 422) return new VisionServiceError('video analysis failed', 422);
  if (status === 400) return new VisionServiceError('invalid analysis request', 400);
  if (status === 503) return new VisionServiceError('vision service is busy', 503);
  return new VisionServiceError('vision service request failed', 502);
}

export function parseJsonResponse(response) {
  return response.text().then((text) => {
    try {
      return JSON.parse(text);
    } catch {
      throw new VisionServiceError('vision service returned an invalid response', 502);
    }
  });
}

function assertSafeJob(job) {
  if (!job || typeof job !== 'object' || typeof job.analysis_id !== 'string' || !isSafeAnalysisId(job.analysis_id)) {
    throw new VisionServiceError('vision service returned an invalid job', 502);
  }
  if (!['queued', 'processing', 'completed', 'failed'].includes(job.status)) {
    throw new VisionServiceError('vision service returned an invalid job', 502);
  }
  return {
    analysis_id: job.analysis_id,
    status: job.status,
    original_filename: typeof job.original_filename === 'string' ? job.original_filename : '',
    created_at: job.created_at ?? null,
    completed_at: job.completed_at ?? null,
    progress: job.progress ?? null,
    summary: job.summary ?? null,
    artifacts: job.artifacts ?? {},
    error: job.error ?? null
  };
}

async function requestJson(url, options = {}, timeoutMs) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    let response;
    try {
      response = await fetch(url, { ...options, signal: controller.signal });
    } catch {
      throw new VisionServiceError('vision service is unavailable', 503);
    }
    if (!response.ok) {
      throw safeError(response.status);
    }
    return await parseJsonResponse(response);
  } catch (error) {
    if (error instanceof VisionServiceError) throw error;
    throw new VisionServiceError('vision service is unavailable', 503);
  } finally {
    clearTimeout(timeout);
  }
}

async function* multipartBody(filePath, filename, contentType, boundary) {
  const prefix = Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="video"; filename="${filename}"\r\nContent-Type: ${contentType}\r\n\r\n`
  );
  const suffix = Buffer.from(`\r\n--${boundary}--\r\n`);
  yield prefix;
  for await (const chunk of fs.createReadStream(filePath)) yield chunk;
  yield suffix;
}

export async function createVisionJob({ baseUrl, filePath, filename, contentType, timeoutMs }) {
  const boundary = `----roadguard-${randomUUID()}`;
  const response = await fetch(`${baseUrl}/analysis-jobs`, {
    method: 'POST',
    headers: { 'content-type': `multipart/form-data; boundary=${boundary}` },
    body: Readable.from(multipartBody(filePath, filename, contentType, boundary)),
    duplex: 'half',
    signal: AbortSignal.timeout(timeoutMs)
  }).catch((error) => {
    if (error instanceof VisionServiceError) throw error;
    throw new VisionServiceError('vision service is unavailable', 503);
  });

  if (!response.ok) throw safeError(response.status);
  const result = await parseJsonResponse(response);
  if (!result || typeof result.analysis_id !== 'string' || !isSafeAnalysisId(result.analysis_id) || result.status !== 'queued') {
    throw new VisionServiceError('vision service returned an invalid job response', 502);
  }
  return { analysis_id: result.analysis_id, status: 'queued' };
}

export async function getVisionJob({ baseUrl, analysisId, timeoutMs }) {
  const job = await requestJson(`${baseUrl}/analysis-jobs/${encodeURIComponent(analysisId)}`, {}, timeoutMs);
  return assertSafeJob(job);
}

export async function getVisionResult({ baseUrl, analysisId, timeoutMs }) {
  const result = await requestJson(`${baseUrl}/analysis-jobs/${encodeURIComponent(analysisId)}/result`, {}, timeoutMs);
  if (!result || result.analysis_id !== analysisId || result.status !== 'completed' || !result.result) {
    throw new VisionServiceError('vision service returned an invalid result', 502);
  }
  return result;
}

export function validateReportType(reportType) {
  return REPORT_TYPES.has(reportType);
}

export async function getVisionArtifact({ baseUrl, analysisId, path, timeoutMs, expectedContentType }) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    let response;
    try {
      response = await fetch(`${baseUrl}/analysis-jobs/${encodeURIComponent(analysisId)}/${path}`, { signal: controller.signal });
    } catch {
      throw new VisionServiceError('vision service is unavailable', 503);
    }
    if (!response.ok) throw safeError(response.status);
    const disposition = response.headers.get('content-disposition') || '';
    const match = SAFE_CONTENT_DISPOSITION.exec(disposition);
    if (!match) throw new VisionServiceError('vision service returned an invalid download', 502);
    clearTimeout(timeout);
    return {
      body: response.body,
      contentType: expectedContentType || 'application/octet-stream',
      filename: match[1],
      controller
    };
  } catch (error) {
    clearTimeout(timeout);
    if (error instanceof VisionServiceError) throw error;
    throw new VisionServiceError('vision service is unavailable', 503);
  }
}

export async function streamToResponse(artifact, response) {
  const stream = Readable.fromWeb(artifact.body);
  response.once('close', () => artifact.controller.abort());
  stream.on('error', () => response.destroy());
  stream.pipe(response);
  await once(response, 'finish').catch(() => {});
}
