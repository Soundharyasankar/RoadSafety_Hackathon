import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { Router } from 'express';
import {
  VisionServiceError,
  createVisionJob,
  getVisionArtifact,
  getVisionJob,
  getVisionResult,
  isSafeAnalysisId,
  streamToResponse,
  validateReportType
} from '../services/vision-client.js';

const VIDEO_EXTENSIONS = new Set(['.mp4', '.avi', '.mov', '.mkv']);
const VIDEO_TYPES = new Map([
  ['.mp4', 'video/mp4'],
  ['.avi', 'video/x-msvideo'],
  ['.mov', 'video/quicktime'],
  ['.mkv', 'video/x-matroska']
]);

function parseLimit(value, fallback) {
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < 1) return fallback;
  return parsed;
}

function headerValue(headers, name) {
  return headers[name.toLowerCase()] || headers[name] || '';
}

async function saveMultipartVideo(request, destination, maxBytes) {
  const contentType = headerValue(request.headers, 'content-type');
  const match = /^multipart\/form-data;\s*boundary="?([^";]+)"?/i.exec(contentType);
  if (!match) throw new VisionServiceError('multipart video upload is required', 400);
  const boundary = Buffer.from(`\r\n--${match[1]}`);
  let buffer = Buffer.alloc(0);
  let headersParsed = false;
  let filename = '';
  let inputType = '';
  let bytes = 0;
  let foundEnd = false;
  const handle = await fs.open(destination, 'w');

  const writeBody = async (chunk) => {
    if (!chunk.length) return;
    bytes += chunk.length;
    if (bytes > maxBytes) throw new VisionServiceError('uploaded video exceeds the configured size limit', 413);
    await handle.write(chunk);
  };

  try {
    for await (const chunk of request) {
      buffer = Buffer.concat([buffer, chunk]);
      if (!headersParsed) {
        const headerEnd = buffer.indexOf(Buffer.from('\r\n\r\n'));
        if (headerEnd < 0) {
          if (buffer.length > 16 * 1024) throw new VisionServiceError('invalid multipart upload', 400);
          continue;
        }
        const headers = buffer.subarray(0, headerEnd).toString('utf8');
        const disposition = /content-disposition:\s*form-data;\s*name="([^"]+)"(?:;\s*filename="([^"]*)")?/i.exec(headers);
        const type = /content-type:\s*([^\s;]+)/i.exec(headers);
        if (!disposition || disposition[1] !== 'video' || !disposition[2]) {
          throw new VisionServiceError('multipart field video is required', 400);
        }
        const displayFilename = path.basename(disposition[2]);
        filename = displayFilename.replace(/[^\x20-\x7e]/g, '_').replace(/"/g, '_');
        inputType = type?.[1] || '';
        if (!VIDEO_EXTENSIONS.has(path.extname(displayFilename).toLowerCase())) {
          throw new VisionServiceError('supported video formats: mp4, avi, mov, mkv', 400);
        }
        headersParsed = true;
        buffer = buffer.subarray(headerEnd + 4);
      }

      const boundaryIndex = buffer.indexOf(boundary);
      if (boundaryIndex >= 0) {
        const ending = buffer.subarray(boundaryIndex + boundary.length);
        if (ending.length < 2) {
          await writeBody(buffer.subarray(0, boundaryIndex));
          buffer = buffer.subarray(boundaryIndex);
          continue;
        }
        if (ending.subarray(0, 2).equals(Buffer.from('\r\n'))) {
          await writeBody(buffer.subarray(0, boundaryIndex));
          throw new VisionServiceError('unexpected additional multipart field', 400);
        }
        if (!ending.subarray(0, 2).equals(Buffer.from('--'))) {
          const contentEnd = boundaryIndex + 2;
          await writeBody(buffer.subarray(0, contentEnd));
          buffer = buffer.subarray(contentEnd);
          continue;
        }
        await writeBody(buffer.subarray(0, boundaryIndex));
        foundEnd = true;
        break;
      }
      const keep = boundary.length;
      if (buffer.length > keep) {
        await writeBody(buffer.subarray(0, buffer.length - keep));
        buffer = buffer.subarray(buffer.length - keep);
      }
    }
    if (!foundEnd) {
      const boundaryIndex = buffer.indexOf(boundary);
      const ending = boundaryIndex >= 0 ? buffer.subarray(boundaryIndex + boundary.length) : Buffer.alloc(0);
      if (boundaryIndex >= 0 && ending.subarray(0, 2).equals(Buffer.from('--'))) {
        await writeBody(buffer.subarray(0, boundaryIndex));
        foundEnd = true;
      }
    }
    if (!foundEnd || !headersParsed || bytes === 0) {
      throw new VisionServiceError(bytes === 0 ? 'uploaded video is empty' : 'invalid multipart upload', 400);
    }
    const suffix = path.extname(filename).toLowerCase();
    return { filename, contentType: VIDEO_TYPES.get(suffix) || inputType || 'application/octet-stream' };
  } finally {
    await handle.close();
  }
}

function sendError(error, response) {
  if (error instanceof VisionServiceError) {
    return response.status(error.status).json({ error: error.message });
  }
  return response.status(502).json({ error: 'vision service request failed' });
}

export function createAnalysisJobsRouter({
  visionServiceUrl = process.env.VISION_SERVICE_URL || 'http://localhost:8000',
  maxUploadBytes = parseLimit(process.env.MAX_VIDEO_UPLOAD_BYTES, 100 * 1024 * 1024),
  requestTimeoutMs = parseLimit(process.env.VISION_SERVICE_TIMEOUT_MS, 120000),
  uploadDirectory = path.join(os.tmpdir(), 'roadguard-uploads')
} = {}) {
  const router = Router();
  const baseUrl = visionServiceUrl.replace(/\/+$/, '');

  router.post('/', async (request, response) => {
    const uploadPath = path.join(uploadDirectory, `${randomUUID()}.upload`);
    try {
      await fs.mkdir(uploadDirectory, { recursive: true });
      const upload = await saveMultipartVideo(request, uploadPath, maxUploadBytes);
      const job = await createVisionJob({
        baseUrl,
        filePath: uploadPath,
        filename: upload.filename,
        contentType: upload.contentType,
        timeoutMs: requestTimeoutMs
      });
      return response.status(202).json(job);
    } catch (error) {
      return sendError(error, response);
    } finally {
      await fs.rm(uploadPath, { force: true });
    }
  });

  router.get('/:analysisId', async (request, response) => {
    if (!isSafeAnalysisId(request.params.analysisId)) return response.status(400).json({ error: 'invalid analysis id' });
    try {
      return response.json(await getVisionJob({ baseUrl, analysisId: request.params.analysisId, timeoutMs: requestTimeoutMs }));
    } catch (error) {
      return sendError(error, response);
    }
  });

  router.get('/:analysisId/result', async (request, response) => {
    if (!isSafeAnalysisId(request.params.analysisId)) return response.status(400).json({ error: 'invalid analysis id' });
    try {
      return response.json(await getVisionResult({ baseUrl, analysisId: request.params.analysisId, timeoutMs: requestTimeoutMs }));
    } catch (error) {
      return sendError(error, response);
    }
  });

  router.get('/:analysisId/reports/:reportType', async (request, response) => {
    const { analysisId, reportType } = request.params;
    if (!isSafeAnalysisId(analysisId)) return response.status(400).json({ error: 'invalid analysis id' });
    if (!validateReportType(reportType)) return response.status(400).json({ error: 'unsupported report type' });
    try {
      const artifact = await getVisionArtifact({
        baseUrl,
        analysisId,
        path: `reports/${reportType}`,
        timeoutMs: requestTimeoutMs,
        expectedContentType: reportType === 'json' ? 'application/json' : 'text/csv'
      });
      response.setHeader('content-type', artifact.contentType);
      response.setHeader('content-disposition', `attachment; filename="${artifact.filename}"`);
      return await streamToResponse(artifact, response);
    } catch (error) {
      return sendError(error, response);
    }
  });

  router.get('/:analysisId/annotated-video', async (request, response) => {
    const { analysisId } = request.params;
    if (!isSafeAnalysisId(analysisId)) return response.status(400).json({ error: 'invalid analysis id' });
    try {
      const artifact = await getVisionArtifact({
        baseUrl,
        analysisId,
        path: 'annotated-video',
        timeoutMs: requestTimeoutMs,
        expectedContentType: 'video/mp4'
      });
      response.setHeader('content-type', artifact.contentType);
      response.setHeader('content-disposition', `attachment; filename="${artifact.filename}"`);
      return await streamToResponse(artifact, response);
    } catch (error) {
      return sendError(error, response);
    }
  });

  return router;
}
