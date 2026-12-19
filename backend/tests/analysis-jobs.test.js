import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { once } from 'node:events';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import express from 'express';
import { createAnalysisJobsRouter } from '../src/routes/analysis-jobs.js';

const analysisId = '11111111-1111-4111-8111-111111111111';
const processingId = '22222222-2222-4222-8222-222222222222';

function multipart(filename, content = 'video-data') {
  const boundary = 'test-boundary';
  const body = Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="video"; filename="${filename}"\r\nContent-Type: video/mp4\r\n\r\n${content}\r\n--${boundary}--\r\n`
  );
  return {
    body,
    headers: {
      'content-type': `multipart/form-data; boundary=${boundary}`,
      'content-length': String(body.length)
    }
  };
}

function multipartBuffer(filename, content, boundary = 'test-boundary') {
  return Buffer.concat([
    Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="video"; filename="${filename}"\r\nContent-Type: video/mp4\r\n\r\n`),
    content,
    Buffer.from(`\r\n--${boundary}--\r\n`)
  ]);
}

async function sendChunked(url, body, headers) {
  const target = new URL(url);
  return new Promise((resolve, reject) => {
    const request = http.request({
      hostname: target.hostname,
      port: target.port,
      path: target.pathname,
      method: 'POST',
      headers
    }, (response) => {
      const chunks = [];
      response.on('data', (chunk) => chunks.push(chunk));
      response.on('end', () => resolve({ status: response.statusCode, body: Buffer.concat(chunks).toString('utf8') }));
    });
    request.on('error', reject);
    for (let index = 0; index < body.length; index += 3) request.write(body.subarray(index, index + 3));
    request.end();
  });
}

async function listen(server) {
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  return `http://127.0.0.1:${server.address().port}`;
}

async function close(server) {
  await new Promise((resolve) => server.close(resolve));
}

async function createMockVision() {
  const receivedFiles = [];
  const server = http.createServer(async (request, response) => {
    if (request.method === 'POST' && request.url === '/analysis-jobs') {
      const chunks = [];
      for await (const chunk of request) chunks.push(chunk);
      const body = Buffer.concat(chunks);
      const headerEnd = body.indexOf(Buffer.from('\r\n\r\n'));
      const fileEnd = body.lastIndexOf(Buffer.from('\r\n--'));
      receivedFiles.push(body.subarray(headerEnd + 4, fileEnd));
      response.writeHead(202, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ analysis_id: analysisId, status: 'queued' }));
      return;
    }
    if (request.url === `/analysis-jobs/${processingId}`) {
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({
        analysis_id: processingId,
        status: 'processing',
        original_filename: 'crossing.mp4',
        created_at: '2026-12-19T10:00:00Z',
        completed_at: null,
        progress: null,
        summary: null,
        artifacts: {},
        error: null
      }));
      return;
    }
    if (request.url === `/analysis-jobs/${analysisId}`) {
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({
        analysis_id: analysisId,
        status: 'completed',
        original_filename: 'crossing.mp4',
        created_at: '2026-12-19T10:00:00Z',
        completed_at: '2026-12-19T10:01:00Z',
        progress: null,
        summary: { frames_processed: 3, source: 'video-derived-image-space' },
        artifacts: {},
        error: null
      }));
      return;
    }
    if (request.url === `/analysis-jobs/${analysisId}/result`) {
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ analysis_id: analysisId, status: 'completed', result: { summary: { frames_processed: 3 }, events: [] } }));
      return;
    }
    if (request.url === `/analysis-jobs/${processingId}/result`) {
      response.writeHead(409, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ detail: 'analysis is not complete' }));
      return;
    }
    if (request.url === `/analysis-jobs/${analysisId}/reports/json`) {
      response.writeHead(200, {
        'content-type': 'application/json',
        'content-disposition': 'attachment; filename="report.json"'
      });
      response.end('{"ok":true}');
      return;
    }
    if (request.url === `/analysis-jobs/${analysisId}/annotated-video`) {
      response.writeHead(200, {
        'content-type': 'video/mp4',
        'content-disposition': 'attachment; filename="annotated.mp4"'
      });
      response.end('video');
      return;
    }
    response.writeHead(404, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ detail: 'analysis job not found' }));
  });
  return { server, url: await listen(server), receivedFiles };
}

async function createApi(visionServiceUrl, options = {}) {
  const app = express();
  const uploadDirectory = await fs.mkdtemp(path.join(os.tmpdir(), 'roadguard-test-'));
  app.use('/api/analysis-jobs', createAnalysisJobsRouter({
    visionServiceUrl,
    uploadDirectory,
    ...options
  }));
  const server = http.createServer(app);
  return { server, url: await listen(server), uploadDirectory };
}

test('proxies upload, status, result, and streamed artifacts', async () => {
  const vision = await createMockVision();
  const api = await createApi(vision.url);
  try {
    const upload = multipart('crossing.mp4');
    const created = await fetch(`${api.url}/api/analysis-jobs`, { method: 'POST', headers: upload.headers, body: upload.body });
    assert.equal(created.status, 202);
    assert.deepEqual(await created.json(), { analysis_id: analysisId, status: 'queued' });

    const status = await fetch(`${api.url}/api/analysis-jobs/${analysisId}`);
    assert.equal(status.status, 200);
    assert.equal((await status.json()).status, 'completed');

    const processing = await fetch(`${api.url}/api/analysis-jobs/${processingId}`);
    assert.equal(processing.status, 200);
    assert.equal((await processing.json()).status, 'processing');

    const incompleteResult = await fetch(`${api.url}/api/analysis-jobs/${processingId}/result`);
    assert.equal(incompleteResult.status, 409);

    const result = await fetch(`${api.url}/api/analysis-jobs/${analysisId}/result`);
    assert.equal(result.status, 200);
    assert.equal((await result.json()).result.summary.frames_processed, 3);

    const report = await fetch(`${api.url}/api/analysis-jobs/${analysisId}/reports/json`);
    assert.equal(report.status, 200);
    assert.equal(report.headers.get('content-disposition'), 'attachment; filename="report.json"');
    assert.equal(await report.text(), '{"ok":true}');

    const video = await fetch(`${api.url}/api/analysis-jobs/${analysisId}/annotated-video`);
    assert.equal(video.status, 200);
    assert.equal(video.headers.get('content-type'), 'video/mp4');
    assert.equal(await video.text(), 'video');

    const unknown = await fetch(`${api.url}/api/analysis-jobs/${processingId}/reports/not-supported`);
    assert.equal(unknown.status, 400);
  } finally {
    await close(api.server);
    await close(vision.server);
    await fs.rm(api.uploadDirectory, { recursive: true, force: true });
  }
});

test('rejects unsupported, empty, oversized, and malformed uploads', async () => {
  const vision = await createMockVision();
  const api = await createApi(vision.url, { maxUploadBytes: 4 });
  try {
    const unsupported = multipart('crossing.txt');
    const unsupportedResponse = await fetch(`${api.url}/api/analysis-jobs`, { method: 'POST', headers: unsupported.headers, body: unsupported.body });
    assert.equal(unsupportedResponse.status, 400);

    const empty = multipart('crossing.mp4', '');
    const emptyResponse = await fetch(`${api.url}/api/analysis-jobs`, { method: 'POST', headers: empty.headers, body: empty.body });
    assert.equal(emptyResponse.status, 400);

    const oversized = multipart('crossing.mp4', '12345');
    const oversizedResponse = await fetch(`${api.url}/api/analysis-jobs`, { method: 'POST', headers: oversized.headers, body: oversized.body });
    assert.equal(oversizedResponse.status, 413);

    const invalidId = await fetch(`${api.url}/api/analysis-jobs/not-a-job-id`);
    assert.equal(invalidId.status, 400);

    const missingBoundary = await fetch(`${api.url}/api/analysis-jobs`, {
      method: 'POST',
      headers: { 'content-type': 'multipart/form-data' },
      body: 'not multipart'
    });
    assert.equal(missingBoundary.status, 400);

    const missingVideo = multipartBuffer('other.mp4', Buffer.from('data')).toString().replace('name="video"', 'name="other"');
    const missingVideoResponse = await fetch(`${api.url}/api/analysis-jobs`, {
      method: 'POST',
      headers: { 'content-type': 'multipart/form-data; boundary=test-boundary' },
      body: missingVideo
    });
    assert.equal(missingVideoResponse.status, 400);
  } finally {
    await close(api.server);
    await close(vision.server);
    await fs.rm(api.uploadDirectory, { recursive: true, force: true });
  }
});

test('preserves chunked binary data and rejects additional multipart fields', async () => {
  const vision = await createMockVision();
  const api = await createApi(vision.url);
  try {
    const source = Buffer.concat([
      crypto.randomBytes(32),
      Buffer.from('\r\n--test-boundary-not-a-delimiter'),
      crypto.randomBytes(32)
    ]);
    const boundary = 'test-boundary';
    const body = multipartBuffer('binary.mp4', source, boundary);
    const response = await sendChunked(`${api.url}/api/analysis-jobs`, body, {
      'content-type': `multipart/form-data; boundary=${boundary}`,
      'content-length': String(body.length)
    });
    assert.equal(response.status, 202, response.body);
    assert.deepEqual(vision.receivedFiles[0], source);

    const extra = Buffer.concat([
      Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="video"; filename="one.mp4"\r\n\r\nvideo\r\n`),
      Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="other"\r\n\r\nvalue\r\n--${boundary}--\r\n`)
    ]);
    const extraResponse = await sendChunked(`${api.url}/api/analysis-jobs`, extra, {
      'content-type': `multipart/form-data; boundary=${boundary}`,
      'content-length': String(extra.length)
    });
    assert.equal(extraResponse.status, 400);
  } finally {
    await close(api.server);
    await close(vision.server);
    await fs.rm(api.uploadDirectory, { recursive: true, force: true });
  }
});

test('sanitizes upstream availability and queue errors', async () => {
  const unavailable = await createApi('http://127.0.0.1:1', { requestTimeoutMs: 100 });
  try {
    const upload = multipart('crossing.mp4');
    const response = await fetch(`${unavailable.url}/api/analysis-jobs`, { method: 'POST', headers: upload.headers, body: upload.body });
    assert.equal(response.status, 503);
    assert.deepEqual(await response.json(), { error: 'vision service is unavailable' });
  } finally {
    await close(unavailable.server);
    await fs.rm(unavailable.uploadDirectory, { recursive: true, force: true });
  }

  const queueServer = http.createServer(async (request, response) => {
    request.resume();
    await once(request, 'end');
    response.writeHead(503, { 'content-type': 'application/json' });
    response.end(JSON.stringify({ detail: 'analysis service queue is full' }));
  });
  const queueUrl = await listen(queueServer);
  const api = await createApi(queueUrl);
  try {
    const upload = multipart('crossing.mp4');
    const response = await fetch(`${api.url}/api/analysis-jobs`, { method: 'POST', headers: upload.headers, body: upload.body });
    assert.equal(response.status, 503);
    assert.deepEqual(await response.json(), { error: 'vision service is busy' });
  } finally {
    await close(api.server);
    await close(queueServer);
    await fs.rm(api.uploadDirectory, { recursive: true, force: true });
  }
});
