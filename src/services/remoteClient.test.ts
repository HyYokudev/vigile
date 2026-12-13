import test from 'node:test';
import assert from 'node:assert/strict';
import {
  apiUrl,
  authedApiUrl,
  normalizeServerUrl,
  wsUrl,
} from './remoteClient';

test('normalizeServerUrl normalizes LAN, HTTPS tunnel, and empty values', () => {
  assert.equal(normalizeServerUrl(''), '');
  assert.equal(normalizeServerUrl('   '), '');
  assert.equal(normalizeServerUrl('https://demo.trycloudflare.com/'), 'https://demo.trycloudflare.com');
  assert.equal(normalizeServerUrl('192.168.1.42:3000/'), 'http://192.168.1.42:3000');
  assert.equal(normalizeServerUrl('localhost:3000'), 'http://localhost:3000');
  assert.equal(normalizeServerUrl('care.example.com/'), 'https://care.example.com');
});

test('apiUrl and authedApiUrl resolve local relative and remote absolute endpoints', () => {
  assert.equal(apiUrl('/api/health', ''), '/api/health');
  assert.equal(apiUrl('api/feeds', ''), '/api/feeds');
  assert.equal(
    apiUrl('/api/health', 'https://vigile-demo.trycloudflare.com/'),
    'https://vigile-demo.trycloudflare.com/api/health'
  );
  assert.equal(
    authedApiUrl('/api/edge/stream', 'http://192.168.1.25:3000', 'TOK12345'),
    'http://192.168.1.25:3000/api/edge/stream?token=TOK12345'
  );
});

test('wsUrl converts http(s) to ws(s) and attaches pairing token cleanly', () => {
  assert.equal(
    wsUrl('/ws/feed?role=viewer&bedId=BED-04', 'https://vigile-demo.trycloudflare.com', 'ABCD1234'),
    'wss://vigile-demo.trycloudflare.com/ws/feed?role=viewer&bedId=BED-04&token=ABCD1234'
  );
  assert.equal(
    wsUrl('/ws/feed?role=sender&bedId=BED-04', 'http://192.168.1.25:3000', 'ABCD1234'),
    'ws://192.168.1.25:3000/ws/feed?role=sender&bedId=BED-04&token=ABCD1234'
  );
});
