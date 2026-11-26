import { test } from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { render } from 'ink-testing-library';
import App from '../src/app.js';
import { createAppStore } from '../src/state.js';
import { tokensView, lanesLine } from '../src/format.js';

// 2026-10-29 (Kyle: the web sidebar and Monitor "should 'just match' automatically"): while a queue lane is busy, the
// TOKENS rows are the server's `totals` -- the sum of the lanes in the status line, the numbers the web sidebar prints
// (lib/lanetps.js totalsOf) -- and the single-server lines stop feeding the sparklines. The PREFILL_PROGRESS /
// GEN_PROGRESS / CTX_LIVE line contract is unchanged, and a server without `totals` reads exactly as before.

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clientStub = { getJson: async () => ({}), postJson: async () => ({}), connect() {}, close() {} };
const STATS = { master: { gpu_name: 'Test GPU', gpu_util: 90, vram_used: 20000, vram_total: 24560, gpu_pwr: 300, gpu_temp: 80, cpu_util: 10, ram_used: 9000, ram_total: 64000, net_bytes: 1 } };
const LANES = [
  { lane: 'local-gpu', label: '2x RX 7900 XTX Strata', phase: 'gen', gen: 76.3, prefill: 0, shown: { gen: 76.3, prefill: null }, connected: false },
  { lane: 'laptop-4090', label: 'RTX 4090 Laptop llama', phase: 'prefill', gen: 0, prefill: 0, shown: { gen: 0, prefill: null }, connected: true, index: 3, total: 22 },
];
const TOTALS = { busy: true, servers: 2, gen: 76.3, prefill: null, prefilling: 0 };

test('telemetry totals drive the TOKENS rows while a lane is busy; the lines keep `live` (the chat) but not the sparklines', async () => {
  const appStore = createAppStore();
  appStore.onSSEEvent({ state: 'stopped', log: 'GEN_PROGRESS:20.0:19.0:100' });
  assert.equal(appStore.store.getState().buffers.genTps.length, 1, 'no lanes yet: the line feeds the sparkline');
  appStore.onTelemetry({ t: 1, stats: STATS, lanes: LANES, totals: TOTALS });
  let s = appStore.store.getState();
  assert.deepEqual(s.totals, TOTALS);
  assert.deepEqual(tokensView(s), { pre: null, gen: 76.3, genInst: null, lanes: 2 });
  assert.deepEqual(s.buffers.genTps, [20, 76.3], 'one sparkline point per telemetry answer: the sum');
  assert.deepEqual(s.buffers.promptTps, [], 'no lane is reading with a rate: no prefill point');
  // a single-server line meanwhile (e.g. the dashboard's own chat): `live` follows it, the sparkline does not
  appStore.onSSEEvent({ state: 'stopped', log: 'GEN_PROGRESS:30.0:31.0:200' });
  s = appStore.store.getState();
  assert.equal(s.live.genTps, 30);
  assert.deepEqual(s.buffers.genTps, [20, 76.3]);
  assert.equal(tokensView(s).gen, 76.3, 'the rows stay on the lanes\' sum');
  // a lane reading with a rate: prefill shows and is plotted
  appStore.onTelemetry({ t: 2, stats: STATS, lanes: LANES, totals: { ...TOTALS, prefill: 2100.5, prefilling: 1 } });
  s = appStore.store.getState();
  assert.equal(tokensView(s).pre, 2100.5);
  assert.deepEqual(s.buffers.promptTps, [2100.5]);
  // every lane idle: the rows hand back to the single-server lines
  appStore.onTelemetry({ t: 3, stats: STATS, lanes: [], totals: { busy: false, servers: 0, gen: 0, prefill: null, prefilling: 0 } });
  s = appStore.store.getState();
  assert.deepEqual(tokensView(s), { pre: null, gen: 30, genInst: 31, lanes: 0 });
  await sleep(250);   // past the lines' sparkline rate limit (state.js LIVE_PUSH_MIN_GAP_MS)
  appStore.onSSEEvent({ state: 'stopped', log: 'GEN_PROGRESS:32.0:33.0:300' });
  assert.equal(appStore.store.getState().buffers.genTps.at(-1), 32, 'the line feeds the sparkline again');
});

test('a server without totals (before 2026-10-29): nothing changes', () => {
  const appStore = createAppStore();
  appStore.onTelemetry({ t: 1, stats: STATS, lanes: LANES });
  appStore.onSSEEvent({ state: 'ready', model: 'm.gguf', log: 'GEN_PROGRESS:21.5:19.2:100' });
  const s = appStore.store.getState();
  assert.equal(s.totals, null);
  assert.deepEqual(tokensView(s), { pre: null, gen: 21.5, genInst: 19.2, lanes: 0 });
  assert.deepEqual(s.buffers.genTps, [21.5]);
});

test('lanesLine prints each lane\'s shown numbers (a read with no rate yet says "prefill", not 0)', () => {
  assert.equal(lanesLine(LANES), 'queue: local-gpu (2x RX 7900 XTX Strata) gen 76.3 t/s   laptop-4090 (RTX 4090 Laptop llama) prefill · 3/22');
  // no `shown` (an older server): as before
  assert.equal(lanesLine([{ lane: 'local-1', phase: 'prefill', prefill: 264.5, gen: null }]), 'queue: local-1 prefill 265 t/s');
});

test('Monitor: the TOKENS gen row is the lanes\' sum, next to the queue line of the same lanes', async (t) => {
  const appStore = createAppStore();
  appStore.onConnState('live');
  appStore.onSSEEvent({ state: 'stopped', log: '' });
  appStore.onTelemetry({ t: Date.now(), stats: STATS, lanes: LANES, totals: TOTALS });
  const view = render(React.createElement(App, { client: clientStub, appStore, serverUrl: 'http://localhost:3000' }));
  t.after(view.unmount);
  await sleep(50);
  const out = view.lastFrame() || '';
  assert.match(out, /TOKENS \/ CONTEXT/);
  assert.match(out, /gen\s+76\.3/, 'the gen row');
  assert.match(out, /pre\s+--/, 'nothing is being read');
  assert.match(out, /queue: local-gpu \(2x RX 7900 XTX Strata\) gen 76\.3 t\/s/);
});
