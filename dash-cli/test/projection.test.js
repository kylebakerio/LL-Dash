// The web launcher's Projection switch (2026-11-21, lib/projection.js) through the CLI: a profile saved with it keeps it,
// and a launch from here sends it -- never dropped on the way (a launch without it would be a stock run).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { configToDraft, draftToConfig, DEFAULT_DRAFT, DRAFT_KEYS } from '../src/launchconfig.js';
import { strataDraft, strataDraftToConfig, displayStrataValue } from '../src/strataform.js';
import { strataLaunchConfig } from '../src/launchplan.js';

test('llama-server profile: projection rides through configToDraft / draftToConfig as it is', () => {
  assert.ok(DRAFT_KEYS.includes('projection'));
  const cfg = { modelPath: '/m/x.gguf', build: 'b', ctx: 262144, ngl: -1, devices: [{ id: 'ROCm0', enabled: true }], projection: true };
  assert.equal(draftToConfig(configToDraft(cfg, DEFAULT_DRAFT)).projection, true);
  assert.equal('projection' in draftToConfig(configToDraft({ ...cfg, projection: undefined }, DEFAULT_DRAFT)), false, 'off: no key at all');
});

test('Strata profile: the web\'s projection: true reads as the field\'s "on", is saved as "on" and launched with it', () => {
  const cfg = { engine: 'strata', strataBase: '/s/strata-iq3_xxs.json', projection: true };
  const d = strataDraft(cfg);
  assert.equal(d.projection, 'on');
  assert.equal(strataDraft({ ...cfg, projection: false }).projection, null);
  const saved = strataDraftToConfig(d, cfg);
  assert.equal(saved.projection, 'on');
  assert.equal(strataLaunchConfig(saved).projection, 'on');
  assert.equal(strataLaunchConfig(cfg).projection, true);
  assert.equal('projection' in strataLaunchConfig({ engine: 'strata', strataBase: '/s/a.json' }), false);
  assert.equal(displayStrataValue({ projection: null }, 'projection', { settings: { projection: 'on' } }).text, 'base: on');
});
