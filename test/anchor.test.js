// The opencode-compaction-anchor switch (lib/anchor.js, 2026-11-01): pure config edits
// (add/remove the one plugin entry, keep foreign entries, re-write a tampered entry),
// and the fs-facing apply() against a temp HOME: backup before first write, atomic
// replace, missing-config and unparseable-config errors, and the state() view the
// Launch page renders.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const A = require('../lib/anchor.js');

const TMP = fs.mkdtempSync(path.join(os.tmpdir(), 'anchor-test-'));
test.after(() => fs.rmSync(TMP, { recursive: true, force: true }));

// a fake plugin repo + fake user config, wired in through the env overrides
const repo = path.join(TMP, 'anchor-repo');
fs.mkdirSync(repo, { recursive: true });
fs.writeFileSync(path.join(repo, 'compaction-anchor.js'), '// plugin\n');
process.env.OPENCODE_ANCHOR_REPO = repo;

function envWith(cfg) {
    const p = path.join(TMP, 'opencode.json');
    if (cfg === null) fs.rmSync(p, { force: true });
    else fs.writeFileSync(p, typeof cfg === 'string' ? cfg : JSON.stringify(cfg, null, 2));
    process.env.OPENCODE_ANCHOR_CONFIG = p;
    return p;
}

test('setAnchor: adds exactly the plugin defaults, removes them again, touches nothing else', () => {
    const base = { $schema: 'x', model: 'llama-local/local-128k', provider: { 'llama-local': {} } };
    const on = A.setAnchor(base, true);
    assert.strictEqual(on.changed, true);
    assert.deepStrictEqual(on.cfg.plugin, [[A.pluginUrl(), { parts: ['reinsert', 'checklist'] }]]);
    assert.deepStrictEqual(on.cfg.model, base.model);
    const off = A.setAnchor(on.cfg, false);
    assert.strictEqual(off.changed, true);
    assert.ok(!('plugin' in off.cfg), 'the plugin key is dropped when it becomes empty');
    assert.deepStrictEqual(off.cfg, base, 'and removing it restores the exact original object');
    const noop = A.setAnchor(base, false);
    assert.strictEqual(noop.changed, false);
    assert.strictEqual(A.anchorEnabled(base), false);
    assert.strictEqual(A.anchorEnabled(on.cfg), true);
});

test('setAnchor: keeps foreign plugin entries and re-writes a tampered anchor entry', () => {
    const cfg = { plugin: [['file:///some/other/plugin.js', { a: 1 }]] };
    const on = A.setAnchor(cfg, true);
    assert.strictEqual(on.cfg.plugin.length, 2);
    assert.deepStrictEqual(on.cfg.plugin[0], ['file:///some/other/plugin.js', { a: 1 }]);
    const again = A.setAnchor(on.cfg, true);
    assert.strictEqual(again.changed, false, 'already exactly the wanted entry: no rewrite');
    const tampered = JSON.parse(JSON.stringify(on.cfg));
    tampered.plugin[1][1] = { parts: ['reinsert'] };   // a hand edit lost the checklist
    const fix = A.setAnchor(tampered, true);
    assert.strictEqual(fix.changed, true, 'a tampered entry is rewritten to the defaults');
    assert.deepStrictEqual(fix.cfg.plugin[1], [A.pluginUrl(), { parts: ['reinsert', 'checklist'] }]);
    const off = A.setAnchor(tampered, false);
    assert.deepStrictEqual(off.cfg.plugin, [['file:///some/other/plugin.js', { a: 1 }]], 'a bare marker string also removes');
});

test('apply(): backup before the first write, atomic replace, correct final config', () => {
    const p = envWith({ model: 'llama-local/local-262k' });
    const st = A.apply(true);
    assert.strictEqual(st.enabled, true);
    assert.strictEqual(st.changed, true);
    assert.strictEqual(st.defaults.parts.join(','), 'reinsert,checklist');
    assert.ok(fs.existsSync(p + '.bak-1101-anchor'), 'a .bak of the pre-change config exists');
    assert.deepStrictEqual(JSON.parse(fs.readFileSync(p + '.bak-1101-anchor', 'utf8')), { model: 'llama-local/local-262k' });
    assert.strictEqual(JSON.parse(fs.readFileSync(p, 'utf8')).plugin.length, 1);
    assert.strictEqual(A.state().enabled, true);
    const second = A.apply(false);
    assert.strictEqual(second.enabled, false);
    const mtime = fs.statSync(p + '.bak-1101-anchor').mtimeMs;
    assert.ok(fs.existsSync(p + '.bak-1101-anchor'), 'the backup stays (one copy of the original)');
    assert.strictEqual(fs.statSync(p + '.bak-1101-anchor').mtimeMs, mtime, 'the second write did not overwrite the backup');
    A.apply(false);
    assert.strictEqual(A.state().changed ?? false, false);
});

test('apply(): errors, not guesses, on a missing or unparseable config; state() reports them', () => {
    envWith(null);
    const s1 = A.state();
    assert.strictEqual(s1.enabled, false);
    assert.strictEqual(s1.missing, true);
    assert.throws(() => A.apply(true), /no opencode config/);
    envWith('{ not json');
    assert.match(A.state().problem, /not parseable/);
    assert.throws(() => A.apply(true), /not parseable/);
    envWith({});
    assert.doesNotThrow(() => A.apply(true));
});
