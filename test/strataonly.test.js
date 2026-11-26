// A strataInstalls entry's `only` (2026-11-19): the base file names of that install the pickers DO list -- an allow-list
// for an install that keeps many generated configs of which one is meant for the launcher (a new generated file stays
// hidden until it is named). lib/strata.js installs() carries it, listDir / listConfigs apply it at the same point as
// `exclude` (both may be given: a name must be in `only` and not in `exclude`); resolveLaunch of an unlisted file
// still works (a saved profile naming it is not broken by hiding it from the picker).
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const strata = require('../lib/strata');

function makeInstall(root, name, files) {
    const dir = path.join(root, name);
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, 'queue-serve.sh'), '#!/bin/sh\n');
    for (const f of files) fs.writeFileSync(path.join(dir, f), JSON.stringify({ cwd: dir, args: ['--max-context', '131072'] }));
    return dir;
}

test('strata only: an install entry lists just the named configs (all installs and one dir); others untouched', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-only-'));
    try {
        const a = makeInstall(root, 'Strata-9.2', ['strata-a.json', 'strata-b.json']);
        const g = makeInstall(root, 'Strata-gen', ['strata-g-64k.json', 'strata-g-128k.json', 'strata-g-256k.json']);
        strata.configure({ installs: [a, { dir: g, version: 'gen-1', only: ['strata-g-256k.json', '', 7, '/elsewhere/strata-g-128k.json'] }] });
        const ins = strata.installs();
        // names only (a path keeps its base name); blanks and non-strings dropped; no `only` = null (list everything)
        assert.deepEqual(ins.map((i) => i.only), [null, ['strata-g-256k.json', 'strata-g-128k.json']]);
        assert.deepEqual(strata.listConfigs().map((c) => c.name), ['strata-a.json', 'strata-b.json', 'strata-g-128k.json', 'strata-g-256k.json']);
        assert.deepEqual(strata.listConfigs(g).map((c) => [c.name, c.version]), [['strata-g-128k.json', 'gen-1'], ['strata-g-256k.json', 'gen-1']]);
        assert.deepEqual(strata.listConfigs(a).map((c) => c.name), ['strata-a.json', 'strata-b.json']);
        // a file generated later is not listed until it is named
        fs.writeFileSync(path.join(g, 'strata-g-512k.json'), JSON.stringify({ cwd: g, args: [] }));
        assert.deepEqual(strata.listConfigs(g).map((c) => c.name), ['strata-g-128k.json', 'strata-g-256k.json']);
        // hidden from the picker, not broken: a profile naming an unlisted file still resolves to its install's launcher
        const r = strata.resolveLaunch(path.join(g, 'strata-g-64k.json'), {});
        assert.equal(r.command, `${path.join(g, 'queue-serve.sh')} ${path.join(g, 'strata-g-64k.json')} --port 8080`);
    } finally { strata.configure(null); fs.rmSync(root, { recursive: true, force: true }); }
});

test('strata only: with `exclude` too, a name must be in `only` and not in `exclude`; an empty `only` lists nothing', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-only-'));
    try {
        const g = makeInstall(root, 'Strata-gen', ['strata-g-64k.json', 'strata-g-128k.json', 'strata-g-256k.json']);
        const e = makeInstall(root, 'Strata-empty', ['strata-e.json']);
        strata.configure({ installs: [{ dir: g, only: ['strata-g-128k.json', 'strata-g-256k.json'], exclude: ['strata-g-128k.json'] }, { dir: e, only: [] }] });
        assert.deepEqual(strata.listConfigs(g).map((c) => c.name), ['strata-g-256k.json']);
        // `only: []` is an explicit "list none of them" (the install stays selectable for its profiles)
        assert.deepEqual(strata.installs().map((i) => i.only), [['strata-g-128k.json', 'strata-g-256k.json'], []]);
        assert.deepEqual(strata.listConfigs(e).map((c) => c.name), []);
        assert.deepEqual(strata.listConfigs().map((c) => c.name), ['strata-g-256k.json']);
    } finally { strata.configure(null); fs.rmSync(root, { recursive: true, force: true }); }
});
