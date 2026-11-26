// A strataInstalls entry's `exclude` (2026-11-12): base file names of that install the pickers do not list -- e.g. an
// install whose plain config pins more RAM than the machine has, beside a budgeted copy that fits. lib/strata.js
// installs() carries the list, listDir / listConfigs (all installs, or one dir) leave those files out; resolveLaunch of
// an excluded file still works (a saved profile naming it is not broken by hiding it from the picker).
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

test('strata exclude: an install entry hides the named configs from listConfigs (all installs and one dir); others untouched', () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-exclude-'));
    try {
        const a = makeInstall(root, 'Strata-9.2', ['strata-a.json', 'strata-b.json']);
        const f = makeInstall(root, 'Strata-fork', ['strata-big.json', 'strata-big-budget.json']);
        strata.configure({ installs: [a, { dir: f, version: 'fork-1', exclude: ['strata-big.json', '', 7] }] });
        const ins = strata.installs();
        assert.deepEqual(ins.map((i) => i.exclude), [[], ['strata-big.json']]);
        assert.deepEqual(strata.listConfigs().map((c) => c.name), ['strata-a.json', 'strata-b.json', 'strata-big-budget.json']);
        assert.deepEqual(strata.listConfigs(f).map((c) => [c.name, c.version]), [['strata-big-budget.json', 'fork-1']]);
        assert.deepEqual(strata.listConfigs(a).map((c) => c.name), ['strata-a.json', 'strata-b.json']);
        // hidden from the picker, not broken: a profile naming the file still resolves to its own install's launcher
        const r = strata.resolveLaunch(path.join(f, 'strata-big.json'), {});
        assert.equal(r.command, `${path.join(f, 'queue-serve.sh')} ${path.join(f, 'strata-big.json')} --port 8080`);
        // a directory that is not a configured install lists everything, as before
        const other = makeInstall(root, 'Strata-loose', ['strata-x.json']);
        assert.deepEqual(strata.listConfigs(other).map((c) => c.name), ['strata-x.json']);
    } finally { strata.configure(null); fs.rmSync(root, { recursive: true, force: true }); }
});
