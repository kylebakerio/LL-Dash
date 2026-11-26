// lib/anchor.js — the opencode "compaction anchor" switch (2026-11-01, Kyle: "update the
// launcher to use the opencode plugin we've tested optionally, and configured as the
// default: the prompt-inject-at-compaction, and the push to update the checklist at
// compaction features").
//
// The plugin is the published one: github.com/kylebakerio/opencode-compaction-anchor,
// checked out at ~/code/opencode-compaction-anchor. Its own defaults are exactly the two
// tested parts ("reinsert": the original request is re-inserted after every compaction;
// "checklist": the summary starts with a task checklist and the agent is pushed to sync
// its todo list to it), so the entry written into the config carries no options beyond
// stating those defaults.
//
// The switch edits ONE entry in the user's ~/.config/opencode/opencode.json. It never
// creates that file when it is missing, never touches any other key, and keeps a
// .bak-1101-anchor copy before the first write. Benchmark rows are unaffected by this
// entry on purpose: codebench's clean-mode sandbox (harness/isolate.py
// _opencode_config) strips plugin entries pointing at this plugin from the copied
// config, so a row only ever gets a plugin through CODEBENCH_OC_PLUGINS.

const os = require('os');
const path = require('path');
const fs = require('fs');

const MARKER = 'opencode-compaction-anchor';
// env-overridable so the tests (and another machine) can point at a copy
const pluginRepo = () => process.env.OPENCODE_ANCHOR_REPO || '/home/kyle/code/opencode-compaction-anchor';
const pluginFile = () => path.join(pluginRepo(), 'compaction-anchor.js');
const pluginUrl = () => 'file://' + pluginFile();
const DEFAULTS = { parts: ['reinsert', 'checklist'] };

// --- pure: config object in, {cfg, changed} out (unit-tested; no fs) ---
// ours = the configured file, or any path mentioning the plugin repo name (a moved copy
// is still the same plugin: we remove it and write the one we mean)
function isAnchorEntry(entry) {
    const u = Array.isArray(entry) ? entry[0] : entry;
    if (typeof u !== 'string') return false;
    return u === pluginUrl() || u.includes(MARKER);
}
function anchorEnabled(cfg) {
    return !!(cfg && Array.isArray(cfg.plugin) && cfg.plugin.some(isAnchorEntry));
}
const canonical = (e) => JSON.stringify(Array.isArray(e) ? [e[0], e[1] || DEFAULTS] : [e, DEFAULTS]);
const asWanted = (e) => canonical(e) === canonical([pluginUrl(), DEFAULTS]);
function setAnchor(cfg, enabled) {
    const out = JSON.parse(JSON.stringify(cfg || {}));
    const ours = Array.isArray(out.plugin) ? out.plugin.filter(isAnchorEntry) : [];
    // "changed" also covers re-writing an existing entry that lost its defaults (a hand
    // edit): with enabled=true the entry must read exactly [url, {parts: defaults}].
    const matches = enabled && ours.length === 1 && asWanted(ours[0]);
    if (Array.isArray(out.plugin)) {
        const rest = out.plugin.filter((e) => !isAnchorEntry(e));
        if (enabled) rest.push([pluginUrl(), { parts: [...DEFAULTS.parts] }]);
        if (rest.length) out.plugin = rest; else delete out.plugin;
    } else if (enabled) {
        out.plugin = [[pluginUrl(), { parts: [...DEFAULTS.parts] }]];
    }
    return { cfg: out, changed: enabled ? !matches : ours.length > 0 };
}

// --- fs-facing: the user's opencode config ---
function configPath() { return process.env.OPENCODE_ANCHOR_CONFIG || path.join(os.homedir(), '.config/opencode/opencode.json'); }
function readConfig(p) {
    try {
        if (!fs.existsSync(p)) return { cfg: null, missing: true };
        return { cfg: JSON.parse(fs.readFileSync(p, 'utf8')) };
    } catch (e) { return { cfg: null, problem: 'opencode.json is not parseable (' + e.message + ') — fix it, then retry' }; }
}
function state() {
    const p = configPath();
    const { cfg, missing, problem } = readConfig(p);
    return {
        installed: fs.existsSync(pluginFile()),
        pluginFile: pluginFile(),
        configPath: p,
        enabled: cfg ? anchorEnabled(cfg) : false,
        missing: !!missing,
        problem: problem || null,
        defaults: DEFAULTS,
    };
}
function apply(enabled, { backupSuffix = '.bak-1101-anchor' } = {}) {
    const p = configPath();
    const { cfg, missing, problem } = readConfig(p);
    if (problem) throw new Error(problem);
    if (missing) throw new Error('no opencode config at ' + p + ' — nothing to toggle');
    if (!fs.existsSync(pluginFile())) throw new Error('plugin file missing: ' + pluginFile());
    const { cfg: next, changed } = setAnchor(cfg, !!enabled);
    if (changed) {
        const bak = p + backupSuffix;
        if (!fs.existsSync(bak)) fs.copyFileSync(p, bak);
        const tmp = p + '.anchor.tmp';
        fs.writeFileSync(tmp, JSON.stringify(next, null, 2) + '\n');
        fs.renameSync(tmp, p);
    }
    return { ...state(), changed };
}

module.exports = { pluginRepo, pluginFile, pluginUrl, MARKER, DEFAULTS, isAnchorEntry, anchorEnabled, setAnchor, readConfig, state, apply };
