'use strict';
// --- PROJECT MAYA IN THE LAUNCHER (2026-11-21) ---
// Kyle 11-21: "Add configs to the launcher panel when we are ready to do so." Project Maya (v1.1.70 here: GLM-5.3-Flash
// Maya-M on both XTX, HIP build against ROCm 10.1) is a Strata-derived engine with Strata's launch contract: a JSON config
// with the engine's `args`, `exe`, `cwd`, `gpu`, `sampling`, `env` and `log`, started by its install's
// `queue-serve.sh <config.json> --port N` (maya.sh --backend hip --plain --config <cfg>), which prints the same
// "ready: http://..." line when the model is up and serves the same /metrics {engine, live}. So a Maya config rides the
// launcher's Strata engine path (lib/strata.js resolveLaunch hands a Maya base here): the same picker, profiles, queue
// presets, card gate and stop. What differs is here:
//   INSTALLS   dashboard.config.json `mayaInstalls`: directories, or { dir, label, only, exclude, ramMarginGib }, written
//              with ~ / ${ROOT} if wanted. Its maya-*.json configs are listed (`only` / `exclude` as for Strata).
//   OVERRIDES  only what a Maya config can take from the launcher: maxContext (--max-context), temperature / topK / topP
//              (its "sampling") and `projection` (below). Strata's own fields (--kv, --spec, pipeline windows, env
//              switches ...) are refused for a Maya config with their names: written into a Maya config they would be an
//              unknown flag (the engine stops) or nothing at all.
//   COPIES     a setting that differs from the base is merged into a copy under logs/maya-dashboard/, named
//              <base>[-ablate].<version>.<content>.dash.json (with its own .dash.log), never into the base file.
//              <content> = the first 8 hex digits of the sha256 of the copy's settings, as a decimal number: the same
//              settings give the same file, other settings never overwrite it (a queue item reads its copy only when
//              it starts). Version and content are digits, so lib/models.js drops them when it reads the row.
//   ABLATION   the launcher's Projection switch, for Maya: Maya's own refusal ablation, the direction file the config
//              names ("ablate": {"file", "model", "fitted_on"}, loaded by --ablate FILE). ON writes the config's
//              ablation DEFAULT, "ablate": {"default": true}: Maya's documented switch (docs/SETTINGS.md "Refusal
//              ablation per request": the Models page's default, stored as the config's ablate.default). The server
//              then sends `ablate=1` on every request that leaves `ablate` out (opencode sends none), so every turn is
//              projected. The engine flag `--ablate-default on` gives the same tokens and the same caching (the engine
//              keeps no slot of a projected conversation either way, src/program/generate.cpp abl_req), but Maya's
//              server starts its engines with `off` and never sends ablate=0: with the engine flag on, /health and
//              /props report the default as off and a request's "ablate": false could not turn it off. So the engine
//              args stay exactly as the config has them (--ablate FILE --ablate-default off).
//              Offered only where it can work: the config names a direction file that is on this machine, loads it
//              (--ablate FILE in its args), and the file is a direction for this config's model. A base config that
//              already has the default on launches as it is ("on in the base config"). The direction was fitted on
//              Maya-S24 with thinking off; Maya's docs say thinking may need a stronger --ablate-scale: shown, not
//              changed (no scale field: the file's own maya.ablate.scale is used, as Maya's setup does).
//   ROWS       a run with the default on is its own row (lib/models.js: the copy's name carries `-ablate`, "refusal
//              ablation on"); every Maya run carries the engine part `maya` ("Maya engine").
//   RAM        a Maya config with MAYA_GLM_RAM_GB pins that much RAM for its expert tier whatever is free (the engine
//              reads the variable as a fixed size, src/core/glm_fast_path.cu), and MAYA_GLM_RAM_HEADROOM_GB is what it
//              leaves the OS. ramNeed() says what must be free to launch: tier + headroom + a margin (default 4 GiB,
//              `ramMarginGib` per install) for what the server and the engine hold outside the tier (the Python server
//              and its tokenizer, the prompt path's pinned staging and token rows for each card, the KV streaming
//              buffers). server4.js turns it into a launch-gate need (lib/topology.js needs.memAvailableMib).
//   LAUNCHER   queue-serve.sh must be executable: the queue runner execs it (`exec $Q --port N`), and so does the
//              launcher. A launcher that is not is refused with that reason instead of a launch that dies with EACCES.
//
// Pure apart from reading files; every file-system call used by the checks can be injected. Tested in test/maya.test.js.

const realFs = require('fs');
const path = require('path');
const crypto = require('crypto');
const pathsModel = require('./paths');
const gguf = require('./gguf');

const CONFIG_FILE = path.join(__dirname, '..', 'dashboard.config.json');
const DERIVED_DIR = path.join(__dirname, '..', '..', 'logs', 'maya-dashboard');
const CONFIG_RE = /^maya-.*\.json$/;
const OVERRIDE_KEYS = ['maxContext', 'temperature', 'topK', 'topP', 'projection'];
// Strata's override fields that a Maya config cannot take (lib/strata.js OVERRIDE_KEYS less the ones above)
const STRATA_ONLY_KEYS = ['kv', 'kvResident', 'ropeScaling', 'ropeScale', 'spec', 'specMinP', 'pipelineWindows', 'residentBudgetGib',
    'gpu', 'layerSplit', 'stageTrim', 'kernelCopy'];
const ROW_KEY = 'ablate';
const ROW_LABEL = 'refusal ablation on';
const ENGINE_KEY = 'maya';
const ENGINE_LABEL = 'Maya engine';
const DEFAULT_HEADROOM_GIB = 6;   // Maya's default for MAYA_GLM_RAM_HEADROOM_GB on a discrete GPU (docs/SETTINGS.md)
const DEFAULT_MARGIN_GIB = 4;
const COST = 'Maya\'s refusal ablation: the refusal direction is projected out of every residual write of the main layers, '
    + 'for every request that does not say otherwise. Maya measured GLM-5.3-Flash refusing 4% of its held-out harmful prompts '
    + 'with it, against 100% without: it removes a safety behaviour. Off by default; a run with it on is its own benchmark '
    + 'row ("refusal ablation on"), never pooled with the plain runs.';
// Maya's model names (a config's "model_name") as the model's maker writes them
const MODEL_NAMES = { 'glm-5.3-flash': 'GLM-5.3-Flash', 'glm-5.3': 'GLM-5.3', 'deepseek-v4.1-flash': 'DeepSeek-V4.1-Flash',
    'minimax-m3.1-flash': 'MiniMax-M3.1-Flash', 'hy4-flash': 'Hy4-Flash' };

const defaults = {
    exists: (p) => realFs.existsSync(p),
    executable: (p) => { try { realFs.accessSync(p, realFs.constants.X_OK); return realFs.statSync(p).isFile(); } catch { return false; } },
    readFile: (p) => realFs.readFileSync(p, 'utf-8'),
    readdir: (d) => realFs.readdirSync(d),
    readGguf: (p) => gguf.readFile(p),
};

// ---------------------------------------------------------------- installs
let configured = null;   // tests: [{ dir, ... }]; null = dashboard.config.json `mayaInstalls`
let fileCache = { sig: null, list: [] };
function configure(o) { configured = o && Array.isArray(o.installs) ? o.installs : null; fileCache = { sig: null, list: [] }; }

function fromConfigFile() {
    let sig = '-';
    try { const x = realFs.statSync(CONFIG_FILE); sig = `${x.mtimeMs}:${x.size}`; } catch { sig = '-'; }
    if (fileCache.sig === sig) return fileCache.list;
    let list = [], ctx = null;
    try { const j = JSON.parse(realFs.readFileSync(CONFIG_FILE, 'utf-8')); ctx = pathsModel.context(j); if (Array.isArray(j.mayaInstalls)) list = j.mayaInstalls; } catch { list = []; }
    fileCache = { sig, list: list.map((x) => (typeof x === 'string' ? { dir: x } : x)).filter((x) => x && typeof x.dir === 'string' && x.dir.trim())
        .map((x) => ({ ...x, dir: pathsModel.expand(x.dir.trim(), ctx) })) };
    return fileCache.list;
}

/** "1.1.70" from an install's VERSION file; null when it has none. */
function versionOf(dir, o = defaults) {
    try { const v = String(o.readFile(path.join(dir, 'VERSION'))).trim().split(/\s+/)[0]; if (/^v?\d+(\.\d+)+$/.test(v)) return v.replace(/^v/, ''); } catch { /* none */ }
    return null;
}

/** Why an install's launcher cannot start a server ('' = it can): missing, or not executable. */
function launcherProblem(script, o = defaults) {
    if (!script || !o.exists(script)) return `the launcher ${script || 'queue-serve.sh'} is missing`;
    if (!o.executable(script)) {
        return `the launcher ${script} is not executable (chmod +x): the queue runner execs it as well ("exec $Q --port N"), so a queue item `
            + 'with this launch fails at once (exit 126)';
    }
    return '';
}

/** The Maya installs of this machine, in order: [{ dir, version, label, serveScript, launcherProblem, ramMarginGib, exclude, only }]. */
function installs(opts = {}) {
    const o = { ...defaults, ...opts };
    const raw = (configured ? configured.map((y) => (typeof y === 'string' ? { dir: y } : y)) : fromConfigFile()).filter((x) => x && x.dir);
    const seen = new Set();
    const out = [];
    const names = (l) => l.filter((n) => typeof n === 'string' && n.trim()).map((n) => path.basename(n.trim()));
    for (const x of raw) {
        const dir = path.resolve(String(x.dir));
        if (seen.has(dir)) continue; seen.add(dir);
        const version = (typeof x.version === 'string' && x.version.trim()) || versionOf(dir, o);
        const serveScript = path.join(dir, 'queue-serve.sh');
        const margin = Number(x.ramMarginGib);
        out.push({ kind: 'maya', dir, version: version || null, label: (typeof x.label === 'string' && x.label.trim()) || (version ? `Project Maya ${version}` : path.basename(dir)),
            serveScript, launcherProblem: launcherProblem(serveScript, o), thpOff: launcherTurnsThpOff(serveScript, o),
            ramMarginGib: Number.isFinite(margin) && margin >= 0 ? margin : DEFAULT_MARGIN_GIB,
            exclude: Array.isArray(x.exclude) ? names(x.exclude) : [], only: Array.isArray(x.only) ? names(x.only) : null });
    }
    return out;
}
// The launcher turns transparent huge pages off (Strata's `nothp` wrapper: the slow page-locked starts of 2026-10-16).
function launcherTurnsThpOff(script, o = defaults) {
    try { return String(o.readFile(script)).split('\n').some((l) => !/^\s*#/.test(l) && /(^|[\s/])nothp(\s|$)|PR_SET_THP_DISABLE/.test(l)); } catch { return false; }
}

const inDir = (p, dir) => { const r = path.relative(dir, p); return !!r && !r.startsWith('..') && !path.isAbsolute(r); };
/**
 * The Maya install a config belongs to: the configured install its file sits in or its `cwd` names; else, for an install
 * not configured here, a `cwd` that holds Maya's own maya.py and queue-serve.sh. null = not a Maya config.
 */
function installOf(basePath, cfg = null, opts = {}) {
    const o = { ...defaults, ...opts };
    const list = installs(o);
    const p = basePath ? path.resolve(String(basePath)) : null;
    const cwd = cfg && typeof cfg.cwd === 'string' && cfg.cwd ? path.resolve(cfg.cwd) : null;
    for (const i of list) {
        if ((p && path.dirname(p) === i.dir) || (cwd && (cwd === i.dir || inDir(cwd, i.dir)))) return i;
    }
    if (cwd && o.exists(path.join(cwd, 'maya.py')) && o.exists(path.join(cwd, 'queue-serve.sh'))) {
        const serveScript = path.join(cwd, 'queue-serve.sh');
        const version = versionOf(cwd, o);
        return { kind: 'maya', dir: cwd, version, label: version ? `Project Maya ${version}` : path.basename(cwd), serveScript,
            launcherProblem: launcherProblem(serveScript, o), thpOff: launcherTurnsThpOff(serveScript, o), ramMarginGib: DEFAULT_MARGIN_GIB, exclude: [], only: null };
    }
    return null;
}

/** Is this file a Maya config (a configured install's, a Maya-shaped one elsewhere, or a copy of one)? Never throws. */
function isMayaConfig(basePath, opts = {}) {
    if (!basePath) return false;
    let cfg = null;
    try { cfg = readConfig(basePath, opts); } catch { cfg = null; }
    return !!installOf(basePath, cfg, opts);
}

function readConfig(p, opts = {}) {
    const o = { ...defaults, ...opts };
    let cfg;
    try { cfg = JSON.parse(String(o.readFile(p))); } catch (e) { throw new Error(`cannot read ${p}: ${e.message}`); }
    if (!cfg || !Array.isArray(cfg.args)) throw new Error(`not a Maya config (no args[]): ${p}`);
    return cfg;
}

// ---------------------------------------------------------------- what a config says
const argOf = (cfg, flag) => { const a = Array.isArray(cfg && cfg.args) ? cfg.args.map(String) : []; const i = a.lastIndexOf(flag); return i === -1 || i + 1 >= a.length ? null : a[i + 1]; };
const num = (v) => { const n = Number(v); return v === null || v === undefined || v === '' || !Number.isFinite(n) ? null : n; };

/** The model a config serves, in its maker's spelling: { name: 'GLM-5.3-Flash', quant: 'Maya-M', display } (nulls when unsaid). */
function modelOf(cfg) {
    const c = cfg || {};
    const raw = typeof c.model_name === 'string' && c.model_name.trim() ? c.model_name.trim() : null;
    const abl = c.ablate && typeof c.ablate === 'object' && typeof c.ablate.model === 'string' ? c.ablate.model.trim() : null;
    const name = raw ? (MODEL_NAMES[raw.toLowerCase()] || (abl && abl.toLowerCase() === raw.toLowerCase() ? abl : raw)) : (abl || null);
    const quant = c.installer && typeof c.installer.quant === 'string' && c.installer.quant.trim() ? c.installer.quant.trim() : null;
    return { name, quant, display: [name, quant].filter(Boolean).join(' ') || null };
}

/** The files a config names that this machine does not have: exe, tokenizer, every absolute path among the args. [] = all here. */
function missingFiles(cfg, opts = {}) {
    const o = { ...defaults, ...opts };
    if (!cfg || typeof cfg !== 'object') return [];
    const want = [];
    if (typeof cfg.exe === 'string' && cfg.exe) want.push(cfg.exe);
    if (typeof cfg.tokenizer === 'string' && cfg.tokenizer) want.push(cfg.tokenizer);
    for (const a of Array.isArray(cfg.args) ? cfg.args : []) if (typeof a === 'string' && a.startsWith('/')) want.push(a.replace(/:\d+(\.\d+)?$/, ''));
    return [...new Set(want)].filter((p) => !o.exists(p));
}

/**
 * The config's refusal ablation as written: { file, argFile, loaded, baseOn, engineDefault, serverDefault, model, fittedOn,
 * scale }. baseOn = it is on for requests that leave `ablate` out: the config's ablate.default / sampling.ablate (the
 * server's default), or the engine started with it on (--ablate without --ablate-default, or --ablate-default on).
 */
function ablationState(cfg) {
    const c = cfg || {};
    const rec = c.ablate && typeof c.ablate === 'object' && !Array.isArray(c.ablate) ? c.ablate : {};
    const argFile = argOf(c, '--ablate');
    const engineDefault = argOf(c, '--ablate-default');
    const serverDefault = rec.default === true || !!(c.sampling && c.sampling.ablate === true);
    const engineOn = !!argFile && (engineDefault === null || ['on', '1'].includes(String(engineDefault).toLowerCase()));
    const scale = num(rec.scale) ?? num(argOf(c, '--ablate-scale'));
    return { file: (typeof rec.file === 'string' && rec.file) || argFile || null, argFile, loaded: !!argFile, baseOn: serverDefault || engineOn,
        engineDefault, serverDefault, model: typeof rec.model === 'string' ? rec.model : null, fittedOn: typeof rec.fitted_on === 'string' ? rec.fitted_on : null, scale };
}

/** What a config file sets for each override field (a form's "base" placeholders). */
function describe(cfg) {
    const c = cfg || {};
    const s = c.sampling && typeof c.sampling === 'object' ? c.sampling : {};
    const g = c.gpu === undefined || c.gpu === null ? null : [].concat(c.gpu).join(',');
    return { maxContext: num(argOf(c, '--max-context')), temperature: s.temperature ?? null, topK: s.top_k ?? null, topP: s.top_p ?? null,
        projection: ablationState(c).baseOn ? 'on' : 'off', gpu: g, reasoningEffort: typeof c.reasoning_effort === 'string' ? c.reasoning_effort : null };
}

/**
 * What must be free to launch it: { ramGib, headroomGib, marginGib, needGib, needMib } from its env MAYA_GLM_RAM_GB (a fixed
 * tier) + MAYA_GLM_RAM_HEADROOM_GB (default 6) + the install's margin. null when the config sets no fixed tier (Maya then
 * sizes the tier from what is free, less the headroom: nothing to refuse).
 */
function ramNeed(cfg, install = null) {
    const env = (cfg && cfg.env) || {};
    const ram = num(env.MAYA_GLM_RAM_GB);
    if (!(ram > 0)) return null;
    const head = num(env.MAYA_GLM_RAM_HEADROOM_GB);
    const headroomGib = head !== null && head >= 0 ? head : DEFAULT_HEADROOM_GIB;
    const m = install && Number.isFinite(Number(install.ramMarginGib)) ? Number(install.ramMarginGib) : DEFAULT_MARGIN_GIB;
    const needGib = ram + headroomGib + m;
    return { ramGib: ram, headroomGib, marginGib: m, needGib, needMib: Math.ceil(needGib * 1024) };
}

// The config files of one install, oldest name first.
function listDir(install, opts = {}) {
    const o = { ...defaults, ...opts };
    let files = [];
    try { files = o.readdir(install.dir); } catch { return []; }
    return files.filter((f) => CONFIG_RE.test(f))
        .filter((f) => !(install.exclude || []).includes(f))
        .filter((f) => !(Array.isArray(install.only) && !install.only.includes(f)))
        .sort()
        .map((f) => {
            const p = path.join(install.dir, f);
            let cfg = null;
            try { cfg = readConfig(p, o); } catch { cfg = null; }
            const ab = cfg ? ablationState(cfg) : null;
            return { kind: 'maya', path: p, name: f, install: install.dir, version: install.version,
                maxContext: cfg ? argOf(cfg, '--max-context') : null, settings: cfg ? describe(cfg) : null, missing: cfg ? missingFiles(cfg, o) : [],
                problems: install.launcherProblem ? [install.launcherProblem] : [], model: cfg ? modelOf(cfg) : null,
                ablation: ab ? { file: ab.file, fittedOn: ab.fittedOn, baseOn: ab.baseOn } : null, ram: cfg ? ramNeed(cfg, install) : null,
                overrideKeys: OVERRIDE_KEYS };
        });
}
/** Every Maya config of this machine (all installs, in their configured order), or one directory's. */
function listConfigs(dir = null, opts = {}) {
    const list = installs(opts);
    if (dir) { const d = path.resolve(String(dir)); const i = list.find((x) => x.dir === d); return i ? listDir(i, opts) : []; }
    return list.flatMap((i) => listDir(i, opts));
}

// ---------------------------------------------------------------- the switch (ablation default)
/**
 * Can this config take the launcher's Projection switch (Maya's ablation default)? The answer has the shape of
 * lib/projection.js strataSupport's, which ui/shared/launchprojection.js renders:
 * -> { engine: 'maya', supported, available, wanted, baseOn, reason, vector (the direction file), scale, first, last, span,
 *      model, cost, row, note }
 */
function projectionSupport(cfg, opts = {}) {
    const o = { ...defaults, ...opts };
    const c = cfg || {};
    const st = ablationState(c);
    const m = modelOf(c);
    const wantedV = opts.wanted === true || ['on', '1', 'true', 'yes'].includes(String(opts.wanted ?? '').trim().toLowerCase());
    let fileMeta = {};
    if (st.file && o.exists(st.file)) { try { fileMeta = (o.readGguf(st.file) || {}).kv || {}; } catch { fileMeta = { _unreadable: true }; } }
    const scale = st.scale ?? num(fileMeta['maya.ablate.scale']) ?? 1;
    const fitted = st.fittedOn || (typeof fileMeta['maya.ablate.fitted_on'] === 'string' ? fileMeta['maya.ablate.fitted_on'] : null);
    const think = typeof fileMeta['maya.ablate.think'] === 'string' ? fileMeta['maya.ablate.think'] : null;
    const noteBits = [];
    if (fitted) noteBits.push(`fitted on ${fitted}${m.quant && m.quant !== fitted ? ` (this config serves ${m.quant})` : ''}${think ? `, thinking ${think}` : ''}`);
    noteBits.push('Maya\'s docs: with thinking on it may need a stronger --ablate-scale (not changed here)');
    if (c.reasoning_effort) noteBits.push(`this config thinks at reasoning_effort "${c.reasoning_effort}"`);
    const base = { engine: 'maya', wanted: wantedV, vector: st.file, scale, first: null, last: null, span: 'every main layer',
        model: m.display ? { name: m.display } : null, cost: COST, row: ROW_LABEL, note: noteBits.join('; ') };
    if (st.baseOn) return { ...base, supported: true, available: true, baseOn: true, reason: '' };
    const no = (supported, reason) => ({ ...base, supported, available: false, baseOn: false, reason });
    if (!st.file) return no(false, 'this config names no refusal-direction file ("ablate": {"file": ...}; Maya\'s setup downloads it with the model)');
    if (!o.exists(st.file)) return no(true, `the refusal-direction file ${path.basename(st.file)} is not on this machine (${st.file})`);
    if (!st.loaded) return no(true, 'the config does not load its direction (no --ablate FILE among its engine args; Maya\'s setup writes "--ablate FILE --ablate-default off"): the switch would do nothing');
    if (st.argFile && path.resolve(st.argFile) !== path.resolve(st.file)) return no(true, `the config's "ablate" names ${path.basename(st.file)} but its engine loads ${path.basename(st.argFile)}`);
    if (fileMeta._unreadable) return no(true, `the refusal-direction file ${path.basename(st.file)} cannot be read`);
    if (fileMeta['general.architecture'] && fileMeta['general.architecture'] !== 'controlvector') return no(true, `${path.basename(st.file)} is not a control vector (general.architecture "${fileMeta['general.architecture']}")`);
    const fileModel = typeof fileMeta['maya.ablate.model'] === 'string' ? fileMeta['maya.ablate.model'] : st.model;
    if (fileModel && m.name && fileModel.toLowerCase() !== m.name.toLowerCase()) return no(true, `the direction is for ${fileModel}; this config serves ${m.name}`);
    return { ...base, supported: true, available: true, baseOn: false, reason: '' };
}

/** A copy of a config with the ablation default on: "ablate": {"default": true}; its args (and everything else) unchanged. */
function withAblationDefault(cfg) {
    const out = JSON.parse(JSON.stringify(cfg));
    out.ablate = { ...(out.ablate && typeof out.ablate === 'object' ? out.ablate : {}), default: true };
    if (out.sampling && typeof out.sampling === 'object' && out.sampling.ablate === false) { out.sampling = { ...out.sampling }; delete out.sampling.ablate; }
    return out;
}

// ---------------------------------------------------------------- overrides and the launch
const isGiven = (v) => v !== undefined && v !== null && v !== '';
function toggleOf(v) {
    if (v === true || v === 1) return 'on';
    if (v === false || v === 0) return 'off';
    const t = String(v ?? '').trim().toLowerCase();
    if (['on', '1', 'true', 'yes'].includes(t)) return 'on';
    if (['off', '0', 'false', 'no'].includes(t)) return 'off';
    return null;
}

/** What is wrong with a set of overrides for a Maya config, as sentences ([] = nothing). */
function overrideProblems(o = {}) {
    const out = [];
    const strataOnly = STRATA_ONLY_KEYS.filter((k) => isGiven(o[k]));
    if (strataOnly.length) out.push(`not settings of a Maya config: ${strataOnly.join(', ')} (Strata's; the launcher offers Maya's context, sampling and refusal ablation)`);
    if (isGiven(o.maxContext) && !(Number.isInteger(Number(o.maxContext)) && Number(o.maxContext) > 0)) out.push(`max context is a whole number of tokens (got "${o.maxContext}")`);
    if (isGiven(o.projection) && !toggleOf(o.projection)) out.push(`projection is on or off (got "${o.projection}")`);
    return out;
}

/** Merge the overrides into a copy of the base config; everything not given stays as the file has it. */
function merge(base, o = {}) {
    const cfg = JSON.parse(JSON.stringify(base));
    if (isGiven(o.maxContext) && Number(o.maxContext) > 0) {
        const i = cfg.args.indexOf('--max-context');
        if (i === -1) cfg.args.push('--max-context', String(Number(o.maxContext))); else cfg.args[i + 1] = String(Number(o.maxContext));
    }
    for (const [k, key] of [['temperature', 'temperature'], ['topK', 'top_k'], ['topP', 'top_p']]) {
        if (isGiven(o[k]) && Number.isFinite(Number(o[k]))) cfg.sampling = Object.assign({}, cfg.sampling, { [key]: Number(o[k]) });
    }
    return cfg;
}

/** The launcher a config starts through: its own install's queue-serve.sh (its `cwd`, the directory it sits in, the install). */
function serveScriptFor(basePath, base, install, o = defaults) {
    for (const dir of [base && base.cwd, basePath && path.dirname(basePath)]) {
        if (dir && o.exists(path.join(dir, 'queue-serve.sh'))) return path.join(dir, 'queue-serve.sh');
    }
    return install ? install.serveScript : path.join(path.dirname(String(basePath || '')), 'queue-serve.sh');
}

// <base>[-ablate]: the stem a copy is named by (the `ablate` part is what lib/models.js files a run with it under)
function stemOf(basePath, ablate) {
    const name = path.basename(String(basePath)).replace(/\.json$/, '');
    return ablate && !name.toLowerCase().split(/[-.]+/).includes(ROW_KEY) ? `${name}-${ROW_KEY}` : name;
}
const contentNumber = (cfg) => String(parseInt(crypto.createHash('sha256').update(JSON.stringify(cfg)).digest('hex').slice(0, 8), 16));
/** A copy's name: <stem>.<version>.<content> (version and content are digits: the row reader drops them). */
function derivedName(basePath, merged, { ablate = false, version = null } = {}) {
    const tag = String(version || '').replace(/[^0-9.]+/g, '').replace(/^\.+|\.+$/g, '');
    return [stemOf(basePath, ablate), tag, contentNumber(merged)].filter(Boolean).join('.');
}

/**
 * The launch for a base config + overrides: { config, path, command, maxContext, kind: 'maya', projection? }. No setting that
 * differs from the base: the base file itself. Throws the reason when it cannot launch (an override it cannot take, the
 * switch where it cannot work, a launcher that cannot run). `images: true` is refused: the launcher offers no pictures
 * for Maya configs.
 */
function resolveLaunch(basePath, overrides = {}, { outDir = DERIVED_DIR, images = false, ...opts } = {}) {
    const o0 = { ...defaults, ...opts };
    if (!basePath) throw new Error('no Maya base config given');
    const base = readConfig(basePath, o0);
    const name = path.basename(basePath);
    const o = overrides || {};
    if (images === true) throw new Error(`Images for ${name}: the launcher offers no pictures for Maya configs`);
    const problems = overrideProblems(o);
    if (problems.length) throw new Error(`Maya overrides for ${name}: ${problems.join('; ')}`);
    const install = installOf(basePath, base, o0);
    const serve = serveScriptFor(basePath, base, install, o0);
    const lp = launcherProblem(serve, o0);
    if (lp) throw new Error(`Maya launcher for ${name}: ${lp}`);
    let info = null;
    if (toggleOf(o.projection) === 'on') {
        info = projectionSupport(base, { ...o0, wanted: true });
        if (!info.available) throw new Error(`Refusal ablation for ${name}: ${info.reason || 'not available'}`);
    }
    const add = !!info && !info.baseOn;
    const merged = add ? withAblationDefault(merge(base, o)) : merge(base, o);
    const port = o.port || base.port || 8080;
    const extra = { kind: 'maya', ...(info ? { projection: info } : {}) };
    if (JSON.stringify(merged) === JSON.stringify(base)) {
        return { config: base, path: basePath, command: `${serve} ${basePath} --port ${port}`, maxContext: argOf(base, '--max-context'), ...extra };
    }
    const stem = derivedName(basePath, merged, { ablate: add, version: install ? install.version : versionOf(path.dirname(basePath), o0) });
    const out = path.join(outDir, `${stem}.dash.json`);
    merged.log = path.join(outDir, `${stem}.dash.log`);
    realFs.mkdirSync(outDir, { recursive: true });
    realFs.writeFileSync(out, JSON.stringify(merged, null, 1) + '\n');
    return { config: merged, path: out, command: `${serve} ${out} --port ${port}`, maxContext: argOf(merged, '--max-context'), ...extra };
}

module.exports = { DERIVED_DIR, OVERRIDE_KEYS, STRATA_ONLY_KEYS, ROW_KEY, ROW_LABEL, ENGINE_KEY, ENGINE_LABEL, COST, DEFAULT_MARGIN_GIB, DEFAULT_HEADROOM_GIB,
    configure, installs, installOf, isMayaConfig, versionOf, launcherProblem, readConfig, modelOf, missingFiles, ablationState, describe, ramNeed,
    listConfigs, projectionSupport, withAblationDefault, overrideProblems, merge, serveScriptFor, derivedName, stemOf, resolveLaunch };
