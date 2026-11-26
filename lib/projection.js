'use strict';
// --- THE LAUNCHER'S "PROJECTION" SWITCH (2026-11-21) ---
// Kyle: "Make sure our launcher allows selecting this projection mode for Avalon, strata, etc."
//
// WHAT IT IS. A control vector for Qwen3.8-Flash-Next that removes one direction from the model's hidden state after
// each of layers 4..44, on every hyper-connection stream: h -= |v| (h . u) u, u = v / |v|. The vector ships with Strata
// as the "experimental speed projection" (data/experimental-speed-projection/, Qwen3.8-Flash-Next-experimental-speed-
// projection.gguf: one unit direction of 2,560 values per layer, llama.cpp control-vector GGUF, model hint qwen4exp).
// It is NOT a speed feature: Strata's own docs call it a refusal-direction projection -- the model declines far fewer
// requests -- and it shifts ordinary answers a little. So a run served with it is another setup: it is filed in its own
// row ("projection on", key `esp`; lib/models.js), never with the stock runs.
//
// THE SETTINGS live in dashboard.config.json `projection` (one place, read by every process that launches):
//   { "vector": "<path to the .gguf>", "scale": 1.0, "layers": [4, 44], "sha256": "<optional: the file's sha256>" }
// `vector` may be written with ~ / ${ROOT} (lib/paths.js). No `vector` = no projection on this machine.
//
// PER ENGINE. The switch is off by default; off adds nothing to any launch.
//   Strata        --control-vector-scaled <vector>:<scale> --control-vector-layer-range <first> <last>
//                 --cvec-mode project --cvec-dir per-layer, in a copy of the base config (lib/strata.js resolveLaunch:
//                 <base>-esp.<install version>.dash.json, so its name carries the `esp` part the row is keyed on). Every
//                 Strata engine since 0.1.32 has these flags (checked in the engine binary, as lib/strata.js engineHas);
//                 a base config that already sets them (a `...-esp.json`) is launched as it is.
//   llama-server  --control-vector-scaled <vector>:<scale> --control-vector-layer-range <first> <last>
//                 --control-vector-mode project. Only a build with --control-vector-mode can do it: stock llama.cpp has
//                 no such option (an unknown flag stops the server), and stock Avalon also ignores --control-vector on
//                 Flash-Next without a word (its qwen4exp graph never applies it). Support is read from the build
//                 itself: the option's text in the binary or the common library beside it, through a wrapper script's
//                 `exec` line (binaryKnows). Never from `--help`: that starts every GPU backend.
//   anything else (a model the vector was not made for): shown, greyed out, with the reason.
// THE MODEL. The vector says what it was made for: its `controlvector.model_hint` (qwen4exp) and its width (2,560). A
// model is checked against that -- its GGUF header (general.architecture, <arch>.embedding_length, <arch>.block_count),
// or an EXL3 folder's config.json (text_config.model_type qwen4_exp_text, hidden_size). Swift 1.5 is refused by name:
// the vector's README says it was made for the original Qwen3.8-Flash-Next, not Swift 1.5.
//
// Pure apart from reading files; every file-system call can be injected. Tested in test/projection.test.js.

const realFs = require('fs');
const path = require('path');
const crypto = require('crypto');
const pathsModel = require('./paths');
const gguf = require('./gguf');

const CONFIG_FILE = path.join(__dirname, '..', 'dashboard.config.json');
const DEFAULT_SCALE = 1.0;
const DEFAULT_LAYERS = [4, 44];
const ROW_KEY = 'esp';                 // the row part (lib/models.js): the same key the Strata -esp configs have had since 10-07
const ROW_LABEL = 'projection on';
const LLAMA_MODE_FLAG = '--control-vector-mode';
const STRATA_MODE_FLAG = '--cvec-mode';
// Every control-vector option the two engines have, with how many values each takes (removed before the switch writes
// its own, so a launch never carries two vectors).
const STRATA_CVEC_FLAGS = { '--control-vector': 1, '--control-vector-scaled': 1, '--control-vector-layer-range': 2, '--cvec-mode': 1, '--cvec-dir': 1 };
const LLAMA_CVEC = /(?:^|\s)--control-vector(?:-scaled|-layer-range|-mode)?(?=[\s=]|$)/;
const COST = 'A refusal-direction projection, not a speed feature: Strata\'s docs say the model "declines far fewer requests" with it and '
    + 'that it "removes a safety behavior"; it also shifts ordinary answers a little and costs 0.2-0.4% per token. '
    + 'A run served with it is filed in its own row ("projection on"), never with the stock runs.';

const defaults = {
    exists: (p) => realFs.existsSync(p),
    stat: (p) => realFs.statSync(p),
    readFile: (p) => realFs.readFileSync(p),
    // the first n bytes only (a wrapper script is tiny; a binary is never read whole just to see it is not one)
    readHead: (p, n) => {
        const fd = realFs.openSync(p, 'r');
        try { const b = Buffer.alloc(n); const got = realFs.readSync(fd, b, 0, n, 0); return b.subarray(0, got); } finally { realFs.closeSync(fd); }
    },
    readdir: (d) => { try { return realFs.readdirSync(d); } catch { return []; } },
    realpath: (p) => { try { return realFs.realpathSync(p); } catch { return p; } },
    readGguf: (p) => gguf.readFile(p),
};

// ---------------------------------------------------------------- settings
let configured;   // undefined = read dashboard.config.json; tests pass { projection } (or null = none)
let fileCache = { sig: null, value: null };
function configure(o) { configured = o === undefined ? undefined : (o || null); fileCache = { sig: null, value: null }; sumCache.clear(); }

/** The value one of the switch's settings forms send: true / 'on' / 1 / 'true' / 'yes' = on; anything else = off. */
function wanted(v) {
    if (v === true || v === 1) return true;
    return ['on', '1', 'true', 'yes'].includes(String(v ?? '').trim().toLowerCase());
}

function normalize(raw, ctx) {
    const p = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : null;
    const vector = p && typeof p.vector === 'string' && p.vector.trim() ? pathsModel.expand(p.vector.trim(), ctx) : null;
    const scaleN = p ? Number(p.scale) : NaN;
    const scale = Number.isFinite(scaleN) && scaleN > 0 ? scaleN : DEFAULT_SCALE;
    const L = p && Array.isArray(p.layers) && p.layers.length === 2 ? p.layers.map(Number) : DEFAULT_LAYERS;
    const layers = L.every((x) => Number.isInteger(x) && x >= 0) && L[0] <= L[1] ? L : DEFAULT_LAYERS;
    const sha256 = p && typeof p.sha256 === 'string' && /^[0-9a-f]{64}$/i.test(p.sha256.trim()) ? p.sha256.trim().toLowerCase() : null;
    return { vector, scale, first: layers[0], last: layers[1], sha256 };
}

/** -> { vector | null, scale, first, last, sha256 | null } from dashboard.config.json `projection`. */
function settings() {
    if (configured !== undefined) return normalize(configured && configured.projection, pathsModel.context(configured || {}));
    let sig = '-';
    try { const st = realFs.statSync(CONFIG_FILE); sig = `${st.mtimeMs}:${st.size}`; } catch { sig = '-'; }
    if (fileCache.sig === sig && fileCache.value) return fileCache.value;
    let value;
    try { const j = JSON.parse(realFs.readFileSync(CONFIG_FILE, 'utf-8')); value = normalize(j.projection, pathsModel.context(j)); }
    catch { value = normalize(null, null); }
    fileCache = { sig, value };
    return value;
}

// "1.0" for a whole number (Strata's own spelling: ...gguf:1.0), else as written.
const fmtScale = (s) => (Number.isInteger(s) ? s.toFixed(1) : String(s));
const settingsLine = (s) => `${path.basename(String(s.vector || ''))} · scale ${fmtScale(s.scale)} · layers ${s.first}..${s.last}`;

// ---------------------------------------------------------------- the vector and the model
const sumCache = new Map();   // path:size:mtime -> sha256
function fileSha256(file, o) {
    let key = null;
    try { const st = o.stat(file); key = `${file}:${st.size}:${st.mtimeMs}`; } catch { return null; }
    if (sumCache.has(key)) return sumCache.get(key);
    let sum = null;
    try { sum = crypto.createHash('sha256').update(o.readFile(file)).digest('hex'); } catch { sum = null; }
    sumCache.set(key, sum);
    return sum;
}

/** What the vector file says about itself. -> { ok, file, modelHint, nEmbd, layerCount, problem } */
function vectorInfo(s, opts = {}) {
    const o = { ...defaults, ...opts };
    const file = s && s.vector;
    if (!file) return { ok: false, file: null, problem: 'no projection vector is configured on this machine (dashboard.config.json "projection": { "vector": ... })' };
    if (!o.exists(file)) return { ok: false, file, problem: `the projection vector ${path.basename(file)} is not on this machine (${file})` };
    let h;
    try { h = o.readGguf(file); } catch (e) { return { ok: false, file, problem: `the projection vector ${path.basename(file)} cannot be read (${e.message})` }; }
    const kv = (h && h.kv) || {};
    if (kv['general.architecture'] !== 'controlvector') return { ok: false, file, problem: `${path.basename(file)} is not a control vector (general.architecture "${kv['general.architecture'] || ''}")` };
    const dims = ((h.tensors || []).find((t) => /^direction\.\d+$/.test(t.name)) || {}).dims || [];
    const info = { ok: true, file, modelHint: String(kv['controlvector.model_hint'] || '') || null, nEmbd: Number(dims[0]) || null,
        layerCount: Number(kv['controlvector.layer_count']) || null, problem: null };
    if (s.sha256) {
        const sum = fileSha256(file, o);
        if (sum !== s.sha256) return { ...info, ok: false, problem: `the projection vector ${path.basename(file)} is not the configured file (sha256 ${sum ? sum.slice(0, 12) : 'unreadable'}…, expected ${s.sha256.slice(0, 12)}…)` };
    }
    if (info.layerCount && s.last > info.layerCount) return { ...info, ok: false, problem: `the vector has ${info.layerCount} layers; the configured range ${s.first}..${s.last} goes past them` };
    return info;
}

/** A GGUF model's own description. -> { arch, nEmbd, layers, name, file } | { problem } */
function ggufModel(file, opts = {}) {
    const o = { ...defaults, ...opts };
    if (!file) return { problem: 'no model file is set' };
    if (!o.exists(file)) return { problem: `the model file ${path.basename(file)} is not on this machine` };
    let h;
    try { h = o.readGguf(file); } catch (e) { return { problem: `the model file ${path.basename(file)} cannot be read (${e.message})` }; }
    const kv = (h && h.kv) || {};
    const arch = String(kv['general.architecture'] || '') || null;
    return { arch, nEmbd: Number(kv[`${arch}.embedding_length`]) || null, layers: Number(kv[`${arch}.block_count`]) || null,
        name: String(kv['general.name'] || '') || null, file };
}

/** An EXL3 folder's description, from its config.json (Hugging Face names: qwen4_exp_text -> qwen4exp). */
function exl3Model(dir, opts = {}) {
    const o = { ...defaults, ...opts };
    const file = path.join(String(dir || ''), 'config.json');
    let j;
    try { j = JSON.parse(String(o.readFile(file))); } catch { return { problem: `the EXL3 model's config.json cannot be read (${file})` }; }
    const t = j && typeof j.text_config === 'object' && j.text_config ? j.text_config : j || {};
    const type = String(t.model_type || j.model_type || '');
    return { arch: type ? type.replace(/_text$/, '').replace(/_/g, '') : null, nEmbd: Number(t.hidden_size || j.hidden_size) || null,
        layers: Number(t.num_hidden_layers || j.num_hidden_layers) || null, name: path.basename(String(dir || '')), file: String(dir || '') };
}

/** Why the vector does not fit this model ('' = it fits). */
function modelProblem(vec, model, s) {
    if (!model || model.problem) return `cannot tell which model this launch serves${model && model.problem ? `: ${model.problem}` : ''}`;
    const who = path.basename(String(model.file || model.name || 'this model'));
    if (/swift/i.test(`${model.name || ''} ${path.basename(String(model.file || ''))}`)) {
        return `${who} is a Swift model: the vector was made for the original Qwen3.8-Flash-Next, not Swift 1.5 (its README)`;
    }
    if (vec.modelHint && model.arch !== vec.modelHint) {
        return `the vector is for ${vec.modelHint} models (Qwen3.8-Flash-Next); ${who} is ${model.arch || 'of an unknown architecture'}`;
    }
    if (vec.nEmbd && model.nEmbd && vec.nEmbd !== model.nEmbd) return `the vector is ${vec.nEmbd} wide; ${who} is ${model.nEmbd} wide`;
    if (model.layers && s.last >= model.layers) return `${who} has ${model.layers} layers; the configured range ${s.first}..${s.last} goes past them`;
    return '';
}

// ---------------------------------------------------------------- llama-server: what the build can do
// The option's text in the binary, or in the libraries a shared build keeps the argument parser in (the patched build's
// llama-server is a 17 KB stub; --control-vector-mode lives in libllama-common.so). A registered build is often a bash
// wrapper (env + `exec <binary> "$@"`): its exec line is followed.
const knowCache = new Map();   // realpath:size:mtime:flag -> boolean
const LIB_RE = /^lib(?:llama-common|common|llama-server-impl|llama)(?:[-.].*)?\.so(?:\.\d+)*$/;

function wrapperTarget(file, o = defaults) {
    let head;
    try { head = o.readHead(file, 64 * 1024); } catch { return null; }
    if (!(head && head.length > 2 && head[0] === 0x23 && head[1] === 0x21)) return null;   // "#!": a script
    const lines = String(head).split('\n').filter((l) => !/^\s*#/.test(l));
    for (let i = lines.length - 1; i >= 0; i--) {
        const m = /^\s*exec\s+(?:\S+=\S+\s+)*["']?(\/[^\s"']+)["']?/.exec(lines[i]);
        if (m) return m[1];
    }
    return null;
}

function fileHas(file, flag, o) {
    let key;
    try { const st = o.stat(file); key = `${o.realpath(file)}:${st.size}:${st.mtimeMs}:${flag}`; } catch { return null; }
    if (knowCache.has(key)) return knowCache.get(key);
    let hit;
    try { hit = o.readFile(file).includes(Buffer.from(flag)); } catch { return null; }
    knowCache.set(key, hit);
    return hit;
}

/**
 * Does this llama-server (or its wrapper) take `flag`? -> { knows: true | false | null, binary, wrapper, files }
 * null = the binary could not be read (nothing is assumed then).
 */
function binaryKnows(file, flag = LLAMA_MODE_FLAG, opts = {}) {
    const o = { ...defaults, ...opts };
    if (!file) return { knows: null, binary: null, wrapper: null, files: [] };
    let bin = file, wrapper = null;
    for (let i = 0; i < 4; i++) {
        const t = wrapperTarget(bin, o);
        if (!t) break;
        wrapper = wrapper || file;
        bin = t;
    }
    const own = fileHas(bin, flag, o);
    if (own === null) return { knows: null, binary: bin, wrapper, files: [] };
    if (own) return { knows: true, binary: bin, wrapper, files: [bin] };
    const dir = path.dirname(bin);
    const seen = new Set([o.realpath(bin)]);
    const files = [bin];
    for (const d of [dir, path.join(dir, '..', 'lib')]) {
        for (const name of o.readdir(d).filter((n) => LIB_RE.test(n)).sort()) {
            const f = path.join(d, name);
            const real = o.realpath(f);
            if (seen.has(real)) continue;
            seen.add(real); files.push(f);
            if (fileHas(f, flag, o)) return { knows: true, binary: bin, wrapper, files };
        }
    }
    return { knows: false, binary: bin, wrapper, files };
}

/** The flags a llama-server launch gets. */
function llamaFlags(s) {
    return ['--control-vector-scaled', `${s.vector}:${fmtScale(s.scale)}`, '--control-vector-layer-range', String(s.first), String(s.last), LLAMA_MODE_FLAG, 'project'];
}

/**
 * Can this llama-server launch project? cfg: the launch config (modelPath, build, argString, projection).
 * opts: { binary (the build's path), buildId, note (the build entry's projectionNote), settings, + fs injections }
 * -> { engine, supported, available, wanted, reason, vector, scale, first, last, flags, model, build, note, cost, row }
 *   supported  this build has --control-vector-mode
 *   available  ...and the vector is here and fits this model, and Extra arguments set no control vector of their own
 */
function llamaSupport(cfg, opts = {}) {
    const c = cfg || {};
    const s = opts.settings || settings();
    const base = { engine: 'llama-server', wanted: wanted(c.projection), vector: s.vector, scale: s.scale, first: s.first, last: s.last,
        cost: COST, row: ROW_LABEL, note: typeof opts.note === 'string' && opts.note.trim() ? opts.note.trim() : null };
    const k = binaryKnows(opts.binary, LLAMA_MODE_FLAG, opts);
    const build = { id: opts.buildId || null, binary: k.binary, wrapper: k.wrapper, knows: k.knows };
    if (k.knows !== true) {
        const why = k.knows === null
            ? `the build${build.id ? ` ${build.id}` : ''} cannot be read to check for ${LLAMA_MODE_FLAG} (${opts.binary || 'no binary'})`
            : `this build${build.id ? ` (${build.id})` : ''} has no ${LLAMA_MODE_FLAG}: stock llama.cpp cannot project, and stock Avalon ignores --control-vector on Flash-Next without a word. Pick a build with the control-vector projection patch`;
        return { ...base, supported: false, available: false, reason: why, flags: [], model: null, build };
    }
    const vec = vectorInfo(s, opts);
    if (!vec.ok) return { ...base, supported: true, available: false, reason: vec.problem, flags: [], model: null, build };
    const model = ggufModel(typeof c.modelPath === 'string' ? c.modelPath.trim() : '', opts);
    const mp = modelProblem(vec, model, s);
    if (mp) return { ...base, supported: true, available: false, reason: mp, flags: [], model: model.problem ? null : model, build };
    if (LLAMA_CVEC.test(String(c.argString || ''))) {
        return { ...base, supported: true, available: false, reason: 'Extra arguments already set a control vector: take it out there, or leave the switch off', flags: [], model, build };
    }
    return { ...base, supported: true, available: true, reason: '', flags: llamaFlags(s), model, build };
}

/**
 * A launch command that runs a control vector where it does nothing (2026-11-21): a build without --control-vector-mode
 * given that option (it stops at start), or given --control-vector on a Flash-Next model (stock Avalon applies nothing
 * and says nothing). -> the reason, or '' when the command is fine (no control vector, a build that has the option, a
 * build that could not be read, or a plain control vector on another architecture -- llama.cpp's own feature).
 */
function rawLaunchProblem(command, args, opts = {}) {
    const list = (args || []).map(String);
    const has = (f) => list.includes(f) || list.some((a) => a.startsWith(`${f}=`));
    const cvec = has('--control-vector') || has('--control-vector-scaled') || has('--control-vector-layer-range');
    const mode = has(LLAMA_MODE_FLAG);
    if (!cvec && !mode) return '';
    const k = binaryKnows(command, LLAMA_MODE_FLAG, opts);
    if (k.knows !== false) return '';
    if (mode) return `this build (${path.basename(path.dirname(String(command || '')))}/${path.basename(String(command || ''))}) has no ${LLAMA_MODE_FLAG}; it would stop at start. Use a build with the control-vector projection patch`;
    const at = list.findIndex((a) => a === '-m' || a === '--model');
    const model = at >= 0 && at + 1 < list.length ? ggufModel(list[at + 1], opts) : null;
    if (model && !model.problem && model.arch === 'qwen4exp') {
        return `this build has no ${LLAMA_MODE_FLAG}, and a build without it ignores --control-vector on Qwen3.8-Flash-Next (qwen4exp) without a word: the run would be stock. Use a build with the control-vector projection patch`;
    }
    return '';
}

// ---------------------------------------------------------------- Strata
/** The control-vector settings a Strata config file carries. -> { on, any, vector, scale, first, last, mode } */
function strataState(cfg) {
    const a = Array.isArray(cfg && cfg.args) ? cfg.args.map(String) : [];
    const val = (f, n = 1) => { const i = a.lastIndexOf(f); return i === -1 ? null : a.slice(i + 1, i + 1 + n); };
    const scaled = val('--control-vector-scaled'), plain = val('--control-vector');
    const any = !!(scaled || plain);
    const mode = (val(STRATA_MODE_FLAG) || [null])[0];
    let vector = null, scale = null;
    if (scaled) { const m = /^(.*):([\d.]+)$/.exec(scaled[0] || ''); vector = m ? m[1] : scaled[0]; scale = m ? Number(m[2]) : null; }
    else if (plain) { vector = plain[0]; scale = 1; }
    const range = val('--control-vector-layer-range', 2);
    return { on: any && mode === 'project', any, vector, scale, first: range ? Number(range[0]) : null, last: range ? Number(range[1]) : null, mode };
}

/** The model a Strata config serves: its --native GGUF, else its --exl3 folder. */
function strataModel(cfg, opts = {}) {
    const a = Array.isArray(cfg && cfg.args) ? cfg.args.map(String) : [];
    const val = (f) => { const i = a.indexOf(f); return i === -1 ? null : a[i + 1]; };
    if (val('--native')) return ggufModel(val('--native'), opts);
    if (val('--exl3')) return exl3Model(val('--exl3'), opts);
    return { problem: 'the config names no --native GGUF or --exl3 folder' };
}

/**
 * Can this Strata config project? opts: { engineHas(exe, flag) -> true | false | null, settings, + fs injections }
 * -> { engine, supported, available, wanted, baseOn, reason, vector, scale, first, last, model, cost, row }
 *   baseOn  the base file already sets the projection (a ...-esp.json): it launches as it is, the switch has nothing to add
 */
function strataSupport(baseCfg, opts = {}) {
    const s = opts.settings || settings();
    const st = strataState(baseCfg);
    const base = { engine: 'strata', wanted: wanted(opts.wanted), vector: s.vector, scale: s.scale, first: s.first, last: s.last, cost: COST, row: ROW_LABEL, note: null };
    if (st.on) {
        return { ...base, supported: true, available: true, baseOn: true, reason: '', vector: st.vector, scale: st.scale, first: st.first, last: st.last, model: null };
    }
    const exe = baseCfg && baseCfg.exe;
    const knows = typeof opts.engineHas === 'function' ? opts.engineHas(exe, STRATA_MODE_FLAG) : null;
    if (knows !== true) {
        const why = knows === false ? `this config's engine (${exe}) has no ${STRATA_MODE_FLAG}; a newer Strata install has it`
            : `this config's engine (${exe || 'none named'}) cannot be read to check for ${STRATA_MODE_FLAG}`;
        return { ...base, supported: false, available: false, baseOn: false, reason: why, model: null };
    }
    if (st.any) return { ...base, supported: true, available: false, baseOn: false, reason: `the base config already loads a control vector in ${st.mode || 'add'} mode; pick a config without one`, model: null };
    const vec = vectorInfo(s, opts);
    if (!vec.ok) return { ...base, supported: true, available: false, baseOn: false, reason: vec.problem, model: null };
    const model = strataModel(baseCfg, opts);
    const mp = modelProblem(vec, model, s);
    if (mp) return { ...base, supported: true, available: false, baseOn: false, reason: mp, model: model.problem ? null : model };
    return { ...base, supported: true, available: true, baseOn: false, reason: '', model };
}

/** Remove every control-vector option (and its values) from a Strata args list. A new list. */
function stripStrataCvec(args) {
    const out = [];
    const a = Array.isArray(args) ? args : [];
    for (let i = 0; i < a.length; i++) {
        const n = STRATA_CVEC_FLAGS[a[i]];
        if (n) { i += n; continue; }
        out.push(a[i]);
    }
    return out;
}

/**
 * A copy of a Strata config with the projection on: any control-vector option it had removed, the configured ones
 * appended (so applying it twice gives the same file), and a config default that would switch it off for every request
 * ("sampling": { "experimental_speed_projection": false }, Strata DETAILS.md) taken out. `cfg` is not changed.
 */
function withStrataProjection(cfg, s) {
    const out = JSON.parse(JSON.stringify(cfg));
    out.args = [...stripStrataCvec(out.args), '--control-vector-scaled', `${s.vector}:${fmtScale(s.scale)}`,
        '--control-vector-layer-range', String(s.first), String(s.last), STRATA_MODE_FLAG, 'project', '--cvec-dir', 'per-layer'];
    if (out.sampling && typeof out.sampling === 'object' && out.sampling.experimental_speed_projection === false) {
        out.sampling = { ...out.sampling };
        delete out.sampling.experimental_speed_projection;
    }
    return out;
}

/** The name part of a Strata config's copy with the projection: `<base>-esp`, or the base name when it has `esp` already. */
function strataStem(baseName) {
    const name = String(baseName || '').replace(/\.json$/, '');
    return name.toLowerCase().split(/[-.]+/).includes(ROW_KEY) ? name : `${name}-${ROW_KEY}`;
}

module.exports = { configure, settings, wanted, vectorInfo, ggufModel, exl3Model, modelProblem, binaryKnows, wrapperTarget, llamaFlags,
    llamaSupport, rawLaunchProblem, strataState, strataModel, strataSupport, stripStrataCvec, withStrataProjection, strataStem, settingsLine,
    fmtScale, ROW_KEY, ROW_LABEL, LLAMA_MODE_FLAG, STRATA_MODE_FLAG, COST };
