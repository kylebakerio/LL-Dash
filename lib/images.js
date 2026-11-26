'use strict';
// --- THE LAUNCHER'S "IMAGES" SWITCH (2026-11-13) ---
// Kyle: "the dash launcher should allow enabling image features." llama-server could already load a projector, but the
// switch sat in the collapsed "Template & vision" group, and Strata had no way at all. The switch now sits in the
// Model section of the launcher, for both engines. It works per launch:
//   - it is off at every page load, profile load and engine switch;
//   - it is never saved in a profile;
//   - it is never part of a queue preset. lib/queue.js calls strata.resolveLaunch without the `images` option, and the
//     save path stores mmprojEnabled: false.
// This file says whether a launch CAN read pictures, what it would load, and what it costs. Nothing here starts
// anything.
//
//   llama-server  `--mmproj FILE`, where FILE is the form's projector path (a profile's mmprojPath, else the projector
//                 lib/mmproj.js pairs with the model). `--no-mmproj-offload` keeps the projector in system RAM unless the
//                 launch asks for the card. buildLlamaArgs in server4.js writes these flags from mmprojEnabled /
//                 mmprojPath / mmprojOffload, as it has since the mmproj field existed.
//   Strata        `--vision` plus the config's "vision" section, the run-config shape setup.py writes and
//                 serve/server.py (class Vision) reads:
//                   { exe: <engine dir>/strata-vision, mmproj, model: <the --native gguf>, gpu: false, max_tokens: 300,
//                     threads: half the logical CPUs, at most 16 }
//                 It uses the CPU picture reader on purpose:
//                   - the reader takes no VRAM (Strata's README), and every launcher config is sized for the card;
//                   - the GPU reader (strata-vision-hip) keeps about 1.4 GiB of VRAM and "has not run on an RDNA3 card"
//                     (docs/AMD_HIP.md).
//                 max_tokens 300 and the thread rule are setup.py's own for a CPU reader (VISION, vision_threads).
//                 The projector is looked for where setup.py puts it: beside the --native gguf, or in that folder's
//                 parent (the models root).
//
//   llamaSupport(cfg, { buildKnows, exists, size })
//       -> { engine, supported, available, projector, bytes, missing, reason, cost, costLine }
//   strataSupport(cfg, { basePath, exists, size, readdir, readText, cpuCount })
//       -> { engine, supported, available, projector, bytes, reader, model, missing, expected, reason, cost, costLine,
//            gpuReader, onCard }
//   withStrataVision(cfg, info) -> a copy of cfg with `--vision` and the "vision" section (cfg itself is not changed)
//
// ON THE CARD (2026-11-13, Kyle: "grey out the 'projector on the card' image option when it doesn't fit, with a tooltip
// on hover explaining why"). The answer's `onCard` says whether the launcher offers the card for the pictures:
//   llama-server  server4.js adds it to the preview's answer (lib/projfit.js: a VRAM estimate of the resolved command).
//   Strata        never: `onCard` is always { fits: false, estimated: false, title }. The GPU reader is the only way
//                 onto the card, and Strata's own docs say it "has not run on an RDNA3 card"; the launcher writes the
//                 CPU reader (gpu: false) whatever the box shows. `gpuReader` says whether the install has it built.
//
// Every file-system call can be injected for tests. Tested in test/images.test.js and test/projfit.test.js.

const fs = require('fs');
const os = require('os');
const path = require('path');

const STRATA_CPU_READER = 'strata-vision';          // strata_control/vision_reader.py CPU_READER
const STRATA_GPU_READER = 'strata-vision-hip';      // setup.py HVEXE: Strata's picture reader on an AMD card (never written here)
const STRATA_CPU_MAX_TOKENS = 300;                  // setup.py VISION["cpu"]["max_tokens"]
const STRATA_THREADS_CAP = 16;                      // setup.py VISION_THREADS_CAP

// What each engine's docs say a projector costs, quoted where the docs give a number.
const COST = {
    llama: 'llama.cpp\'s docs give no memory figure for a projector (it holds about its file size) and say "By default, multimodal projector will be offloaded to GPU"; '
        + 'the launcher keeps it in system RAM (--no-mmproj-offload) unless "projector in system RAM" is unticked. With a projector loaded, llama-server turns off context shift and --cache-reuse (its own log says so).',
    strata: 'CPU picture reader: "a few seconds per picture, nothing taken from the card\'s memory" (Strata README); about 1 GB of RAM for the 0.9 GB projector. '
        + 'The GPU reader would keep about 1.4 GiB of VRAM and "has not run on an RDNA3 card" (docs/AMD_HIP.md), so it is not used here.',
};

// The same, in one line for the launcher's row (the long text is its tooltip).
const COST_LINE = {
    llama: 'llama.cpp\'s docs state no size: a projector takes about its file size, in system RAM here (on the card if unticked).',
    strata: 'Strata\'s docs: the CPU reader takes no VRAM and a few seconds a picture; the GPU reader (not used) keeps ~1.4 GiB of VRAM.',
};

const defaults = {
    exists: (p) => fs.existsSync(p),
    size: (p) => { try { return fs.statSync(p).size; } catch { return null; } },
    readdir: (d) => { try { return fs.readdirSync(d); } catch { return []; } },
    readText: (p) => fs.readFileSync(p),
    cpuCount: () => (typeof os.availableParallelism === 'function' ? os.availableParallelism() : os.cpus().length),
};

const str = (v) => (v === undefined || v === null ? '' : String(v).trim());

/** Can this llama-server launch read pictures, and with what? `cfg` is a launch config (the form's, or a profile's). */
function llamaSupport(cfg, opts = {}) {
    const o = { ...defaults, ...opts };
    const c = cfg && typeof cfg === 'object' ? cfg : {};
    const knows = typeof o.buildKnows === 'function' ? o.buildKnows('--mmproj') : true;
    const out = { engine: 'llama-server', supported: knows !== false, available: false, projector: null, bytes: null, missing: [], reason: '', cost: COST.llama, costLine: COST_LINE.llama };
    if (!out.supported) { out.reason = 'this build has no --mmproj option'; return out; }
    const model = str(c.modelPath);
    const p = str(c.mmprojPath);
    if (!p) {
        out.reason = `no projector paired with ${model ? path.basename(model) : 'this model'}: none in its Hugging Face repo or beside it. Set one under Template & vision`;
        return out;
    }
    out.projector = p;
    if (!p.startsWith('/')) { out.reason = `the projector path is not absolute: ${p}`; return out; }
    if (!o.exists(p)) { out.missing = [p]; out.reason = `needs its projector ${path.basename(p)} (not on this machine)`; return out; }
    out.bytes = o.size(p);
    out.available = true;
    return out;
}

// Cached reads of an install's files (an engine binary is ~50 MB): key = path + size + mtime, as lib/strata.js engineHas.
const textCache = new Map();
function fileHas(p, needle, readText) {
    let sig;
    try { const st = fs.statSync(p); sig = `${p}:${st.size}:${st.mtimeMs}:${needle}`; } catch { return null; }
    if (readText === defaults.readText && textCache.has(sig)) return textCache.get(sig);
    let hit;
    try { hit = Buffer.from(readText(p)).includes(Buffer.from(needle)); } catch { return null; }
    if (readText === defaults.readText) textCache.set(sig, hit);
    return hit;
}

function argValue(cfg, flag) {
    const args = Array.isArray(cfg && cfg.args) ? cfg.args : [];
    const i = args.indexOf(flag);
    return i === -1 || i + 1 >= args.length ? null : String(args[i + 1]);
}

// The projector a Strata config would read pictures with: the file's own "vision" section first, then setup.py's places
// (beside the --native gguf, then the models root above it). Swift has its own projector; any other Flash-Next build takes
// ISTA's (setup.py names that file for both the GSQ-RCO and the Unsloth families).
function strataProjector(cfg, native, o) {
    if (cfg && cfg.vision && typeof cfg.vision === 'object' && str(cfg.vision.mmproj)) return { path: str(cfg.vision.mmproj), expected: null };
    if (!native) return { path: null, expected: null };
    const swift = /^swift[-_]/i.test(path.basename(native));
    const expected = /flash[-_]?next/i.test(path.basename(native)) ? (swift ? 'mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf' : 'mmproj-Qwen3.8-Flash-Next-BF16.gguf') : null;
    const dirs = [path.dirname(native), path.dirname(path.dirname(native))];
    for (const dir of dirs) {
        const names = o.readdir(dir).filter((n) => /^mmproj.*\.gguf$/i.test(n) && /swift/i.test(n) === swift).sort();
        const pick = (expected && names.includes(expected)) ? expected : names[0];
        if (pick) return { path: path.join(dir, pick), expected };
    }
    return { path: null, expected, dirs };
}

// Strata's `onCard`: never offered. The tooltip quotes Strata's docs/AMD_HIP.md and says whether this install has the reader.
function strataOnCard(gpuReader) {
    const built = gpuReader && gpuReader.built;
    const title = 'On the card is not offered for Strata: its GPU picture reader (strata-vision-hip) keeps about 1.4 GiB of VRAM '
        + 'and "has not run on an RDNA3 card" (Strata\'s docs/AMD_HIP.md); it is untested on RDNA3'
        + (built ? '. This install has it built, but the launcher does not use it.' : ', and this install does not have it built.')
        + ' The launcher uses the CPU reader, which takes no VRAM.';
    return { fits: false, estimated: false, strata: true, reason: 'Strata\'s GPU picture reader is untested on RDNA3', title };
}

/**
 * Can this Strata config read pictures here? `cfg` is the base config file's JSON (strata.readConfig); `basePath` its path
 * (for the install directory when the file names no `cwd`).
 */
function strataSupport(cfg, opts = {}) {
    const o = { ...defaults, ...opts };
    const c = cfg && typeof cfg === 'object' ? cfg : {};
    const out = { engine: 'strata', supported: false, available: false, projector: null, bytes: null, reader: null, model: null, missing: [], expected: null, reason: '', cost: COST.strata, costLine: COST_LINE.strata };
    const exe = str(c.exe);
    const install = str(c.cwd) || (o.basePath ? path.dirname(o.basePath) : '');
    // the server and the engine must both read pictures: serve/server.py's class Vision, and the engine's --vision
    const serveOk = install ? fileHas(path.join(install, 'serve', 'server.py'), 'class Vision', o.readText) : null;
    const engineOk = exe ? fileHas(exe, '--vision', o.readText) : null;
    if (serveOk === false || engineOk === false) {
        out.reason = serveOk === false ? 'this Strata install\'s server has no picture support' : 'this config\'s engine has no --vision option';
        return out;
    }
    out.supported = true;
    if (c.lazy_load) { out.reason = 'this config loads lazily (lazy_load), which Strata allows for text only'; return out; }
    const native = argValue(c, '--native');
    out.model = native;
    out.reader = exe ? path.join(path.dirname(exe), STRATA_CPU_READER) : null;
    // the card is never offered for Strata's pictures (see the header): say why, whether or not the GPU reader is built
    const gpuPath = exe ? path.join(path.dirname(exe), STRATA_GPU_READER) : null;
    out.gpuReader = { path: gpuPath, built: !!(gpuPath && o.exists(gpuPath)) };
    out.onCard = strataOnCard(out.gpuReader);
    const pj = strataProjector(c, native, o);
    out.projector = pj.path;
    out.expected = pj.expected;
    const reasons = [];
    if (!native) reasons.push('the config names no --native gguf for the picture reader\'s vocabulary');
    if (!out.reader || !o.exists(out.reader)) {
        if (out.reader) out.missing.push(out.reader);
        reasons.push(`needs the picture reader ${out.reader || STRATA_CPU_READER}. This install was built without it; Strata's setup builds it with --vision cpu`);
    }
    if (!pj.path) {
        const want = pj.expected || 'an mmproj*.gguf';
        if (native) out.missing.push(path.join(path.dirname(native), pj.expected || 'mmproj-*.gguf'));
        reasons.push(`needs its projector ${want} beside ${native ? path.basename(native) : 'the model'} or one folder up (not on this machine)`);
    } else if (!o.exists(pj.path)) {
        out.missing.push(pj.path);
        reasons.push(`needs its projector ${path.basename(pj.path)} (not on this machine)`);
    } else {
        out.bytes = o.size(pj.path);
    }
    if (reasons.length) { out.reason = reasons.join('; '); return out; }
    out.available = true;
    return out;
}

/** cfg + `--vision` + the "vision" section for the CPU reader `info` names. Throws when `info` cannot read pictures. */
function withStrataVision(cfg, info, opts = {}) {
    if (!info || !info.available) throw new Error(`images are not available for this config${info && info.reason ? `: ${info.reason}` : ''}`);
    const o = { ...defaults, ...opts };
    const out = JSON.parse(JSON.stringify(cfg));
    out.args = Array.isArray(out.args) ? out.args : [];
    if (!out.args.includes('--vision')) out.args.push('--vision');
    const threads = Math.max(1, Math.min(Math.floor(Number(o.cpuCount()) / 2) || 1, STRATA_THREADS_CAP));
    out.vision = { exe: info.reader, mmproj: info.projector, model: info.model, gpu: false, max_tokens: STRATA_CPU_MAX_TOKENS, threads };
    return out;
}

module.exports = { llamaSupport, strataSupport, withStrataVision, COST, COST_LINE, STRATA_CPU_READER, STRATA_GPU_READER };
