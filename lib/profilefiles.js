'use strict';
// --- A SAVED PROFILE'S FILES ON THIS MACHINE (2026-11-11) ---
// GET /api/profiles says how each saved profile fits this machine (lib/topology.js availability: its cards, its memory),
// and until now that was all it checked: a profile whose model file had been deleted, or moved to cold storage with no
// link left behind, read "ready" in the picker and failed only once llama-server or the Strata engine tried to load it.
// Weights get deleted to free disk (a whole family at a time), so every such deletion left the launcher with profiles
// that looked fine and could not start. Now a missing file makes the profile `unavailable`, with the file named, and the
// picker folds it into "Not runnable on this machine" like a profile that needs a card this machine lacks.
//
//   missingProfileFiles(cfg)   -> the absolute paths a profile config needs that are not here ([] = complete). A llama
//                                 profile: its model (every part of a split gguf), its draft model, its mmproj when
//                                 enabled. A Strata profile: its base config file, then every file that config names
//                                 (lib/strata.js missingFiles). A path not yet absolute (an unexpanded ${ROOT}) is not judged.
//   unavailableFor(avail, missing) -> the availability entry with the files said, status `unavailable`
//
// The paths come from the profile as GET /api/profiles serves it (lib/paths.js expandProfile). `exists` / `readConfig`
// are injectable for tests. Tested in test/profilefiles.test.js.

const fs = require('fs');
const path = require('path');
const strata = require('./strata');
const { partPaths } = require('./modelscan');

function missingProfileFiles(cfg, { exists = fs.existsSync, readConfig = strata.readConfig } = {}) {
    const c = cfg && typeof cfg === 'object' ? cfg : {};
    if (c.engine === 'strata') {
        const base = typeof c.strataBase === 'string' ? c.strataBase.trim() : '';
        if (!base || !base.startsWith('/')) return [];
        if (!exists(base)) return [base];
        let file;
        try { file = readConfig(base); } catch { return [base]; }
        return strata.missingFiles(file, { exists });
    }
    const out = [];
    const add = (p) => {
        if (typeof p !== 'string' || !p.trim().startsWith('/')) return;
        for (const q of partPaths(p.trim())) if (!exists(q) && !out.includes(q)) out.push(q);
    };
    add(c.modelPath);
    add(c.specDraftModel);
    if (c.mmprojEnabled) add(c.mmprojPath);
    return out;
}

/** "Needs its model file Qwen3.8-27B-UD-Q6_K_XL.gguf (not on this machine)." -- basenames, at most three named. */
function missingReason(missing) {
    const names = [...new Set((missing || []).map((p) => path.basename(String(p))))];
    if (!names.length) return '';
    const shown = names.slice(0, 3).join(', ') + (names.length > 3 ? ` and ${names.length - 3} more` : '');
    return `Needs ${names.length === 1 ? 'its file' : 'files'} ${shown} (not on this machine: deleted or moved).`;
}

function unavailableFor(avail, missing) {
    if (!missing || !missing.length) return avail;
    const a = avail && typeof avail === 'object' ? avail : {};
    const said = missingReason(missing);
    const reason = a.status === 'unavailable' && a.reason ? `${a.reason} ${said}` : said;
    return { status: 'unavailable', reason, placement: null, missing: [...missing] };
}

module.exports = { missingProfileFiles, missingReason, unavailableFor };
