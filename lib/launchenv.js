'use strict';
// --- THE ENVIRONMENT A DASHBOARD LAUNCH RUNS WITH (2026-11-11) ---
// The benchmark queue starts every llama-server with LLAMA_ARG_CTX_CHECKPOINTS=4 (codebench tools/queue-vars.env,
// since 2026-10-21): 4 context checkpoints per slot instead of llama.cpp's 32. A checkpoint is a copy of a hybrid
// model's recurrent state in system RAM (a few hundred MiB each), taken as each prompt is read, so 32 of them can hold
// several GB. The dashboard's own launches inherited pm2's environment and ran with 32: the same flags as a queue item
// but a different setup, with more host memory taken beside whatever the queue runs on the other card.
//
// Now a dashboard launch gets the same default, as an environment variable rather than a flag: the launch command a
// profile produces is unchanged, a `--ctx-checkpoints` / `-ctxcp` flag in it still wins (llama.cpp reads the variable
// only when the flag is absent), and a value already in the dashboard's own environment is kept. An engine that does
// not read the variable (Strata's launcher) is unaffected. Pure. Tested in test/launchenv.test.js.

const DEFAULTS = Object.freeze({ LLAMA_ARG_CTX_CHECKPOINTS: '4' });

/** The environment for a spawned model server: `base` (default process.env) plus each default it does not set. */
function launchEnv(base = process.env) {
    const out = { ...(base || {}) };
    for (const [k, v] of Object.entries(DEFAULTS)) if (out[k] === undefined || out[k] === null || out[k] === '') out[k] = v;
    return out;
}

module.exports = { launchEnv, DEFAULTS };
