'use strict';
// --- "PROJECTOR ON THE CARD": DOES IT FIT? (2026-11-13) ---
// Kyle: "grey out the 'projector on the card' image option when it doesn't fit, with a tooltip on hover explaining why."
// The launcher's Images row (lib/images.js, ui/shared/launchimages.js) keeps llama-server's image projector in system RAM
// by default (--no-mmproj-offload). Unticking "projector in system RAM" puts it on the card. This file says whether it
// would fit there, for the launch command the preview just resolved. Nothing here starts anything; the command is never
// changed by it.
//
// THE RULE. On the card is offered only when the estimate clearly fits:
//     model + context (this launch's working peak on the projector's card)
//   + the projector file
//   + PICTURE_MIB (the projector's working buffer while it reads a picture)
//   + MARGIN_MIB (the estimate's own error)          <=  the card's memory
// Anything the estimate does not cover (a tensor placement rule, a split mode it does not model, an attention type it
// does not size, a card whose size is unknown...) means "no estimate", and no estimate means on the card is greyed out
// too. The answer says which.
//
// THE ESTIMATE, per card of the launch (the projector goes to the launch's first -dev card: llama.cpp's
// common/arg.cpp defaults --mmproj-device to the first --device; a launch naming --mmproj-device gets no estimate):
//   weights   every tensor of the model (all shards) on the card its layer is on. token_embd stays in system RAM
//             (llama.cpp keeps the input layer on the CPU) unless the model has no output.weight (then it is the output
//             too). Layers go to cards as llama.cpp's layer split assigns them (-ts shares); the output on the last card.
//   KV        every attention layer (attn_k, or a fused attn_qkv in a layer with no ssm_* tensors): n_ctx x KV heads x
//             (key length x K type + value length x V type). The MTP layers (nextn_predict_layers, the last blocks)
//             count once more with --spec-type draft-mtp: the draft context has its own cache.
//   state     every recurrent (ssm_*) layer: conv + delta/ssm state in f32, per parallel slot (-np; 4 when unset).
//   overhead  OVERHEAD_BASE_MIB + one logits buffer (vocab x 512 x 4 bytes) per context (two with draft-mtp), on EVERY
//             card of the launch, not shared out: compute buffers, the runtime's memory pool after long prompts, the
//             backend's own context.
// CALIBRATION (2026-11-13, one RX 7900 XTX of 24,560 MiB, llama.cpp b11815 ROCm, Qwen3.8-27B UD-Q4_K_XL, 128k context,
// KV q8_0, MTP draft-mtp, -np 1):
//   - projector in system RAM: 22,713 MiB after load, 22,984 after the first text request, 23,831 with pictures; the same
//     launch's recorded readings in long text-only agent runs sat at 23,855-23,865 MiB. The working peak is ~23,865 MiB.
//   - projector on the card (mmproj-F16, 927,607,488 bytes): 23,849 MiB after load (+1,136 = the file + ~250 MiB of
//     encoder buffer), 24,521 MiB at the first picture, then "ROCm error: out of memory" and the server died.
//   For that launch this file's parts are weights 16,053 + KV 4,896 + state 150 + logits 970 MiB; OVERHEAD_BASE_MIB is
//   the rest of the ~23,865 MiB peak, rounded. So the estimate is 23,869 MiB, the projector needs 885 + 512 more, and the
//   card has 691 MiB left: about 0.7 GB short, and on the card is greyed out (test/projfit.test.js holds this case).
//   PICTURE_MIB: the encoder's buffer measured ~250 MiB at its warmup size, with 200-token pictures; larger pictures take
//   more, so twice that. Not measured past that. MARGIN_MIB covers the rest; an estimate that is off by more than a GiB
//   on another model or split is possible, which is why it is a margin and the tooltip says "estimate".
//
//   llamaOnCard({ args, projectorBytes, cardMib, readModel }) -> answer (below)
//   estimateLlama(args, model, opts)                          -> { ok, reason, cards: [{ id, mib, parts }], ... }
//   launchFlags(args)                                         -> the flags the estimate reads (last one wins)
//
// The answer (`onCard`, carried in the preview's `images`, additive):
//   { fits: bool, estimated: bool, card, cardMib, modelMib, projectorMib, needMib, shortMib, headroomMib, reason, title }
//   fits false + estimated false: no estimate for this launch (reason says why); fits false + estimated true: it does
//   not fit; fits true: it fits with MARGIN_MIB to spare. `title` is the tooltip text. Tested in test/projfit.test.js.

const path = require('path');
const gguf = require('./gguf');

const MIB = 1048576;
const OVERHEAD_BASE_MIB = 1800;
const PICTURE_MIB = 512;
const MARGIN_MIB = 1024;
const UBATCH = 512;           // llama.cpp's default -ub; a larger one is not modelled
const NP_AUTO = 4;            // llama-server's slots when -np is unset (server.cpp: "n_parallel = 4")
const CTX_PAD = 256;

// bytes per element of a KV cache type (ggml block size / elements per block)
const KV_BYTES = { f32: 4, f16: 2, bf16: 2, q8_0: 34 / 32, q5_1: 24 / 32, q5_0: 22 / 32, q4_1: 20 / 32, q4_0: 18 / 32, iq4_nl: 18 / 32 };

// Flags that place tensors or take memory this estimate does not model: any of them means no estimate.
const NOT_MODELLED = {
    '-ot': 'a tensor placement rule (-ot)', '--override-tensor': 'a tensor placement rule (--override-tensor)',
    '-ncmoe': 'experts in system RAM (--n-cpu-moe)', '--n-cpu-moe': 'experts in system RAM (--n-cpu-moe)',
    '-cmoe': 'experts in system RAM (--cpu-moe)', '--cpu-moe': 'experts in system RAM (--cpu-moe)',
    '-nkvo': 'the KV cache in system RAM (--no-kv-offload)', '--no-kv-offload': 'the KV cache in system RAM (--no-kv-offload)',
    '-md': 'a separate draft model', '--model-draft': 'a separate draft model', '--spec-draft-model': 'a separate draft model',
    '--lora': 'a LoRA adapter', '--lora-scaled': 'a LoRA adapter', '--control-vector': 'a control vector', '--control-vector-scaled': 'a control vector',
    '--rpc': 'RPC workers', '-mmdev': 'its own projector device (--mmproj-device)', '--mmproj-device': 'its own projector device (--mmproj-device)',
    '--moe-cache-mib': 'an expert cache (--moe-cache-mib)', '--kv-unified-per-slot': 'a per-slot KV size (--kv-unified-per-slot)',
};
const ALIAS = {
    '-c': 'ctx', '--ctx-size': 'ctx', '-ngl': 'ngl', '--gpu-layers': 'ngl', '--n-gpu-layers': 'ngl',
    '-ctk': 'ctk', '--cache-type-k': 'ctk', '-ctv': 'ctv', '--cache-type-v': 'ctv', '-fa': 'fa', '--flash-attn': 'fa',
    '-ub': 'ub', '--ubatch-size': 'ub', '-np': 'np', '--parallel': 'np', '-dev': 'dev', '--device': 'dev',
    '-ts': 'ts', '--tensor-split': 'ts', '-sm': 'sm', '--split-mode': 'sm', '-mg': 'mg', '--main-gpu': 'mg',
    '--spec-type': 'spec', '-m': 'model', '--model': 'model',
};

/** The flags of a llama-server argument list the estimate reads. Later flags win, as in llama.cpp. */
function launchFlags(args) {
    const a = (args || []).map(String);
    const out = { notModelled: [] };
    for (let i = 0; i < a.length; i++) {
        const t = a[i];
        const eq = t.indexOf('=');
        const flag = t.startsWith('--') && eq > 0 ? t.slice(0, eq) : t;
        const inline = t.startsWith('--') && eq > 0 ? t.slice(eq + 1) : null;
        if (NOT_MODELLED[flag]) { if (!out.notModelled.includes(NOT_MODELLED[flag])) out.notModelled.push(NOT_MODELLED[flag]); continue; }
        const key = ALIAS[flag];
        if (!key) continue;
        const v = inline !== null ? inline : a[i + 1];
        if (inline === null) i++;
        out[key] = v === undefined ? '' : String(v);
    }
    return out;
}

const num = (v) => (v === undefined || v === null || String(v).trim() === '' ? NaN : Number(v));
const mib = (bytes) => bytes / MIB;

// llama.cpp's layer split (llama-model.cpp load_tensors): layer i goes to the first card whose cumulative share passes
// i / act, act = min(ngl, n_layer + 1); the output to the card of (act - 1) / act.
function layerCards(nLayer, shares, act) {
    const total = shares.reduce((s, x) => s + x, 0);
    const cum = [];
    let run = 0;
    for (const s of shares) { run += s / total; cum.push(run); }
    const pick = (f) => { const k = cum.findIndex((c) => c > f); return k === -1 ? shares.length - 1 : k; };
    const layers = Array.from({ length: nLayer }, (_, i) => pick(i / act));
    return { layers, output: pick((act - 1) / act) };
}

/**
 * Per-card VRAM estimate of a llama-server launch. `args` is the resolved argument list (without the binary), `model`
 * a gguf.readModel answer. -> { ok: true, cards: [{ id, mib, parts: { weights, kv, state, overhead } }] }, or
 * { ok: false, reason } when the launch has something the estimate does not cover.
 */
function estimateLlama(args, model, opts = {}) {
    const f = launchFlags(args);
    const no = (reason) => ({ ok: false, reason });
    if (f.notModelled.length) return no(`it has ${f.notModelled.join(', ')}`);
    if (!model || !Array.isArray(model.tensors) || !model.tensors.length) return no('the model file could not be read');
    const kv = model.kv || {};
    const arch = String(model.arch || kv['general.architecture'] || '');
    const k = (name) => kv[`${arch}.${name}`];
    const nLayer = Number(k('block_count'));
    if (!(nLayer > 0)) return no(`the model file gives no layer count (${arch || 'no architecture'})`);
    if (k('attention.kv_lora_rank') !== undefined) return no(`its attention (${arch}, compressed KV) is not sized by this estimate`);

    // cards
    const devs = String(f.dev || '').split(',').map((s) => s.trim()).filter(Boolean);
    if (!devs.length || devs.includes('none')) return no('it names no device (-dev)');
    if (devs.some((d) => /^RPC/i.test(d))) return no('it uses RPC workers');
    const sm = String(f.sm || 'layer').toLowerCase();
    let shares;
    if (devs.length === 1) shares = [1];
    else if (sm === 'none') shares = devs.map((_, i) => (i === (num(f.mg) || 0) ? 1 : 0));
    else if (sm !== 'layer') return no(`the ${sm} split mode is not modelled`);
    else {
        shares = String(f.ts || '').split(/[,/]/).map((s) => Number(s.trim()));
        if (shares.length !== devs.length || shares.some((s) => !(s >= 0)) || !shares.some((s) => s > 0)) return no('its split across cards has no -ts shares (llama-server would split by free memory)');
    }

    // layers on the GPU, context, cache types, batch, slots
    const nglRaw = String(f.ngl || '').toLowerCase();
    const ngl = nglRaw === 'all' ? Infinity : num(nglRaw);
    if (!(ngl >= nLayer + 1)) return no(`not every layer is on the GPU (-ngl ${f.ngl || 'unset'}, the model has ${nLayer} + output)`);
    let ctx = num(f.ctx);
    if (!Number.isFinite(ctx) || ctx === 0) ctx = Number(k('context_length'));
    if (!(ctx > 0)) return no('its context size is unknown');
    ctx = Math.ceil(ctx / CTX_PAD) * CTX_PAD;
    const ctk = String(f.ctk || 'f16').toLowerCase();
    const ctv = String(f.ctv || 'f16').toLowerCase();
    if (!KV_BYTES[ctk] || !KV_BYTES[ctv]) return no(`the KV cache type ${KV_BYTES[ctk] ? ctv : ctk} is not sized by this estimate`);
    if (/^(off|0|false|disabled?)$/i.test(String(f.fa || ''))) return no('flash attention is off (its attention buffers are not modelled)');
    const ub = Number.isFinite(num(f.ub)) ? num(f.ub) : UBATCH;
    if (ub > UBATCH) return no(`its micro-batch (-ub ${ub}) is larger than the ${UBATCH} the estimate was measured with`);
    const npRaw = num(f.np);
    const nSeq = npRaw >= 1 ? npRaw : NP_AUTO;
    const mtp = String(f.spec || '').split(',').map((s) => s.trim()).includes('draft-mtp');

    // which card each layer and the output are on
    const act = Math.min(ngl, nLayer + 1);
    const { layers: layerCard, output: outCard } = layerCards(nLayer, shares, act);
    const cards = devs.map((id) => ({ id, weights: 0, kv: 0, state: 0, overhead: 0 }));

    // weights
    const byLayer = new Map();
    const hasOutput = model.tensors.some((t) => t.name === 'output.weight');
    for (const t of model.tensors) {
        const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
        if (m) {
            const i = Number(m[1]);
            if (!(i < nLayer)) return no(`tensor ${t.name} is past the model's ${nLayer} layers`);
            if (!byLayer.has(i)) byLayer.set(i, new Set());
            byLayer.get(i).add(m[2]);
            cards[layerCard[i]].weights += t.bytes;
        } else if (t.name === 'token_embd.weight') {
            if (!hasOutput) cards[outCard].weights += t.bytes;   // tied embeddings: the output layer is this tensor again
        } else {
            cards[outCard].weights += t.bytes;
        }
    }

    // KV and recurrent state
    const nHead = Number(k('attention.head_count'));
    const nEmbd = Number(k('embedding_length'));
    const headKv = k('attention.head_count_kv');
    const kvHeads = (i) => (Array.isArray(headKv) ? Number(headKv[i]) : Number(headKv !== undefined ? headKv : nHead));
    const keyLen = Number(k('attention.key_length')) || (nEmbd && nHead ? nEmbd / nHead : NaN);
    const valLen = Number(k('attention.value_length')) || keyLen;
    const nextn = Math.max(0, Number(k('nextn_predict_layers')) || 0);
    const convK = Number(k('ssm.conv_kernel'));
    const dState = Number(k('ssm.state_size'));
    const dInner = Number(k('ssm.inner_size'));
    for (let i = 0; i < nLayer; i++) {
        const names = byLayer.get(i) || new Set();
        const ssm = [...names].some((n) => n.startsWith('ssm_'));
        const attn = names.has('attn_k.weight') || (names.has('attn_qkv.weight') && !ssm);
        if (attn) {
            const h = kvHeads(i);
            if (!(h >= 0) || !(keyLen > 0) || !(valLen > 0)) return no(`the model file does not give layer ${i}'s attention shape`);
            const perCtx = ctx * h * (keyLen * KV_BYTES[ctk] + valLen * KV_BYTES[ctv]);
            const copies = mtp && i >= nLayer - nextn ? 2 : 1;
            cards[layerCard[i]].kv += perCtx * copies;
        }
        if (ssm) {
            const conv = model.tensors.find((t) => t.name === `blk.${i}.ssm_conv1d.weight`);
            const channels = conv && conv.dims.length > 1 ? Number(conv.dims[1]) : NaN;
            if (!(convK > 0) || !(dState > 0) || !(dInner > 0) || !(channels > 0)) return no(`the model file does not give layer ${i}'s recurrent state size`);
            cards[layerCard[i]].state += nSeq * 4 * ((convK - 1) * channels + dState * dInner);
        }
    }

    // overhead, on every card
    const outT = model.tensors.find((t) => t.name === 'output.weight') || model.tensors.find((t) => t.name === 'token_embd.weight');
    const tokens = kv['tokenizer.ggml.tokens'];
    const vocab = (outT && outT.dims.length > 1 && Number(outT.dims[1])) || (tokens && Number(tokens.length)) || 0;
    if (!(vocab > 0)) return no('the model file gives no vocabulary size');
    const logits = vocab * UBATCH * 4;
    for (const c of cards) c.overhead = OVERHEAD_BASE_MIB * MIB + logits * (mtp ? 2 : 1);

    return {
        ok: true, ctx, ctk, ctv, nSeq, mtp, vocab, splitMode: devs.length > 1 ? sm : null,
        cards: cards.map((c) => ({ id: c.id, mib: Math.round(mib(c.weights + c.kv + c.state + c.overhead)),
            parts: { weights: Math.round(mib(c.weights)), kv: Math.round(mib(c.kv)), state: Math.round(mib(c.state)), overhead: Math.round(mib(c.overhead)) } })),
    };
}

const gb = (m) => (m / 1024).toFixed(1);

/**
 * Does the projector fit on its card for this launch? args: the resolved llama-server args; projectorBytes: the
 * projector file's size; cardMib(id): the card's total memory in MiB (null when unknown); cardLabel(id): the card's name
 * for the tooltip (optional); readModel: gguf.readModel (injectable). -> the `onCard` answer described at the top.
 */
function llamaOnCard({ args, projectorBytes, cardMib, cardLabel, readModel = gguf.readModel } = {}) {
    const keep = 'Keep the projector in system RAM.';
    const base = { fits: false, estimated: false, card: null, cardMib: null, modelMib: null, projectorMib: null, needMib: null, shortMib: null, headroomMib: null, marginMib: MARGIN_MIB, pictureMib: PICTURE_MIB, reason: '', title: '' };
    const noEstimate = (reason, extra = {}) => ({ ...base, ...extra, reason, title: `On the card is not offered: no VRAM estimate for this launch, because ${reason}. ${keep}` });
    const f = launchFlags(args);
    const devs = String(f.dev || '').split(',').map((s) => s.trim()).filter(Boolean);
    const card = devs[0] || null;
    if (!(Number(projectorBytes) > 0)) return noEstimate('the projector\'s size is unknown', { card });
    const projectorMib = Math.round(mib(Number(projectorBytes)));
    if (f.notModelled.length) return noEstimate(`it has ${f.notModelled.join(', ')}`, { card, projectorMib });
    if (!card) return noEstimate('it names no device (-dev)', { projectorMib });
    const total = typeof cardMib === 'function' ? Number(cardMib(card)) : NaN;
    if (!(total > 0)) return noEstimate(`the size of ${card} is unknown (no device listing for this build yet)`, { card, projectorMib });
    if (!f.model) return noEstimate('it names no model file', { card, cardMib: total, projectorMib });
    let model;
    try { model = readModel(f.model); } catch (e) { return noEstimate(`the model file could not be read (${e.message})`, { card, cardMib: total, projectorMib }); }
    const est = estimateLlama(args, model);
    if (!est.ok) return noEstimate(est.reason, { card, cardMib: total, projectorMib });
    const mine = est.cards.find((c) => c.id === card) || est.cards[0];
    const modelMib = mine.mib;
    const needMib = modelMib + projectorMib + PICTURE_MIB;
    const shortMib = Math.max(0, needMib - total);
    const headroomMib = total - needMib;
    const fits = headroomMib >= MARGIN_MIB;
    let label = null;
    try { label = typeof cardLabel === 'function' ? cardLabel(card) : cardLabel; } catch { label = null; }
    const name = label ? `${label} (${card})` : card;
    const parts = `weights ${gb(mine.parts.weights)} + KV cache ${gb(mine.parts.kv)}${mine.parts.state ? ` + recurrent state ${gb(mine.parts.state)}` : ''} + buffers ${gb(mine.parts.overhead)} GB`;
    const how = `Estimate from the model file and this command (${parts}), calibrated on a measured launch; the projector needs its file (${gb(projectorMib)} GB) plus about ${gb(PICTURE_MIB)} GB while it reads a picture. On the card is offered only with at least ${gb(MARGIN_MIB)} GB to spare.`;
    const title = fits
        ? `Fits, by estimate: about ${gb(headroomMib)} GB left on ${name} with the projector on it (model + context use ~${gb(modelMib)} of ${gb(total)} GB). ${how}`
        : (shortMib > 0
            ? `Needs about ${gb(shortMib)} GB more VRAM than this launch leaves free on ${name} (model + context use ~${gb(modelMib)} of ${gb(total)} GB). ${keep} ${how}`
            : `Too tight: only about ${gb(headroomMib)} GB would be left on ${name} with the projector on it (model + context use ~${gb(modelMib)} of ${gb(total)} GB), less than the ${gb(MARGIN_MIB)} GB margin. ${keep} ${how}`);
    return { ...base, fits, estimated: true, card, cardMib: total, modelMib, projectorMib, needMib, shortMib, headroomMib, reason: fits ? '' : (shortMib > 0 ? 'it does not fit' : 'it leaves less than the margin'), title };
}

module.exports = { llamaOnCard, estimateLlama, launchFlags, layerCards, OVERHEAD_BASE_MIB, PICTURE_MIB, MARGIN_MIB, KV_BYTES };
