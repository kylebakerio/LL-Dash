// "Projector on the card": greyed out when it does not fit (2026-11-13, Kyle: "grey out the 'projector on the card'
// image option when it doesn't fit, with a tooltip on hover explaining why").
//   - lib/gguf.js reads a model's header and tensor table (small GGUF files written here, split shards too);
//   - lib/projfit.js estimates the launch's VRAM on the projector's card and decides fits / does not fit / no estimate,
//     with the tooltip text. The measured case (Qwen3.8-27B UD-Q4_K_XL, 128k, KV q8_0, MTP, one 24,560 MiB card: the
//     projector on the card ran out of memory at the first picture) must come out "does not fit";
//   - ui/shared/launchimages.js: the "in system RAM" box is greyed out (ticked) unless the answer says it fits; Strata's
//     is always greyed out (its GPU picture reader is untested on RDNA3);
//   - lib/images.js: Strata's answer carries that; the vision copy still uses the CPU reader;
//   - server4.js: the estimate rides on the preview's `images` answer and never touches the command.
// Every file is a temp fixture. Nothing starts.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const gguf = require('../lib/gguf');
const projfit = require('../lib/projfit');
const images = require('../lib/images');
const LI = require('../ui/shared/launchimages');

const MIB = 1048576;
const server = fs.readFileSync(path.join(__dirname, '..', 'server4.js'), 'utf8');
function sliceFn(src, name) {
    let start = src.indexOf(`\nfunction ${name}(`);
    if (start < 0) start = src.indexOf(`\nasync function ${name}(`);
    assert.ok(start >= 0, `the file has function ${name}`);
    let i = src.indexOf('{', src.indexOf(')', start)), depth = 0;
    for (; i < src.length; i++) { if (src[i] === '{') depth++; else if (src[i] === '}' && --depth === 0) break; }
    return src.slice(start + 1, i + 1);
}

// ---------------------------------------------------------------- a GGUF writer (just enough for the reader)
const T = gguf.TYPE;
function encValue(type, v) {
    const b = [];
    const u32 = (n) => { const x = Buffer.alloc(4); x.writeUInt32LE(n); b.push(x); };
    const u64 = (n) => { const x = Buffer.alloc(8); x.writeBigUInt64LE(BigInt(n)); b.push(x); };
    const str = (s) => { const x = Buffer.from(s, 'utf8'); u64(x.length); b.push(x); };
    const scalar = (t, x) => {
        if (t === T.U32) u32(x);
        else if (t === T.I32) { const y = Buffer.alloc(4); y.writeInt32LE(x); b.push(y); }
        else if (t === T.F32) { const y = Buffer.alloc(4); y.writeFloatLE(x); b.push(y); }
        else if (t === T.U64) u64(x);
        else if (t === T.BOOL) b.push(Buffer.from([x ? 1 : 0]));
        else if (t === T.STR) str(x);
        else if (t === T.U8) b.push(Buffer.from([x]));
        else throw new Error(`test writer: type ${t}`);
    };
    if (type === T.ARR) { u32(v.type); u64(v.items.length); for (const x of v.items) scalar(v.type, x); } else scalar(type, v);
    return Buffer.concat(b);
}
/** kv: [[key, type, value]], tensors: [{ name, dims, type, bytes }] -> a GGUF v3 file's bytes (data zero-filled). */
function ggufBytes(kv, tensors, align = 32) {
    const parts = [];
    const u32 = (n) => { const x = Buffer.alloc(4); x.writeUInt32LE(n); parts.push(x); };
    const u64 = (n) => { const x = Buffer.alloc(8); x.writeBigUInt64LE(BigInt(n)); parts.push(x); };
    const str = (s) => { const x = Buffer.from(s, 'utf8'); u64(x.length); parts.push(x); };
    u32(gguf.MAGIC); u32(3); u64(tensors.length); u64(kv.length);
    for (const [k, t, v] of kv) { str(k); u32(t); parts.push(encValue(t, v)); }
    let off = 0;
    for (const t of tensors) {
        str(t.name); u32(t.dims.length); for (const d of t.dims) u64(d); u32(t.type || 0); u64(off);
        off += Math.ceil(t.bytes / align) * align;
    }
    let head = Buffer.concat(parts);
    const pad = (Math.ceil(head.length / align) * align) - head.length;
    return Buffer.concat([head, Buffer.alloc(pad), Buffer.alloc(off)]);
}

test('gguf.readFile: metadata (scalars, short number arrays, string arrays as a length) and tensor sizes from offsets', (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'projfit-gguf-'));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const file = path.join(dir, 'tiny.gguf');
    fs.writeFileSync(file, ggufBytes([
        ['general.architecture', T.STR, 'qwen35'],
        ['qwen35.block_count', T.U32, 2],
        ['qwen35.attention.head_count_kv', T.ARR, { type: T.I32, items: [0, 4] }],
        ['qwen35.rope.freq_base', T.F32, 1e7],
        ['tokenizer.ggml.tokens', T.ARR, { type: T.STR, items: ['a', 'bb', 'ccc'] }],
        ['general.flag', T.BOOL, true],
    ], [
        { name: 'token_embd.weight', dims: [8, 3], bytes: 96 },
        { name: 'blk.0.ssm_conv1d.weight', dims: [4, 16], bytes: 256 },
        { name: 'blk.1.attn_k.weight', dims: [8, 8], bytes: 70 },   // padded to 96 in the file
        { name: 'output.weight', dims: [8, 3], bytes: 64 },
    ]));
    const h = gguf.readFile(file);
    assert.equal(h.version, 3);
    assert.equal(h.kv['general.architecture'], 'qwen35');
    assert.equal(h.kv['qwen35.block_count'], 2);
    assert.deepEqual(h.kv['qwen35.attention.head_count_kv'], [0, 4]);
    assert.ok(Math.abs(h.kv['qwen35.rope.freq_base'] - 1e7) < 1);
    assert.deepEqual(h.kv['tokenizer.ggml.tokens'], { length: 3 }, 'a string array keeps its length only');
    assert.equal(h.kv['general.flag'], true);
    assert.deepEqual(h.tensors.map((x) => [x.name, x.bytes]), [['token_embd.weight', 96], ['blk.0.ssm_conv1d.weight', 256], ['blk.1.attn_k.weight', 96], ['output.weight', 64]]);
    assert.deepEqual(h.tensors[1].dims, [4, 16]);
    assert.equal(gguf.readFile(file), h, 'cached by path, size and mtime');
    fs.writeFileSync(path.join(dir, 'bad.gguf'), 'not a model');
    assert.throws(() => gguf.readFile(path.join(dir, 'bad.gguf')), /not a GGUF file|truncated/);
});

test('gguf.readModel: a split model is every shard\'s tensors; a missing shard is an error', (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'projfit-split-'));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const meta = [['general.architecture', T.STR, 'llama'], ['split.count', T.U32, 2]];
    fs.writeFileSync(path.join(dir, 'm-00001-of-00002.gguf'), ggufBytes(meta, [{ name: 'token_embd.weight', dims: [4, 4], bytes: 64 }]));
    fs.writeFileSync(path.join(dir, 'm-00002-of-00002.gguf'), ggufBytes([['split.count', T.U32, 2]], [{ name: 'blk.0.attn_k.weight', dims: [4, 4], bytes: 32 }]));
    assert.deepEqual(gguf.shardFiles('/x/m-00001-of-00003.gguf'), ['/x/m-00001-of-00003.gguf', '/x/m-00002-of-00003.gguf', '/x/m-00003-of-00003.gguf']);
    assert.deepEqual(gguf.shardFiles('/x/m.gguf'), ['/x/m.gguf']);
    const m = gguf.readModel(path.join(dir, 'm-00001-of-00002.gguf'));
    assert.equal(m.arch, 'llama');
    assert.deepEqual(m.tensors.map((x) => x.name), ['token_embd.weight', 'blk.0.attn_k.weight']);
    fs.rmSync(path.join(dir, 'm-00002-of-00002.gguf'));
    assert.throws(() => gguf.readModel(path.join(dir, 'm-00001-of-00002.gguf')));
});

// ---------------------------------------------------------------- the measured model, as a header
// Qwen3.8-27B UD-Q4_K_XL's shape (its GGUF header): 65 blocks (the last is the MTP/nextn layer), full attention every
// 4th block and in block 64, gated delta-net (ssm_*) in the rest; 4 KV heads of 256; vocab 248,320. Tensor sizes: the
// GPU part sums to the file's 16,053.2 MiB, token_embd 682.0 MiB.
function q27({ gpuMib = 16053.22, embdMib = 682.03, outMib = 994.6 } = {}) {
    const nLayer = 65;
    const tensors = [{ name: 'token_embd.weight', dims: [5120, 248320], bytes: Math.round(embdMib * MIB) }, { name: 'output.weight', dims: [5120, 248320], bytes: Math.round(outMib * MIB) }];
    const per = Math.round(((gpuMib - outMib) * MIB) / nLayer);
    for (let i = 0; i < nLayer; i++) {
        const attn = i % 4 === 3 || i === 64;
        if (attn) tensors.push({ name: `blk.${i}.attn_k.weight`, dims: [5120, 1024], bytes: per });
        else {
            tensors.push({ name: `blk.${i}.attn_qkv.weight`, dims: [5120, 10240], bytes: per - 4 * 10240 * 4 });
            tensors.push({ name: `blk.${i}.ssm_conv1d.weight`, dims: [4, 10240], bytes: 4 * 10240 * 4 });
        }
    }
    return {
        arch: 'qwen35', tensors,
        kv: { 'general.architecture': 'qwen35', 'qwen35.block_count': nLayer, 'qwen35.context_length': 262144, 'qwen35.embedding_length': 5120,
            'qwen35.attention.head_count': 24, 'qwen35.attention.head_count_kv': 4, 'qwen35.attention.key_length': 256, 'qwen35.attention.value_length': 256,
            'qwen35.nextn_predict_layers': 1, 'qwen35.ssm.conv_kernel': 4, 'qwen35.ssm.state_size': 128, 'qwen35.ssm.inner_size': 6144,
            'tokenizer.ggml.tokens': { length: 248320 } },
    };
}
const MODEL = '/models/Qwen3.8-27B-UD-Q4_K_XL.gguf';
// the launcher's 27B bench command (buildLlamaArgs), with Images on and the projector on the card
const BENCH = ['-m', MODEL, '-c', '131072', '-ngl', '999', '--host', '127.0.0.1', '--port', '8080', '--metrics', '-fa', 'on',
    '--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0', '--spec-type', 'draft-mtp,ngram-mod', '--spec-draft-n-max', '2', '-np', '1',
    '--spec-draft-device', 'ROCm0', '-dev', 'ROCm0', '--jinja', '--mmproj', '/p/mmproj-F16.gguf', '-lm', 'none'];
const PROJECTOR = 927607488;   // mmproj-F16.gguf
const XTX = 24560;             // MiB, as --list-devices reports the card
const set = (args, flag, value) => { const a = [...args]; const i = a.indexOf(flag); if (value === undefined) a.splice(i, 2); else a[i + 1] = value; return a; };
const onCard = (args, extra = {}) => projfit.llamaOnCard({ args, projectorBytes: PROJECTOR, cardMib: (id) => (/^ROCm[01]$/.test(id) ? XTX : null), cardLabel: (id) => `RX 7900 XTX #${Number(id.slice(-1)) + 1}`, readModel: () => q27(), ...extra });

test('projfit: the measured launch (27B UD-Q4_K_XL, 128k, KV q8_0, MTP, one 24,560 MiB card) does NOT fit -- greyed out, with how much is missing', () => {
    const est = projfit.estimateLlama(BENCH, q27());
    assert.equal(est.ok, true);
    const [c] = est.cards;
    assert.equal(c.id, 'ROCm0');
    assert.deepEqual([c.parts.weights, c.parts.kv, c.parts.state], [16053, 4896, 150], 'weights without token_embd; KV of 17 attention layers + the MTP layer again; 48 delta-net states');
    // the working peak measured for this launch: 22,713 MiB after load, 23,831 with pictures in system RAM, 23,855-23,865 in long runs
    assert.ok(c.mib >= 23831 && c.mib <= 24000, `estimate ${c.mib} MiB sits at the measured working peak`);
    const r = onCard(BENCH);
    assert.deepEqual([r.fits, r.estimated, r.card, r.cardMib, r.projectorMib], [false, true, 'ROCm0', XTX, 885]);
    assert.ok(r.needMib > 24521, 'needs more than the 24,521 MiB the card reached before it ran out');
    assert.ok(r.shortMib >= 600 && r.shortMib <= 800, `short by ${r.shortMib} MiB`);
    assert.match(r.title, /^Needs about 0\.7 GB more VRAM than this launch leaves free on RX 7900 XTX #1 \(ROCm0\) \(model \+ context use ~23\.3 of 24\.0 GB\)\. Keep the projector in system RAM\./);
    assert.match(r.title, /Estimate/);
    assert.match(r.title, /at least 1\.0 GB to spare/);
    // the 229k KV q4_0 one-card launch does not fit either
    assert.equal(onCard(set(set(set(BENCH, '-c', '229376'), '--cache-type-k', 'q4_0'), '--cache-type-v', 'q4_0')).fits, false);
});

test('projfit: fits with room -> offered, the tooltip gives the headroom; too tight for the margin -> greyed out', () => {
    const small = set(BENCH, '-c', '32768');
    const r = onCard(small);
    assert.deepEqual([r.fits, r.estimated], [true, true]);
    assert.ok(r.headroomMib >= projfit.MARGIN_MIB);
    assert.match(r.title, /^Fits, by estimate: about \d+\.\d GB left on RX 7900 XTX #1 \(ROCm0\) with the projector on it \(model \+ context use ~\d+\.\d of 24\.0 GB\)\./);
    // a context where the projector fits but leaves less than the margin
    let tight = null;
    for (let ctx = 32768; ctx <= 131072; ctx += 4096) {
        const x = onCard(set(BENCH, '-c', String(ctx)));
        if (!x.fits && x.shortMib === 0) { tight = x; break; }
    }
    assert.ok(tight, 'some context is inside the margin');
    assert.ok(tight.headroomMib >= 0 && tight.headroomMib < projfit.MARGIN_MIB);
    assert.match(tight.title, /^Too tight: only about \d\.\d GB would be left .* less than the 1\.0 GB margin\. Keep the projector in system RAM\./);
    // a bigger card fits the measured launch
    assert.equal(onCard(BENCH, { cardMib: () => 32768 }).fits, true);
});

test('projfit: a layer split puts the projector\'s card at its own layers; every card pays the full buffers', () => {
    // llama.cpp: layer i -> the first card whose cumulative share passes i / min(ngl, n_layer + 1); the output on the last
    const lc = projfit.layerCards(65, [50, 50], 66);
    assert.equal(lc.layers.filter((x) => x === 0).length, 33);
    assert.equal(lc.output, 1);
    const split = set(set(set(set(BENCH, '-c', '262144'), '--cache-type-k', 'f16'), '--cache-type-v', 'f16'), '-dev', 'ROCm0,ROCm1');
    split.push('-ts', '50,50', '--split-mode', 'layer');
    const est = projfit.estimateLlama(split, q27());
    assert.equal(est.cards.length, 2);
    assert.equal(est.cards[0].parts.overhead, est.cards[1].parts.overhead, 'the buffers are not shared out');
    assert.equal(est.cards[0].parts.kv, 8 * 1024, '8 attention layers of 262,144 x 4 heads x 256 x f16 x (K + V) on the first card');
    const r = onCard(split);
    assert.deepEqual([r.card, r.fits], ['ROCm0', true]);
    assert.equal(r.modelMib, est.cards[0].mib);
});

test('projfit: anything the estimate does not cover is "no estimate" -> greyed out, and the tooltip says why', () => {
    const cases = [
        [[...BENCH, '-ot', 'blk\\.1\\.ffn_up_exps=CPU'], /a tensor placement rule \(-ot\)/],
        [[...BENCH, '--n-cpu-moe', '37'], /experts in system RAM \(--n-cpu-moe\)/],
        [[...BENCH, '-cmoe'], /experts in system RAM \(--cpu-moe\)/],
        [[...BENCH, '--mmproj-device', 'ROCm1'], /its own projector device/],
        [[...BENCH, '--moe-cache-mib', '1800'], /an expert cache/],
        [[...BENCH, '-md', '/m/draft.gguf'], /a separate draft model/],
        [[...set(BENCH, '-dev', 'ROCm0,ROCm1'), '-ts', '50,50', '--split-mode', 'tensor'], /the tensor split mode is not modelled/],
        [[...set(BENCH, '-dev', 'ROCm0,ROCm1'), '--split-mode', 'row', '-ts', '1,1'], /the row split mode is not modelled/],
        [set(BENCH, '-dev', 'ROCm0,ROCm1'), /no -ts shares/],
        [set(BENCH, '-dev'), /names no device/],
        [set(BENCH, '-ngl', '40'), /not every layer is on the GPU/],
        [set(BENCH, '--cache-type-k', 'q6_k'), /KV cache type q6_k/],
        [set(BENCH, '-fa', 'off'), /flash attention is off/],
        [[...BENCH, '-ub', '2048'], /micro-batch \(-ub 2048\)/],
    ];
    for (const [args, why] of cases) {
        const r = onCard(args);
        assert.deepEqual([r.fits, r.estimated], [false, false], args.join(' '));
        assert.match(r.reason, why);
        assert.match(r.title, /^On the card is not offered: no VRAM estimate for this launch, because .*\. Keep the projector in system RAM\.$/);
    }
    assert.match(onCard(BENCH, { cardMib: () => null }).title, /the size of ROCm0 is unknown/);
    assert.match(onCard(BENCH, { readModel: () => { throw new Error('ENOENT'); } }).title, /the model file could not be read \(ENOENT\)/);
    assert.match(onCard(BENCH, { projectorBytes: null }).title, /the projector's size is unknown/);
    const mla = q27(); mla.kv['qwen35.attention.kv_lora_rank'] = 512;
    assert.match(onCard(BENCH, { readModel: () => mla }).reason, /compressed KV/);
});

test('projfit.launchFlags: the last value wins, --flag=value works, the projector flags are not read', () => {
    const f = projfit.launchFlags(['-c', '4096', '--ctx-size=8192', '-dev', 'ROCm1', '--mmproj', '/p/x.gguf', '--no-mmproj-offload', '-c', '16384']);
    assert.deepEqual([f.ctx, f.dev, f.notModelled], ['16384', 'ROCm1', []]);
    // the same launch with the projector in system RAM or on the card gets the same estimate
    const ram = onCard([...BENCH, '--no-mmproj-offload']);
    assert.deepEqual([ram.modelMib, ram.fits], [onCard(BENCH).modelMib, false]);
});

// ---------------------------------------------------------------- the row
test('LaunchImages.rowState: the "in system RAM" box is greyed out (ticked) unless the answer says the card fits; the tooltip is the answer\'s', () => {
    const llama = { engine: 'llama-server', supported: true, available: true, projector: '/p/mmproj-F16.gguf', bytes: PROJECTOR, cost: 'C' };
    const no = onCard(BENCH);
    const greyed = LI.rowState({ ...llama, onCard: no }, { wanted: true, ram: true });
    assert.deepEqual([greyed.ramVisible, greyed.ramEnabled, greyed.ramChecked, greyed.ramForced, greyed.ramLabel], [true, false, true, false, 'projector in system RAM']);
    assert.equal(greyed.ramTitle, no.title);
    assert.match(greyed.ramTitle, /Needs about 0\.7 GB more VRAM/);
    // it was unticked (another launch fitted), and this one does not fit: ticked again, and the page previews again
    const forced = LI.rowState({ ...llama, onCard: no }, { wanted: true, ram: false });
    assert.deepEqual([forced.ramEnabled, forced.ramChecked, forced.ramForced], [false, true, true]);
    assert.equal(forced.detail, 'mmproj-F16.gguf (0.93 GB) · projector in system RAM');
    // fits: the box can be unticked; unticked, the row says the card
    const yes = onCard(set(BENCH, '-c', '32768'));
    const free = LI.rowState({ ...llama, onCard: yes }, { wanted: true, ram: false });
    assert.deepEqual([free.ramEnabled, free.ramChecked, free.ramForced], [true, false, false]);
    assert.match(free.ramTitle, /^Fits, by estimate: about/);
    assert.equal(free.detail, 'mmproj-F16.gguf (0.93 GB) · projector on the card: about 0.93 GB of VRAM');
    // no estimate, and an answer without onCard: greyed out, with the reason
    const none = LI.rowState({ ...llama, onCard: onCard([...BENCH, '-cmoe']) }, { wanted: true });
    assert.deepEqual([none.ramEnabled, none.ramChecked], [false, true]);
    assert.match(none.ramTitle, /no VRAM estimate for this launch, because it has experts in system RAM/);
    const old = LI.rowState(llama, { wanted: true });
    assert.equal(old.ramEnabled, false);
    assert.match(old.ramTitle, /no VRAM estimate/);
    // the switch off: the box is hidden and nothing is forced
    assert.deepEqual([LI.rowState({ ...llama, onCard: no }, { wanted: false, ram: false }).ramVisible, LI.rowState({ ...llama, onCard: no }, { wanted: false, ram: false }).ramForced], [false, false]);
});

// ---------------------------------------------------------------- Strata
function strataInstall(t, { gpuReader = false } = {}) {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'projfit-strata-'));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));
    const put = (p, text = 'x') => { fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, text); return p; };
    const dir = path.join(root, 'Strata-9.9.9');
    put(path.join(dir, 'serve', 'server.py'), 'class Vision:\n');
    const exe = put(path.join(dir, 'engine', 'strata'), 'strata --vision');
    put(path.join(dir, 'engine', 'strata-vision'));
    if (gpuReader) put(path.join(dir, 'engine', 'strata-vision-hip'));
    const native = put(path.join(root, 'models', 'IQ3_XXS', 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'));
    put(path.join(path.dirname(native), 'mmproj-Qwen3.8-Flash-Next-BF16.gguf'), 'p'.repeat(100));
    const cfg = { exe, cwd: dir, args: ['--native', native, '--max-context', '131072'], gpu: 0 };
    return { cfg, basePath: path.join(dir, 'strata-iq3_xxs.json') };
}

test('Strata: on the card is never offered; the tooltip says its GPU picture reader is untested on RDNA3; the copy keeps the CPU reader', (t) => {
    const a = strataInstall(t);
    const info = images.strataSupport(a.cfg, { basePath: a.basePath });
    assert.equal(info.available, true);
    assert.deepEqual([info.onCard.fits, info.onCard.estimated, info.gpuReader.built], [false, false, false]);
    assert.match(info.onCard.title, /untested on RDNA3/);
    assert.match(info.onCard.title, /about 1\.4 GiB of VRAM/);
    assert.match(info.onCard.title, /this install does not have it built/);
    const built = images.strataSupport(strataInstall(t, { gpuReader: true }).cfg, {});
    assert.equal(built.gpuReader.built, true);
    assert.equal(built.onCard.fits, false, 'built or not, the card is not offered');
    assert.match(built.onCard.title, /has it built, but the launcher does not use it/);
    const row = LI.rowState(info, { wanted: true, ram: false });
    assert.deepEqual([row.ramVisible, row.ramEnabled, row.ramChecked, row.ramLabel], [true, false, true, 'picture reader in system RAM']);
    assert.equal(row.ramTitle, info.onCard.title);
    assert.match(row.ramHelp, /CPU picture reader/);
    assert.equal(images.withStrataVision(a.cfg, info).vision.gpu, false);
    // a Strata answer without onCard (an older server) is still greyed out, with the RDNA3 reason
    const { onCard: _drop, ...older } = info;
    assert.match(LI.rowState(older, { wanted: true }).ramTitle, /untested on RDNA3/);
});

// ---------------------------------------------------------------- server4.js
test('server4.js: the estimate rides on the preview\'s images answer (llama-server only) and never touches the command', () => {
    const fn = sliceFn(server, 'withOnCard');
    const calls = [];
    const S = {
        projfitModel: { llamaOnCard: (o) => { calls.push(o); return { fits: false, estimated: true, title: 'T' }; } },
        cachedDetected: () => [{ id: 'ROCm0', totalMib: XTX, freeMib: 34 }],
        currentTopology: () => ({ cards: [] }), topologyModel: { cardOfId: () => ({ label: 'RX 7900 XTX #1' }) },
    };
    const withOnCard = new Function('S', `with (S) { return (function () { ${fn}; return withOnCard; })(); }`)(S);
    const llama = { engine: 'llama-server', available: true, bytes: PROJECTOR };
    const out = withOnCard(llama, '/b/llama-server', BENCH);
    assert.deepEqual(out.onCard, { fits: false, estimated: true, title: 'T' });
    assert.equal(llama.onCard, undefined, 'the input is not changed');
    assert.equal(calls[0].cardMib('ROCm0'), XTX, 'the card\'s total, not its free memory');
    assert.equal(calls[0].cardMib('ROCm1'), null);
    assert.equal(calls[0].cardLabel('ROCm0'), 'RX 7900 XTX #1');
    assert.equal(calls[0].args, BENCH);
    for (const x of [null, { engine: 'strata', available: true }, { engine: 'llama-server', available: false }]) assert.equal(withOnCard(x, '/b/llama-server', BENCH), x);
    S.projfitModel.llamaOnCard = () => { throw new Error('boom'); };
    const failed = withOnCard(llama, '/b/llama-server', BENCH);
    assert.deepEqual([failed.onCard.fits, failed.onCard.estimated], [false, false]);
    assert.match(failed.onCard.title, /the VRAM estimate failed \(boom\)/);
    // wired into /api/preview-command after the command is resolved; the command builders do not know about it
    assert.match(server, /resolveLaunchCommand\(cfg \|\| pathsModel\.expandProfile\(body, pathCtx\)\);\s*\/\/[^\n]*\n\s*images = withOnCard\(images, command, args\);/);
    for (const name of ['buildLlamaArgs', 'resolveLaunchCommand', 'launchImages']) assert.doesNotMatch(sliceFn(server, name), /projfit|onCard/, name);
});

test('index.html / script.js: the box starts ticked and disabled; the row greys it out with the tooltip on the whole label', () => {
    const html = fs.readFileSync(path.join(__dirname, '..', 'index.html'), 'utf8');
    const script = fs.readFileSync(path.join(__dirname, '..', 'script.js'), 'utf8');
    assert.match(html, /<input type="checkbox" id="mmproj-offload-toggle" checked disabled /);
    assert.match(html, /<label id="images-ram-row"[^>]*>\s*<input[^>]*id="mmproj-offload-toggle"[^>]*>\s*<span id="images-ram-label">projector in system RAM<\/span> <span id="images-ram-help"/);
    const render = sliceFn(script, 'renderImagesRow');
    assert.match(render, /ram\.disabled = !st\.ramEnabled/);
    assert.match(render, /ramRow\.title = st\.ramTitle/);
    assert.match(render, /ram\.title = st\.ramTitle/);
    assert.match(render, /st\.ramForced\) \{ ram\.checked = true; refreshCommandPreview\(\); \}/);
    assert.match(sliceFn(script, 'setImagesOff'), /ram\.checked = true/);
});
