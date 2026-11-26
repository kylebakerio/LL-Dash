'use strict';
// --- GGUF HEADER READER (2026-11-13) ---
// Reads what a GGUF model file says about itself -- its metadata and its tensor table -- without reading the weights.
// The launcher's VRAM estimate for "projector on the card" (lib/projfit.js) needs a model's tensor sizes and its
// attention shape; nothing else in the dashboard reads GGUF.
//
//   readFile(file, { fs })  -> { file, version, kv, tensors: [{ name, dims, type, offset, bytes }], dataOffset, fileBytes }
//   readModel(file, { fs }) -> the same over every shard of a split model (`*-00001-of-0000N.gguf`: the tensors of all
//                              shards, the metadata of the first), plus `files` and `arch`
//
// Metadata values are kept as read, except arrays: an array of numbers is kept when it has at most ARRAY_KEEP elements
// (per-layer head counts and the like), anything longer, and any array of strings (the tokenizer's 250k tokens), is
// kept as { length } only. A tensor's `bytes` is the distance to the next tensor's offset (the last one: to the end of
// the file), so a quantization type this file does not know is still sized right; the alignment padding counts with it.
//
// Reads go through a 4 MiB window (a 27B model's header is ~11 MB of tokenizer). Results are cached per file by path,
// size and mtime, so a launcher preview that repeats does not read the header again. Every file-system call can be
// injected (opts.fs) for tests; test/projfit.test.js writes small GGUF files and reads them back.

const realFs = require('fs');
const path = require('path');

const MAGIC = 0x46554747;            // "GGUF", little-endian
const ARRAY_KEEP = 65536;
const MAX_HEADER = 512 * 1024 * 1024; // a header past this is not a model header
const WINDOW = 4 * 1024 * 1024;
const TYPE = { U8: 0, I8: 1, U16: 2, I16: 3, U32: 4, I32: 5, F32: 6, BOOL: 7, STR: 8, ARR: 9, U64: 10, I64: 11, F64: 12 };
const SCALAR_BYTES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

function createCursor(fsx, fd, fileBytes) {
    let buf = Buffer.alloc(0), start = 0, pos = 0;
    function need(n) {
        if (pos + n > fileBytes) throw new Error('truncated GGUF header');
        if (pos + n > MAX_HEADER) throw new Error('GGUF header too large');
        if (pos >= start && pos + n <= start + buf.length) return pos - start;
        const len = Math.min(Math.max(WINDOW, n), fileBytes - pos);
        const b = Buffer.alloc(len);
        let got = 0;
        while (got < len) {
            const r = fsx.readSync(fd, b, got, len - got, pos + got);
            if (!r) break;
            got += r;
        }
        if (got < n) throw new Error('truncated GGUF header');
        buf = b.subarray(0, got); start = pos;
        return 0;
    }
    const big = (v) => { if (v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('GGUF value out of range'); return Number(v); };
    const c = {
        get pos() { return pos; },
        skip(n) { if (pos + n > fileBytes) throw new Error('truncated GGUF header'); pos += n; },
        u8() { const o = need(1); pos += 1; return buf.readUInt8(o); },
        i8() { const o = need(1); pos += 1; return buf.readInt8(o); },
        u16() { const o = need(2); pos += 2; return buf.readUInt16LE(o); },
        i16() { const o = need(2); pos += 2; return buf.readInt16LE(o); },
        u32() { const o = need(4); pos += 4; return buf.readUInt32LE(o); },
        i32() { const o = need(4); pos += 4; return buf.readInt32LE(o); },
        f32() { const o = need(4); pos += 4; return buf.readFloatLE(o); },
        u64() { const o = need(8); pos += 8; return big(buf.readBigUInt64LE(o)); },
        i64() { const o = need(8); pos += 8; return Number(buf.readBigInt64LE(o)); },
        f64() { const o = need(8); pos += 8; return buf.readDoubleLE(o); },
        str() { const n = c.u64(); const o = need(n); pos += n; return buf.toString('utf8', o, o + n); },
        skipStr() { c.skip(c.u64()); },
    };
    return c;
}

function readScalar(c, t) {
    switch (t) {
        case TYPE.U8: return c.u8();
        case TYPE.I8: return c.i8();
        case TYPE.U16: return c.u16();
        case TYPE.I16: return c.i16();
        case TYPE.U32: return c.u32();
        case TYPE.I32: return c.i32();
        case TYPE.F32: return c.f32();
        case TYPE.BOOL: return c.u8() !== 0;
        case TYPE.STR: return c.str();
        case TYPE.U64: return c.u64();
        case TYPE.I64: return c.i64();
        case TYPE.F64: return c.f64();
        default: throw new Error(`unknown GGUF value type ${t}`);
    }
}

function readValue(c, t) {
    if (t !== TYPE.ARR) return readScalar(c, t);
    const et = c.u32();
    const n = c.u64();
    if (et === TYPE.STR) { for (let i = 0; i < n; i++) c.skipStr(); return { length: n }; }
    if (et === TYPE.ARR) throw new Error('nested GGUF arrays are not supported');
    const size = SCALAR_BYTES[et];
    if (!size) throw new Error(`unknown GGUF array type ${et}`);
    if (n > ARRAY_KEEP) { c.skip(n * size); return { length: n }; }
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = readScalar(c, et);
    return out;
}

function parse(fsx, file) {
    const fd = fsx.openSync(file, 'r');
    try {
        const fileBytes = fsx.fstatSync(fd).size;
        const c = createCursor(fsx, fd, fileBytes);
        if (c.u32() !== MAGIC) throw new Error(`${path.basename(file)} is not a GGUF file`);
        const version = c.u32();
        if (version < 2 || version > 3) throw new Error(`GGUF version ${version} is not supported`);
        const nTensors = c.u64();
        const nKv = c.u64();
        if (nTensors > 1e6 || nKv > 1e6) throw new Error('GGUF header counts out of range');
        const kv = {};
        for (let i = 0; i < nKv; i++) {
            const key = c.str();
            kv[key] = readValue(c, c.u32());
        }
        const tensors = [];
        for (let i = 0; i < nTensors; i++) {
            const name = c.str();
            const nd = c.u32();
            if (nd > 8) throw new Error(`tensor ${name} has ${nd} dimensions`);
            const dims = [];
            for (let d = 0; d < nd; d++) dims.push(c.u64());
            const type = c.u32();
            const offset = c.u64();
            tensors.push({ name, dims, type, offset, bytes: 0 });
        }
        const align = Number(kv['general.alignment']) > 0 ? Number(kv['general.alignment']) : 32;
        const dataOffset = Math.ceil(c.pos / align) * align;
        const byOffset = [...tensors].sort((a, b) => a.offset - b.offset);
        for (let i = 0; i < byOffset.length; i++) {
            const end = i + 1 < byOffset.length ? byOffset[i + 1].offset : fileBytes - dataOffset;
            byOffset[i].bytes = Math.max(0, end - byOffset[i].offset);
        }
        return { file, version, kv, tensors, dataOffset, fileBytes };
    } finally {
        fsx.closeSync(fd);
    }
}

const cache = new Map();
const CACHE_MAX = 32;

/** One GGUF file's header. Cached by path + size + mtime (only with the real fs). */
function readFile(file, opts = {}) {
    const fsx = opts.fs || realFs;
    let key = null;
    if (fsx === realFs) {
        const st = realFs.statSync(file);
        key = `${file}:${st.size}:${st.mtimeMs}`;
        if (cache.has(key)) return cache.get(key);
    }
    const out = parse(fsx, file);
    if (key) {
        if (cache.size >= CACHE_MAX) cache.delete(cache.keys().next().value);
        cache.set(key, out);
    }
    return out;
}

/** The shard files of a model given its first (or only) file: `x-00001-of-00003.gguf` -> all three; else [file]. */
function shardFiles(file) {
    const m = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/i.exec(String(file));
    if (!m) return [file];
    const n = Number(m[3]);
    if (!(n >= 1 && n <= 999)) return [file];
    return Array.from({ length: n }, (_, i) => `${m[1]}-${String(i + 1).padStart(5, '0')}-of-${m[3]}.gguf`);
}

/** A whole model: every shard's tensors, the first shard's metadata. Throws when a shard is missing or unreadable. */
function readModel(file, opts = {}) {
    const files = shardFiles(file);
    const parts = files.map((f) => readFile(f, opts));
    const first = parts[0];
    const declared = Number(first.kv['split.count']);
    if (declared > 1 && declared !== files.length) throw new Error(`${path.basename(file)} says it is split in ${declared} files; its name says ${files.length}`);
    return {
        files, arch: String(first.kv['general.architecture'] || ''), kv: first.kv,
        tensors: parts.flatMap((p) => p.tensors), fileBytes: parts.reduce((s, p) => s + p.fileBytes, 0),
    };
}

module.exports = { readFile, readModel, shardFiles, TYPE, MAGIC };
