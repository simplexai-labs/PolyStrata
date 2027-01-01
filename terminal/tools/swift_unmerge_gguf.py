"""terminal/tools/swift_unmerge_gguf.py - rewrite a Swift merged-layout qwen4exp GGUF into the unmerged
tensor names the strata engine's native path serves.

WHY.  Swift's Qwen4 (qwen4exp) files merge tensors the engine's native table knows only separately:

    blk.N.attn_qkv_gate.weight    [n_embd, conv_dim + d_inner]   -> blk.N.attn_qkv.weight [n_embd, conv_dim]
                                                                   blk.N.attn_gat.weight  [n_embd, d_inner]
    blk.N.ssm_beta_alpha.weight   [n_embd, 2 * v_heads]          -> blk.N.ssm_beta.weight  (beta is FIRST)
                                                                   blk.N.ssm_alpha.weight  (alpha is SECOND)
    blk.N.hc_attn_down_inject.weight [hc_dim, hc_lr + hc]        -> blk.N.hc_attn_down.weight (down is FIRST)
                                                                   blk.N.hc_attn_inject.weight
    blk.N.hc_ffn_down_inject.weight  (same)                      -> blk.N.hc_ffn_down.weight / hc_ffn_inject

The split conventions are strata-poly's (src/poly/qwen4.cpp: z_src = qkv_gate + conv_dim; "ssm_beta_alpha
stores beta FIRST"; load_gr merges down then inject), the engine that already runs Swift files.  The
engine's own layout table shape-checks every split, so a wrong order fails loudly, never silently.

THE DATA SECTIONS ARE COPIED BYTE FOR BYTE.  Only headers are rewritten: the split entries point INTO the
original tensor's span (ggml quantization blocks never straddle a row, so cutting at an ne1 boundary is a
byte slice and every quantized weight is bit-exact), and `split.tensors.count` is re-stamped with the same
scalar width so every shard still declares the set consistently (NativeDense::load requires that).

    python terminal/tools/swift_unmerge_gguf.py --gguf <shard 1> --out <dir>

`--out` gets every shard under its original name.  The tool refuses (before writing) on any geometry
mismatch or name collision, and verifies after writing: the headers re-parse, `split.tensors.count` is
consistent, every split span is byte-compared against the source, and each data section's SHA-256 must
match its source's.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_reader as G  # noqa: E402  (GGUF_MAGIC, GGUF_META, _META_FMT, GGML_TYPES, BLOCK_GEOMETRY)

CHUNK = 16 * 1024 * 1024
META_OFF = 24        # magic(4) + version(4) + n_tensors(8) + n_kv(8)


def read_str(buf, pos):
    (n,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return bytes(buf[pos:pos + n]).decode("utf-8"), pos + n


def read_value(buf, pos):
    """One metadata value: (python value, end position, (value span start, value span end))."""
    vtype_pos = pos
    (t,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    name, size = G.GGUF_META[t]
    start = pos
    if name == "string":
        v, pos = read_str(buf, pos)
        return v, pos, (start, pos)
    if name == "array":
        et, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        ename, esize = G.GGUF_META[et]
        if ename == "string":
            out = []
            for _ in range(count):
                v, pos = read_str(buf, pos)
                out.append(v)
            return out, pos, (start, pos)
        return None, pos + count * esize, (start, pos + count * esize)
    return (struct.unpack_from("<" + G._META_FMT[name], buf, pos)[0], pos + size, (start, pos + size))


def parse_header(path: pathlib.Path):
    """The raw header walk: metadata KVs with value spans, tensor entries with their raw spans."""
    with path.open("rb") as fh:
        head = fh.read(64 * 1024 * 1024)      # these files' headers are ~11 MB; grow if ever needed
    if len(head) < META_OFF:
        raise SystemExit(f"{path.name}: too short")
    mv = memoryview(head)
    (magic,) = struct.unpack_from("<I", mv, 0)
    if magic != G.GGUF_MAGIC:
        raise SystemExit(f"{path.name}: not a GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", mv, 4)
    if version != 3:
        raise SystemExit(f"{path.name}: GGUF v{version}, this tool handles v3")
    pos = META_OFF
    metadata, kvs = {}, []
    for _ in range(n_kv):
        key, pos = read_str(mv, pos)
        val, pos, span = read_value(mv, pos)
        metadata[key] = val
        kvs.append({"key": key, "span": span})
    meta_raw = bytes(mv[META_OFF:pos])
    entries = []
    for _ in range(n_tensors):
        start = pos
        name, pos = read_str(mv, pos)
        (n_dims,) = struct.unpack_from("<I", mv, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{n_dims}Q", mv, pos))
        pos += 8 * n_dims
        type_id, offset = struct.unpack_from("<IQ", mv, pos)
        pos += 12
        entries.append({"name": name, "n_dims": n_dims, "dims": dims, "type_id": type_id,
                        "offset": offset, "raw": bytes(mv[start:pos])})
    align = metadata.get("general.alignment", 32)
    data_start = (pos + align - 1) // align * align
    if data_start + 4096 > len(head):
        raise SystemExit(f"{path.name}: header larger than the 64 MiB read; raise the buffer")
    return {"version": version, "n_kv": n_kv, "meta_raw": meta_raw, "metadata": metadata, "kvs": kvs,
            "entries": entries, "data_start": data_start, "align": align}


def patch_meta(h: dict, key: str, new_value: int) -> bytes:
    """meta_raw with one scalar KV re-stamped at the same width (the value type is kept)."""
    raw = bytearray(h["meta_raw"])
    for kv in h["kvs"]:
        if kv["key"] != key:
            continue
        lo, hi = kv["span"]
        lo -= META_OFF
        hi -= META_OFF
        if not (0 <= lo < hi <= len(raw)) or hi - lo not in (1, 2, 4, 8):
            raise SystemExit(f"{key} is not a scalar; this tool only re-stamps scalars")
        raw[lo:hi] = (new_value & ((1 << (8 * (hi - lo))) - 1)).to_bytes(hi - lo, "little")
        return bytes(raw)
    raise SystemExit(f"metadata {key} not found in {h.get('path', 'the shard')}")


def row_bytes(type_name: str, ne0: int, ne1: int) -> int:
    geom = G.BLOCK_GEOMETRY.get(type_name)
    if geom is None:
        raise SystemExit(f"type {type_name} has no block geometry")
    block_elems, block_bytes = geom
    if (ne0 * ne1) % block_elems:
        raise SystemExit(f"ne0 {ne0} x ne1 {ne1} is not a multiple of {type_name}'s {block_elems}-element block")
    total = ne0 * ne1 // block_elems * block_bytes
    if ne1 <= 0 or total % ne1:
        raise SystemExit(f"{type_name} [{ne0}, {ne1}]: bytes do not split into rows")
    return total // ne1


def encode_entry(name: str, n_dims: int, dims, type_id: int, offset: int) -> bytes:
    out = struct.pack("<Q", len(name)) + name.encode("utf-8")
    out += struct.pack("<I", n_dims) + struct.pack(f"<{n_dims}Q", *dims)
    return out + struct.pack("<IQ", type_id, offset)


def write_shard(dst: pathlib.Path, h: dict, meta_raw: bytes, entries: list) -> int:
    """file header + metadata + entries + pad + the source's data section, verbatim.  Returns data_start."""
    header = struct.pack("<IIQQ", G.GGUF_MAGIC, h["version"], len(entries), h["n_kv"]) + meta_raw
    for e in entries:
        header += e["raw"]
    data_start = (len(header) + h["align"] - 1) // h["align"] * h["align"]
    with dst.open("wb") as fo:
        fo.write(header)
        fo.write(b"\0" * (data_start - len(header)))
        with (h["path"]).open("rb") as fi:
            fi.seek(h["data_start"])
            left = h["size"] - h["data_start"]
            while left:
                b = fi.read(min(CHUNK, left))
                if not b:
                    raise SystemExit("source ended early while copying data")
                fo.write(b)
                left -= len(b)
    return data_start


def sha256_of(path: pathlib.Path, start: int, end: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        fh.seek(start)
        left = end - start
        while left:
            b = fh.read(min(CHUNK, left))
            if not b:
                raise SystemExit(f"{path.name}: ended early while hashing")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="the model's shard 1 (Swift merged layout)")
    ap.add_argument("--out", required=True, help="directory for the rewritten shards")
    args = ap.parse_args()

    src = pathlib.Path(args.gguf).resolve()
    out_dir = pathlib.Path(args.out)
    h = parse_header(src)
    h["path"] = src
    h["size"] = src.stat().st_size
    md = h["metadata"]
    p = "qwen4exp."
    need = ["block_count", "nextn_predict_layers", "embedding_length", "ssm.state_size", "ssm.group_count",
            "ssm.time_step_rank", "ssm.inner_size", "hyper_connection.count", "hyper_connection.low_rank"]
    for k in need:
        if not isinstance(md.get(p + k), int):
            raise SystemExit(f"metadata {p + k} is missing or not a number")
    embd = md[p + "embedding_length"]
    d_inner = md[p + "ssm.inner_size"]
    conv_dim = 2 * md[p + "ssm.state_size"] * md[p + "ssm.group_count"] + d_inner
    v_heads = md[p + "ssm.time_step_rank"]
    hc, hc_lr = md[p + "hyper_connection.count"], md[p + "hyper_connection.low_rank"]
    n_mtp = md[p + "nextn_predict_layers"]
    n_layers = md[p + "block_count"] - n_mtp
    print(f"geometry: n_embd={embd} conv_dim={conv_dim} d_inner={d_inner} v_heads={v_heads} "
          f"hc={hc} hc_lr={hc_lr} trunk layers={n_layers} (+{n_mtp} MTP)")

    splits = {
        ".attn_qkv_gate.weight": ((".attn_qkv.weight", conv_dim), (".attn_gate.weight", d_inner)),
        ".ssm_beta_alpha.weight": ((".ssm_beta.weight", v_heads), (".ssm_alpha.weight", v_heads)),
        ".hc_attn_down_inject.weight": ((".hc_attn_down.weight", hc_lr), (".hc_attn_inject.weight", hc)),
        ".hc_ffn_down_inject.weight": ((".hc_ffn_down.weight", hc_lr), (".hc_ffn_inject.weight", hc)),
    }
    expectations = {".attn_qkv_gate.weight": (embd, conv_dim + d_inner),
                    ".ssm_beta_alpha.weight": (embd, 2 * v_heads),
                    ".hc_attn_down_inject.weight": (hc * embd, hc_lr + hc),
                    ".hc_ffn_down_inject.weight": (hc * embd, hc_lr + hc)}

    by_name = {e["name"] for e in h["entries"]}
    n_merged = 0
    new_entries = []
    for e in h["entries"]:
        hit = next((suf for suf in splits if e["name"].endswith(suf)), None)
        if hit is None:
            new_entries.append(e)
            continue
        n_merged += 1
        if e["n_dims"] != 2:
            raise SystemExit(f"{e['name']}: {e['n_dims']} dimensions, expected 2")
        ne0, ne1 = e["dims"]
        want0, want1 = expectations[hit]
        if (ne0, ne1) != (want0, want1):
            raise SystemExit(f"{e['name']}: shape [{ne0}, {ne1}] does not match the metadata's "
                             f"[{want0}, {want1}] - refusing to split")
        tname = G.GGML_TYPES.get(e["type_id"], f"type{e['type_id']}")
        rb = row_bytes(tname, ne0, ne1)
        at = e["offset"]
        for suf, width in splits[hit]:
            new_name = e["name"][: -len(hit)] + suf
            if new_name in by_name:
                raise SystemExit(f"{new_name} already exists in the source file - refusing")
            new_entries.append({"name": new_name, "n_dims": 2, "dims": [ne0, width], "type_id": e["type_id"],
                                "offset": at, "raw": encode_entry(new_name, 2, [ne0, width], e["type_id"], at),
                                "_span": (at, at + width * rb)})
            at += width * rb
        if at != e["offset"] + ne1 * rb:
            raise SystemExit(f"{e['name']}: the split spans do not fill the tensor")
    print(f"merged tensors split: {n_merged} -> {2 * n_merged} entries "
          f"({len(h['entries'])} -> {len(new_entries)} tensors)")

    # the other shards of the split model, copied with a re-stamped split.tensors.count
    others = []
    stem = src.name.replace("-00001-of-", "-?????-of-")
    for other in sorted(src.parent.glob(stem)):
        if other.resolve() == src:
            continue
        ho = parse_header(other)
        ho["path"] = other
        ho["size"] = other.stat().st_size
        others.append(ho)
    new_total = len(new_entries) + sum(len(ho["entries"]) for ho in others)
    print(f"split.tensors.count re-stamped: {md.get('split.tensors.count')} -> {new_total} "
          f"({len(others) + 1} shards)")

    out_dir.mkdir(parents=True, exist_ok=True)
    writes = [(out_dir / src.name, h, patch_meta(h, "split.tensors.count", new_total), new_entries, src)]
    for ho in others:
        writes.append((out_dir / ho["path"].name, ho, patch_meta(ho, "split.tensors.count", new_total),
                       ho["entries"], ho["path"]))
    for dst, hh, _, _, _ in writes:
        if dst.exists():
            raise SystemExit(f"{dst} already exists - remove it first")

    data_starts = {}
    for dst, hh, meta_raw, entries, orig in writes:
        ds = write_shard(dst, hh, meta_raw, entries)
        data_starts[dst.name] = ds
        print(f"wrote {dst.name}: {dst.stat().st_size:,} B (header {ds:,} B, data copied verbatim)")

    # ---- verify: re-parse, name checks, split consistency, split spans, data hashes
    new_names = set()
    for dst, hh, meta_raw, entries, orig in writes:
        v = parse_header(dst)
        if len(v["entries"]) != len(entries) or v["data_start"] != data_starts[dst.name]:
            raise SystemExit(f"{dst.name}: re-parse disagrees with what was written")
        if v["metadata"].get("split.tensors.count") != new_total:
            raise SystemExit(f"{dst.name}: split.tensors.count is {v['metadata'].get('split.tensors.count')}")
        for suf in splits:
            bad = [e["name"] for e in v["entries"] if e["name"].endswith(suf)]
            if bad:
                raise SystemExit(f"merged name survived the rewrite: {bad[0]}")
        new_names |= {e["name"] for e in v["entries"]}
        hs = sha256_of(orig, hh["data_start"], hh["size"])
        hd = sha256_of(dst, data_starts[dst.name], dst.stat().st_size)
        if hs != hd:
            raise SystemExit(f"{dst.name}: data section SHA-256 mismatch")
        print(f"verified {dst.name}: data byte-identical (SHA-256 {hs[:16]}...)")

    want_new = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_beta.weight", ".ssm_alpha.weight",
                ".hc_attn_down.weight", ".hc_attn_inject.weight", ".hc_ffn_down.weight", ".hc_ffn_inject.weight"}
    for suf in want_new:
        got = sum(1 for n in new_names if n.endswith(suf))
        if got == 0:
            raise SystemExit(f"no {suf} tensors in the output - the split did not take")
    print(f"unmerged name counts: " + ", ".join(
        f"{suf[1:]}={sum(1 for n in new_names if n.endswith(suf))}" for suf in sorted(want_new)))

    with src.open("rb") as fs:
        out1 = out_dir / src.name
        with out1.open("rb") as fd:
            n_span = 0
            for e in new_entries:
                if "_span" not in e:
                    continue
                lo, hi = e["_span"]
                fs.seek(h["data_start"] + lo)
                fd.seek(data_starts[src.name] + lo)
                left = hi - lo
                while left:
                    b = min(CHUNK, left)
                    if fs.read(b) != fd.read(b):
                        raise SystemExit(f"{e['name']}: split span bytes differ from the source")
                    left -= b
                n_span += 1
    print(f"split spans byte-compared against the source: {n_span}")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
