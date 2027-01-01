#!/usr/bin/env python3
"""Synchronize and fail-closed verify polystrata.g0-attestation/v1 sidecars against release archives.

Prevents G0 attestation drift after post-build repacking or macOS signing re-uploads by:
  1. Updating `asset.sha256`, `asset.size_bytes`, and `generated_at` in place (`sync`).
  2. Verifying every `*.g0-attestation.json` in a release asset directory matches its sibling
     archive's exact filename, byte size, SHA-256 digest, and platform block (`verify-dir`).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from pathlib import Path

G0_ATTESTATION_SCHEMA = "polystrata.g0-attestation/v1"
ATTESTATION_SUFFIX = ".g0-attestation.json"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
PLATFORM_BLOCKS = {
    "linux-x64": "linux_elf",
    "linux-aarch64": "linux_elf",
    "win32-x64": "windows_pe",
    "windows-x64": "windows_pe",
    "darwin-arm64": "macos_metal",
    "macos-arm64": "macos_metal",
}
ALL_PLATFORM_BLOCKS = frozenset(PLATFORM_BLOCKS.values())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_attestation_doc(doc: dict, archive_path: Path) -> list[str]:
    """Validate a G0 attestation JSON object against the actual on-disk archive."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["attestation root must be a JSON object"]
    if doc.get("schema") != G0_ATTESTATION_SCHEMA:
        errors.append(f"schema must be {G0_ATTESTATION_SCHEMA!r}, got {doc.get('schema')!r}")

    asset = doc.get("asset")
    if not isinstance(asset, dict):
        errors.append("missing/invalid 'asset' object")
        return errors

    arc = Path(archive_path)
    if not arc.is_file():
        errors.append(f"sibling archive not found: {arc}")
        return errors

    expected_name = arc.name
    actual_sha = sha256_file(arc)
    actual_size = arc.stat().st_size

    if asset.get("name") != expected_name:
        errors.append(f"asset.name mismatch: {asset.get('name')!r} != {expected_name!r}")
    sha_val = asset.get("sha256")
    if not isinstance(sha_val, str) or not HEX64_RE.fullmatch(sha_val.lower()):
        errors.append(f"asset.sha256 must be 64-hex, got {sha_val!r}")
    elif sha_val.lower() != actual_sha:
        errors.append(f"asset.sha256 mismatch for {expected_name}: attestation={sha_val.lower()} actual={actual_sha}")
    size_val = asset.get("size_bytes")
    if isinstance(size_val, bool) or not isinstance(size_val, int):
        errors.append(f"asset.size_bytes must be int, got {size_val!r}")
    elif size_val != actual_size:
        errors.append(f"asset.size_bytes mismatch for {expected_name}: attestation={size_val} actual={actual_size}")

    plat = asset.get("platform")
    want_block = PLATFORM_BLOCKS.get(plat)
    if want_block is None:
        errors.append(f"unsupported asset.platform: {plat!r}")
    else:
        if not isinstance(doc.get(want_block), dict):
            errors.append(f"missing required platform block {want_block!r} for platform {plat!r}")
        for other in sorted(ALL_PLATFORM_BLOCKS - {want_block}):
            if other in doc:
                errors.append(f"unexpected foreign platform block {other!r} for platform {plat!r}")
    return errors


def sync_attestation(
    archive_path: Path,
    attestation_path: Path,
    *,
    out_path: Path | None = None,
    generated_at: str | None = None,
) -> dict:
    """Refresh `asset.sha256`, `asset.size_bytes`, and `generated_at` to match `archive_path`."""
    arc = Path(archive_path)
    att = Path(attestation_path)
    if not arc.is_file():
        raise FileNotFoundError(f"archive not found: {arc}")
    if not att.is_file():
        raise FileNotFoundError(f"attestation not found: {att}")

    doc = json.loads(att.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != G0_ATTESTATION_SCHEMA:
        raise ValueError(f"invalid G0 attestation schema in {att}")
    asset = doc.get("asset")
    if not isinstance(asset, dict):
        raise ValueError(f"missing 'asset' object in {att}")
    if asset.get("name") != arc.name:
        raise ValueError(f"refusing to sync {att.name}: asset.name={asset.get('name')!r} != archive={arc.name!r}")

    asset["sha256"] = sha256_file(arc)
    asset["size_bytes"] = arc.stat().st_size
    doc["generated_at"] = generated_at or utc_now_iso()

    errs = validate_attestation_doc(doc, arc)
    if errs:
        raise ValueError("synced attestation failed validation:\n  - " + "\n  - ".join(errs))

    target = Path(out_path) if out_path is not None else att
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return doc


def verify_directory(directory: Path, *, min_count: int = 1) -> tuple[int, list[str]]:
    """Verify every `*.g0-attestation.json` in `directory` matches its sibling archive."""
    root = Path(directory)
    if not root.is_dir():
        return 0, [f"asset directory not found: {root}"]
    att_files = sorted(root.glob(f"*{ATTESTATION_SUFFIX}"))
    errors: list[str] = []
    if len(att_files) < min_count:
        errors.append(f"expected at least {min_count} *{ATTESTATION_SUFFIX} file(s) in {root}, found {len(att_files)}")

    verified = 0
    for att_path in att_files:
        archive_name = att_path.name[: -len(ATTESTATION_SUFFIX)]
        archive_path = root / archive_name
        try:
            doc = json.loads(att_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{att_path.name}: failed to parse JSON ({exc})")
            continue
        file_errs = validate_attestation_doc(doc, archive_path)
        if file_errs:
            for e in file_errs:
                errors.append(f"{att_path.name}: {e}")
        else:
            verified += 1
    return verified, errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronize and verify polystrata.g0-attestation/v1 sidecars.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="Update a G0 attestation sidecar to match its archive's current sha256/size.")
    p_sync.add_argument("--archive", type=Path, required=True, help="Path to the final archive file.")
    p_sync.add_argument("--attestation", type=Path, required=True, help="Path to the existing .g0-attestation.json.")
    p_sync.add_argument("--out", type=Path, default=None, help="Optional output path (defaults to --attestation).")

    p_ver = sub.add_parser("verify-dir", help="Fail-closed verify all *.g0-attestation.json files in a directory.")
    p_ver.add_argument("directory", type=Path, help="Release asset directory containing archives and attestations.")
    p_ver.add_argument("--min-count", type=int, default=1, help="Minimum required G0 attestation files (default: 1).")

    args = ap.parse_args(argv)
    if args.cmd == "sync":
        try:
            doc = sync_attestation(args.archive, args.attestation, out_path=args.out)
        except Exception as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1
        asset = doc["asset"]
        print(
            f"PASS: synced {args.out or args.attestation} "
            f"(name={asset['name']}, sha256={asset['sha256']}, size_bytes={asset['size_bytes']})"
        )
        return 0

    verified, errors = verify_directory(args.directory, min_count=args.min_count)
    if errors:
        print("FAIL: G0 attestation verification failed:\n  - " + "\n  - ".join(errors), file=sys.stderr)
        return 1
    print(f"PASS: verified {verified} G0 attestation sidecar(s) in {args.directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
