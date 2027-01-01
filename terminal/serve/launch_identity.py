"""Private proof of the configuration and arguments read by an owned server.

The owner passes a fresh secret through the child environment, then compares
this MAC with the value on the authenticated telemetry endpoint.  The digest
does not expose a reusable hash of the run config's credentials.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path


def attestation(key: bytes, config_bytes: bytes, argv: list[str]) -> str:
    if len(key) != 32 or not isinstance(config_bytes, bytes) or \
            not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
        raise ValueError("invalid launch attestation inputs")
    args = json.dumps(argv, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    message = b"strata-owned-launch-v1\0" + len(config_bytes).to_bytes(8, "big") + config_bytes + \
        len(args).to_bytes(8, "big") + args
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def engine_identity(exe) -> str | None:
    """One plain line naming the executable a server launched and where it came from: the path, then what the
    BUILD.json beside it records - the engine version, the source fingerprint (`src`), and the git commit with its
    dirty state when the stamp carries one (setup.py writes `commit` and `dirty` since the provenance fix).  None
    when there is no stamp or nothing identifying in it, so a mock engine or an unknown folder stays silent."""
    path = Path(str(exe))
    try:
        meta = json.loads((path.parent / "BUILD.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):                       # valid JSON that is not an object (e.g. `[]`): stay silent
        return None
    bits = []
    if meta.get("version"):
        bits.append(f"engine {meta['version']}")
    if meta.get("src"):
        bits.append(f"src {meta['src']}")
    if meta.get("commit"):
        bits.append(f"commit {meta['commit']}" + (" + uncommitted changes" if meta.get("dirty") else ""))
    source = str(meta.get("source") or "")
    if source and source not in ("local", "local-hip"):
        bits.append(f"source {source}")
    return f"{path} ({'; '.join(bits)})" if bits else None
