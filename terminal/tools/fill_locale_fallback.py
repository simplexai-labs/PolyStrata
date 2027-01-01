"""Fill missing locale keys with the English source text, and drop keys the page no longer uses.

Run after `python tools/web_i18n.py --write`. Existing translations are kept; keys absent in
en.json are removed from each catalog so the check's key-set match passes.

    python tools/fill_locale_fallback.py
"""
from __future__ import annotations

import json
from pathlib import Path

LOCALES = Path(__file__).resolve().parents[1] / "serve" / "web" / "locales"
SKIP = {"en", "zh"}  # en is the source; zh is translated by hand

def main() -> None:
    en = json.loads((LOCALES / "en.json").read_text(encoding="utf-8"))
    for f in sorted(LOCALES.glob("*.json")):
        code = f.stem
        if code in SKIP:
            continue
        cat = json.loads(f.read_text(encoding="utf-8"))
        # drop keys the page no longer references
        stale = [k for k in cat if k not in en]
        for k in stale:
            del cat[k]
        # fill missing keys with the English source (placeholder forms match automatically)
        added = 0
        for k, v in en.items():
            if k not in cat:
                cat[k] = v
                added += 1
        f.write_text(json.dumps(cat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{code}: kept {len(cat) - added}, filled {added}, dropped {len(stale)}")

if __name__ == "__main__":
    main()
