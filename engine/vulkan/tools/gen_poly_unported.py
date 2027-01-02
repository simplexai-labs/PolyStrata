#!/usr/bin/env python3
"""Write src/poly/unported.cpp from MSVC linker unresolved symbols or a demangled list."""
from __future__ import annotations

import pathlib
import re
import sys

ENGINE = pathlib.Path(__file__).resolve().parents[2]
HEADERS = [
    "include/strata/poly/kernels.hpp",
    "include/strata/kernels/native_mmvq.hpp",
    "include/strata/kernels/iq_kernels.hpp",
    "include/strata/kernels/i8_expert_rule.hpp",
    "src/poly/mmq.hpp",
    "src/poly/fattn.hpp",
    "src/poly/inkling2_kernels.hpp",
    "src/poly/inkling2.hpp",
    "src/poly/nvfp4_x2.hpp",
    "src/poly/qwen4_kernels.hpp",
    "src/poly/qwen4_lm_head_sm120.hpp",
    "src/poly/draft_head_q4.hpp",
    "src/poly/draft_head_screen.hpp",
    "src/poly/engine.hpp",
    "src/poly/swap_accept_accounting.hpp",
    "vulkan/include/poly_compat/vk_host_extra.hpp",
]
INCLUDES = [
    "strata/poly/kernels.hpp",
    "strata/kernels/native_mmvq.hpp",
    "strata/kernels/iq_kernels.hpp",
    "strata/kernels/i8_expert_rule.hpp",
    "poly/mmq.hpp",
    "poly/fattn.hpp",
    "poly/inkling2_kernels.hpp",
    "poly/inkling2.hpp",
    "poly/nvfp4_x2.hpp",
    "poly/qwen4_kernels.hpp",
    "poly/qwen4_lm_head_sm120.hpp",
    "poly/draft_head_q4.hpp",
    "poly/draft_head_screen.hpp",
    "poly/swap_accept_accounting.hpp",
    "vk_host_extra.hpp",
]
QUERY = re.compile(r"(supported|fits|_wide$|available|_allow$)")
QUALIFIERS = {"static", "inline", "extern", "constexpr", "[[nodiscard]]", "virtual", "explicit"}
MSVC_SYM = re.compile(r'unresolved external symbol "([^"]+)"')


def split_symbol(sym: str):
    depth = 0
    for i, ch in enumerate(sym):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            close = sym.rindex(")")
            return sym[:i], sym[i + 1 : close], sym[close + 1 :]
    raise ValueError(sym)


def header_text() -> str:
    parts = []
    for h in HEADERS:
        p = ENGINE / h
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


def _matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(text[open_idx : open_idx + 40])


def _split_params(params: str) -> list[str]:
    out = []
    depth = 0
    cur = []
    for ch in params:
        if ch in "(<":
            depth += 1
        elif ch in ")>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def declaration(name: str, decls: str):
    base = name.split("::")[-1]
    parts = name.split("::")
    if base.startswith("~") or (len(parts) >= 2 and parts[-1] == parts[-2]):
        return "", False
    for m in re.finditer(r"^[ \t]*([^;{}()#/\n]*?)\b%s\s*\(" % re.escape(base), decls, re.M):
        ret = m.group(1).strip()
        words = [w for w in ret.split() if w not in QUALIFIERS]
        ret = " ".join(words)
        if ret and not ret.endswith(("return", "=", ",", "&&", "||")):
            end = decls.find(";", m.end())
            return ret, "noexcept" in decls[m.end() : end]
    raise SystemExit(f"gen_poly_unported.py: no declaration found for {name}")


def header_params(name: str, decls: str) -> str | None:
    """Return the header parameter list with defaults removed, preserving int64_t vs long long."""
    base = name.split("::")[-1]
    for m in re.finditer(r"^[ \t]*([^;{}()#/\n]*?)\b%s\s*\(" % re.escape(base), decls, re.M):
        ret = m.group(1).strip()
        words = [w for w in ret.split() if w not in QUALIFIERS]
        ret = " ".join(words)
        if not ret or ret.endswith(("return", "=", ",", "&&", "||")):
            continue
        open_idx = decls.find("(", m.end() - 1)
        close = _matching_paren(decls, open_idx)
        cleaned = []
        for param in _split_params(decls[open_idx + 1 : close]):
            cleaned.append(param.split("=", 1)[0].strip())
        return ", ".join(p for p in cleaned if p)
    return None


def strip_msvc(sig: str) -> str:
    s = sig
    s = s.replace("__cdecl ", "").replace("__ptr64", "")
    # MSVC dumps spell every 64-bit integer as __int64. Keep a portable placeholder here;
    # header_params() later copies the header spelling so int64_t and long long stay distinct
    # on Linux LP64.
    s = s.replace("unsigned __int64", "size_t").replace("__int64", "int64_t")
    s = re.sub(r"\b(public|private|protected):\s*", "", s)
    s = re.sub(r"\b(class|struct|enum)\s+", "", s)
    # drop return type: last top-level space before name... MSVC prints "ret name(args)"
    # Find the qualified name as the last identifier path before '('
    m = re.search(r"([A-Za-z_:][A-Za-z0-9_:<>]*)\s*\(", s)
    if not m:
        return ""
    name = m.group(1)
    args_start = s.find("(", m.end() - 1)
    args = s[args_start:]
    tail = ""
    if args.endswith(" const"):
        tail = " const"
        args = args[: -len(" const")]
    return name + args + tail


def collect_syms(path: pathlib.Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    out = []
    for line in text.splitlines():
        m = MSVC_SYM.search(line)
        if m:
            d = strip_msvc(m.group(1))
            if d:
                out.append(d)
            continue
        s = line.strip()
        if s.startswith("strata::"):
            out.append(s)
    return out


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: gen_poly_unported.py LINKLOG", file=sys.stderr)
        return 2
    decls = header_text()
    out = [
        "// engine/vulkan/src/poly/unported.cpp - GENERATED: missing kernel entry points stop with their name.",
        "#include <cstdint>",
        "#include <cstdio>",
        "#include <cstdlib>",
        "#include <string>",
        "#include <vector>",
    ]
    out += [f'#include "{i}"' for i in INCLUDES]
    out += [
        "",
        "[[noreturn]] static void strata_poly_vulkan_unported(const char* what) {",
        '    std::fprintf(stderr, "strata-poly vulkan: no Vulkan code for %s yet\\n", what);',
        "    std::fflush(stderr);",
        "    std::_Exit(3);",
        "}",
        "",
    ]
    skipped = []
    seen = set()
    for raw in collect_syms(pathlib.Path(sys.argv[1])):
        if raw in seen:
            continue
        seen.add(raw)
        if not raw.startswith("strata::"):
            skipped.append(raw)
            continue
        try:
            name, params, tail = split_symbol(raw)
        except ValueError:
            skipped.append(raw)
            continue
        if name.startswith("strata::platform::") or name.startswith("strata::gpu::"):
            skipped.append(raw)
            continue
        if name.startswith("strata::poly::Mmq::") or name in {
            "strata::poly::q4_draft_head_bytes",
            "strata::poly::q4_draft_head_act_bytes",
            "strata::poly::q4_draft_head_pack",
            "strata::poly::q4_draft_head_gemv",
            "strata::poly::q4_draft_head_gather_rows",
            "strata::poly::q4_likeliest_remap",
            "strata::poly::draft_head_screen_pack",
            "strata::poly::draft_head_screen_topk",
            "strata::poly::draft_head_screen_top1",
            "strata::poly::draft_head_screen_sample_topk16",
        }:
            skipped.append(raw)
            continue
        try:
            ret, nothrow = declaration(name, decls)
        except SystemExit:
            skipped.append(raw)
            continue
        header_sig = header_params(name, decls)
        if header_sig is not None:
            params = header_sig
        spec = tail + (" noexcept" if nothrow else "")
        sig = f"auto {name}({params}){spec} -> {ret}" if ret else f"{name}({params}){spec}"
        base = name.split("::")[-1]
        if not ret:
            out.append(f"{sig} {{}}")
        elif ret == "bool" and QUERY.search(base):
            out.append(f"{sig} {{ return false; }}")
        else:
            short = name[8:] if name.startswith("strata::") else name
            out.append(f'{sig} {{ strata_poly_vulkan_unported("{short}"); }}')
    dest = pathlib.Path(__file__).resolve().parents[1] / "src" / "poly" / "unported.cpp"
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {dest} ({len(seen)} symbols, skipped {len(skipped)})")
    for s in skipped:
        print(f"  skipped {s}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
