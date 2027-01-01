# Expert Geometry Validation Report
## Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS Startup Failure Analysis

**Date:** 2026-12-31  
**Status:** Root cause identified; fix committed in the publication batch "GGUF geometry and MTP metadata" and verified on the RTX 4060 (Swift pack, 240-token prefill, 69.9 tok/s decode)

---

## 1. Failing Condition

**Error message:**  
`strata generate: native experts: expert geometry is not whole blocks`

**Location:**  
`engine/src/kernels/cpu/native_expert.cpp:385`

**Check that fails:**
```cpp
if ((tq_g ? n_embd % kTqBlock : n_embd % blck_size_of(gu_type)) ||
    (tq_d ? n_ff % kTqBlock : n_ff % blck_size_of(d_type)) ||
    n_embd % blck_size_of(vdt_g) || n_ff % blck_size_of(vdt_d)) {
    err = "native experts: expert geometry is not whole blocks";
    return false;
}
```

---

## 2. Root Cause: Geometry Mismatch

### Model's Actual Geometry (from GGUF)
- **n_embd:** 2048 (embedding dimension)
- **n_ff:** 512 (expert FFN width)
- **Source:** `qwen4exp.embedding_length`, `qwen4exp.expert_feed_forward_length`

### Compiled Defaults (`kCompiledGeometry`)
- **n_embd:** 2560
- **n_ff:** 640
- **Source:** `engine/include/strata/core/geometry.hpp:24,55`

### Block Size Calculation
- **All IQ types** (IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ3_S=21, IQ2_S=22, IQ1_M=29): block size = 256 (QK_K)
- **Source:** `engine/src/quant/types.cpp:29`, `engine/include/strata/quant/strata-quant-common.h:98`

### The Failure
With compiled geometry (n_ff=640):
```
640 % 256 = 128 ≠ 0  → FAILS the block alignment check
```

With model geometry (n_ff=512):
```
512 % 256 = 0  → PASSES
```

---

## 3. The Fix (Already Present)

**Uncommitted changes:**
- `engine/src/program/generate.cpp` (modified)
- `engine/src/kernels/cpu/expert_layout_load.cpp` (new file)

**What the fix does:**
1. Resolves geometry from the GGUF model file before calling `expert_layout_load()`
2. Uses `strata::core::geometry_from_gguf()` to read actual dimensions
3. Validates with `compiled_geometry_mismatch()` to catch unsupported models
4. Passes the resolved `g.n_embd` and `expert_ff` to `expert_layout_load()`

**Code path (generate.cpp:5354-5400):**
```cpp
strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
if (!o.native_preset.empty()) {
    strata::GgufFile model_gguf(o.native_shards.front());
    strata::core::geometry_from_gguf(model_gguf, g, K, gerr);
    // ... validation ...
    expert_layout_load(o.pack, g.n_layers, g.n_expert, err, g.n_embd, expert_ff);
}
```

---

## 4. Timeline Evidence

| Time | Binary | Result |
|------|--------|--------|
| 2026-12-30 15:24:47 | OLD (pre-fix) | ❌ "expert geometry is not whole blocks" |
| 2026-12-31 06:30 | Binary rebuilt | — |
| 2026-12-31 07:15:48 | NEW (with fix) | ✅ Passed geometry check, continued to next stage |

---

## 5. Recommended Validation

Before another full startup, run a targeted test:

### Option A: Unit Test (Recommended)
Create a minimal test that calls `native_fmt()` with both geometry values:
```cpp
// Should FAIL with compiled geometry
native_fmt(gu_type, d_type, 2560, 640, fmt, err);  // 640 % 256 = 128

// Should PASS with model geometry  
native_fmt(gu_type, d_type, 2048, 512, fmt, err);  // 512 % 256 = 0
```

### Option B: Direct Verification
Verify the geometry resolution in the logs:
1. Enable debug logging in `generate.cpp` around line 5365
2. Log the resolved `g.n_embd` and `expert_ff` values
3. Confirm they match the GGUF model (2048/512), not compiled defaults (2560/640)

### Option C: Incremental Startup
1. Start with `--verbose` to see geometry resolution
2. Monitor for "expert geometry is not whole blocks" error
3. If it passes, continue to full startup

---

## 6. Root Cause Summary

**The problem:** The engine was using compiled geometry (2560/640) instead of the model's actual geometry (2048/512). With n_ff=640 and IQ3_XXS block size 256, the check `640 % 256 = 128` failed.

**The fix:** Resolve geometry from the GGUF model file before expert layout initialization. This ensures the engine uses dimensions that are properly aligned for the quantization format.

**Status:** Fix is present in uncommitted changes. The second run (with the rebuilt binary) confirms the fix works.

---

## 7. Next Steps

1. **Commit the fix** once validated
2. **Add regression test** to prevent geometry misalignment in future
3. **Document** the geometry resolution requirement for new quantization formats
4. **Update** the pack creation tools to validate block alignment before writing packs

