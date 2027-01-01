// terminal/tools/omni/tts_llama_gpu.hpp - Pure C++ opaque bridge for the TtsLlama GPU (CUDA/HIP) backend.
// Intentionally free of GPU runtime headers so tts_llama.mm stays Objective-C++/C++17 clean.
#pragma once

#include "tts_llama.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_omni {

struct TtsLlamaGpuMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
};

struct TtsLlamaGpuLayerLayout {
    size_t attn_norm_off = 0;
    size_t ffn_norm_off = 0;
    TtsLlamaGpuMat q_w, k_w, v_w, o_w;
    TtsLlamaGpuMat gate_w, up_w, down_w;
};

struct TtsLlamaGpuLayout {
    size_t inv_freq_off = 0;
    size_t output_norm_off = 0;
    TtsLlamaGpuMat head_code_w;
    std::vector<TtsLlamaGpuLayerLayout> layers;
};

class TtsLlamaGpu;

bool tts_llama_gpu_is_available();

TtsLlamaGpu* tts_llama_gpu_create(const TtsLlamaConfig& cfg,
                                    const std::vector<uint8_t>& f16_arena,
                                    const std::vector<uint8_t>& f32_arena,
                                    const TtsLlamaGpuLayout& layout,
                                    std::string& err);

void tts_llama_gpu_destroy(TtsLlamaGpu* state);

size_t tts_llama_gpu_alloc_bytes(const TtsLlamaGpu* state);

bool tts_llama_gpu_forward(TtsLlamaGpu* state,
                            const float* x_in,
                            int M,
                            int n_past,
                            bool compute_logits,
                            float* logits_out,
                            std::string& err);

}  // namespace strata_omni
