// terminal/tools/omni/t2w_dit_gpu.hpp - Pure C++ opaque bridge for the T2wDit GPU (CUDA/HIP) backend.
// Intentionally free of GPU runtime headers so t2w_dit.mm stays Objective-C++/C++17 clean.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_omni {

struct T2wDitGpuMat {
    size_t offset = 0;
    int rows = 0;
    int cols = 0;
};

struct T2wDitGpuBlockLayout {
    T2wDitGpuMat qkv_w, proj_w, conv1_w, conv2_w, fc1_w, fc2_w;
    size_t qkv_b = 0, q_nw = 0, q_nb = 0, k_nw = 0, k_nb = 0, proj_b = 0;
    size_t conv1_b = 0, conv_ln_w = 0, conv_ln_b = 0, conv2_b = 0, fc1_b = 0, fc2_b = 0;
};

struct T2wDitGpuLayout {
    T2wDitGpuMat in_proj_w, final_w;
    size_t in_proj_b = 0, final_b = 0;
    std::vector<T2wDitGpuBlockLayout> blocks;
};

class T2wDitGpu;

bool t2w_dit_gpu_is_available();

T2wDitGpu* t2w_dit_gpu_create(const std::vector<uint8_t>& mat_f32_arena,
                                const std::vector<uint8_t>& mat_f16_arena,
                                const std::vector<uint8_t>& vec_arena,
                                const T2wDitGpuLayout& layout,
                                std::string& err);

void t2w_dit_gpu_destroy(T2wDitGpu* state);

size_t t2w_dit_gpu_alloc_bytes(const T2wDitGpu* state);

void t2w_dit_gpu_set_graph_enabled(T2wDitGpu* state, bool enabled);

bool t2w_dit_gpu_init_prompt_cache(T2wDitGpu* state,
                                    const std::vector<float>& t_span,
                                    const std::vector<float>& ada_blocks,
                                    const std::vector<float>& ada_finals,
                                    bool upload_ada,
                                    const float* packed_cnn_cache,
                                    size_t cnn_floats,
                                    const float* packed_att_cache,
                                    size_t att_floats,
                                    int prompt_frames,
                                    int n_timesteps,
                                    std::string& err);

bool t2w_dit_gpu_reset_to_prompt(T2wDitGpu* state, std::string& err);

bool t2w_dit_gpu_run_chunk(T2wDitGpu* state,
                            const float* x_init_tc,
                            const float* mu_tc,
                            const float* spk_proj,
                            int T,
                            int est_frames,
                            std::vector<float>& x_out_tc,
                            std::string& err);

}  // namespace strata_omni
