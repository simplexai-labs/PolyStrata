#pragma once
// Tensor-core fragments are CUDA-only.  Host files that name the types still compile.
namespace nvcuda { namespace wmma {} }
