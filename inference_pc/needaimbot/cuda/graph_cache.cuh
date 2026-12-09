#pragma once

// CUDA graph cache helpers (file-local, anonymous namespace): cached graph
// parameter comparison (nearlyEqual / aimConfigEqual, used to skip re-capture
// and redundant AimConfig uploads) and lookup of the captured H2D memcpy node
// (findGraphH2DMemcpyNode) so its parameters can be updated per launch.
// Include-only unit of simple_inference.cu: its contents have internal linkage
// and are meant to be included from exactly one translation unit.

#include "simple_postprocess.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <vector>

namespace gpa {

namespace {
constexpr float kGraphParamEpsilon = 1e-6f;

inline bool nearlyEqual(float a, float b) {
    return std::fabs(a - b) <= kGraphParamEpsilon;
}

// Bytewise so a newly added AimConfig field can never be silently left out of
// the upload-skip check. AimConfig is all 4-byte float/int fields with no
// padding; an exact-equality skip is fine.
static_assert(std::is_trivially_copyable<AimConfig>::value, "AimConfig must be memcmp-able");
inline bool aimConfigEqual(const AimConfig& a, const AimConfig& b) {
    return std::memcmp(&a, &b, sizeof(AimConfig)) == 0;
}

cudaGraphNode_t findGraphH2DMemcpyNode(cudaGraph_t graph, const void* dst, size_t bytes) {
    if (!graph || !dst || bytes == 0) return nullptr;

    size_t nodeCount = 0;
    cudaError_t err = cudaGraphGetNodes(graph, nullptr, &nodeCount);
    if (err != cudaSuccess || nodeCount == 0) {
        return nullptr;
    }

    std::vector<cudaGraphNode_t> nodes(nodeCount);
    err = cudaGraphGetNodes(graph, nodes.data(), &nodeCount);
    if (err != cudaSuccess) {
        return nullptr;
    }

    for (size_t i = 0; i < nodeCount; ++i) {
        cudaGraphNodeType type{};
        if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess ||
            type != cudaGraphNodeTypeMemcpy) {
            continue;
        }

        cudaMemcpy3DParms params{};
        if (cudaGraphMemcpyNodeGetParams(nodes[i], &params) != cudaSuccess) {
            continue;
        }
        if (params.kind == cudaMemcpyHostToDevice &&
            params.dstPtr.ptr == dst &&
            params.extent.width == bytes &&
            params.extent.height == 1 &&
            params.extent.depth == 1) {
            return nodes[i];
        }
    }
    return nullptr;
}
} // namespace

} // namespace gpa
