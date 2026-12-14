// SPDX-License-Identifier: Apache-2.0

#include "ttiom/host/quant_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "host/cpu_features.hpp"
#include "host/kernels.hpp"
#include "host/mxfp4_kernels.hpp"
#include "host/quant_i.hpp"
#include "host/quant_ista.hpp"
#include "host/quant_k.hpp"
#include "host/quant_legacy.hpp"

namespace ttiom::host {

namespace {

constexpr std::size_t kQ8_0BlockBytes = 34;  // 2 B fp16 d + 32 B int8 qs
constexpr std::size_t kQ8_1BlockBytes = 36;  // 2 B fp16 d + 2 B fp16 s + 32 B int8 qs

std::unordered_map<gguf::Type, QuantKernel>& kernel_map() {
    static std::unordered_map<gguf::Type, QuantKernel> map;
    return map;
}

std::uint32_t fp32_to_bits(float f) {
    std::uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return b;
}

float fp32_from_bits(std::uint32_t b) {
    float f = 0.0F;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

// IEEE 754 binary32 -> binary16 (round-to-nearest-even), matching ggml_compute_fp32_to_fp16.
std::uint16_t fp32_to_fp16(float f) {
    constexpr float scale_to_inf = 0x1.0p+112F;
    constexpr float scale_to_zero = 0x1.0p-110F;
    float base = (std::fabs(f) * scale_to_inf) * scale_to_zero;

    const std::uint32_t w = fp32_to_bits(f);
    const std::uint32_t shl1_w = w + w;
    const std::uint32_t sign = w & 0x80000000U;
    std::uint32_t bias = shl1_w & 0xFF000000U;
    if (bias < 0x71000000U) {
        bias = 0x71000000U;
    }

    base = fp32_from_bits((bias >> 1U) + 0x07800000U) + base;
    const std::uint32_t bits = fp32_to_bits(base);
    const std::uint32_t exp_bits = (bits >> 13U) & 0x00007C00U;
    const std::uint32_t mantissa_bits = bits & 0x00000FFFU;
    const std::uint32_t nonsign = exp_bits + mantissa_bits;
    return static_cast<std::uint16_t>((sign >> 16U) | (shl1_w > 0xFF000000U ? 0x7E00U : nonsign));
}

void check_k(ActFormat fmt, int k, const char* who) {
    const int blk = act_block_elems(fmt);
    if (blk == 0) {
        throw std::invalid_argument(std::string(who) + ": unknown ActFormat");
    }
    if (k < 0 || k % blk != 0) {
        throw std::invalid_argument(
            std::string(who) + ": k=" + std::to_string(k) + " must be a non-negative multiple of " +
            std::to_string(blk));
    }
}

void quantize_q8_0(const float* x, int k, std::byte* out) {
    const int nb = k / 32;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + std::ptrdiff_t{32} * i;
        float amax = 0.0F;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(src[j]));
        }
        const float d = amax / 127.0F;
        const float id = d != 0.0F ? 1.0F / d : 0.0F;
        std::byte* dst = out + static_cast<std::size_t>(i) * kQ8_0BlockBytes;
        const std::uint16_t d16 = fp32_to_fp16(d);
        std::memcpy(dst, &d16, sizeof(d16));
        auto* qs = reinterpret_cast<std::int8_t*>(dst + 2);
        for (int j = 0; j < 32; ++j) {
            qs[j] = static_cast<std::int8_t>(std::roundf(src[j] * id));
        }
    }
}

void quantize_q8_1(const float* x, int k, std::byte* out) {
    const int nb = k / 32;
    for (int i = 0; i < nb; ++i) {
        const float* src = x + std::ptrdiff_t{32} * i;
        float amax = 0.0F;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(src[j]));
        }
        const float d = amax / 127.0F;
        const float id = d != 0.0F ? 1.0F / d : 0.0F;
        std::byte* dst = out + static_cast<std::size_t>(i) * kQ8_1BlockBytes;
        auto* qs = reinterpret_cast<std::int8_t*>(dst + 4);
        std::int32_t sum = 0;
        for (int j = 0; j < 32; ++j) {
            const auto q = static_cast<std::int8_t>(std::roundf(src[j] * id));
            qs[j] = q;
            sum += q;
        }
        const std::uint16_t d16 = fp32_to_fp16(d);
        const std::uint16_t s16 = fp32_to_fp16(d * static_cast<float>(sum));
        std::memcpy(dst, &d16, sizeof(d16));
        std::memcpy(dst + 2, &s16, sizeof(s16));
    }
}

}  // namespace

std::size_t act_bytes(ActFormat fmt, int k) {
    check_k(fmt, k, "act_bytes");
    switch (fmt) {
        case ActFormat::bf16_act_quant: return detail::mxfp4::act_bytes(k);
        case ActFormat::q8_k: return static_cast<std::size_t>(k / detail::qk_k) * detail::q8k_block_bytes;
        case ActFormat::q8_0: return static_cast<std::size_t>(k / 32) * kQ8_0BlockBytes;
        case ActFormat::q8_1: return static_cast<std::size_t>(k / 32) * kQ8_1BlockBytes;
    }
    throw std::invalid_argument("act_bytes: unknown ActFormat");
}

void quantize_act_row(ActFormat fmt, const float* x, int k, std::byte* out) {
    check_k(fmt, k, "quantize_act_row");
    switch (fmt) {
        case ActFormat::bf16_act_quant: detail::mxfp4::quantize_row(x, k, out); return;
        case ActFormat::q8_k: detail::quantize_q8k(x, out, k); return;
        case ActFormat::q8_0: quantize_q8_0(x, k, out); return;
        case ActFormat::q8_1: quantize_q8_1(x, k, out); return;
    }
    throw std::invalid_argument("quantize_act_row: unknown ActFormat");
}

QuantRegistry::QuantRegistry() {
    register_kernel(QuantKernel{
        .type = gguf::Type::MXFP4,
        .act_format = ActFormat::bf16_act_quant,
        .col_block = 32,
        .min_k_multiple = 32,
        .workspace_bytes = 0,
        .missing_cpu_feature = &detail::missing_mxfp4_cpu_feature,
        .matmul_rows = &detail::mxfp4::block_matmul_rows,
    });
    detail::register_quant_i_kernels(*this);
    detail::register_ista_kernels(*this);
    detail::register_k_quant_kernels(*this);
    detail::register_quant_legacy_kernels(*this);
}

QuantRegistry& QuantRegistry::instance() {
    static QuantRegistry reg;
    return reg;
}

void QuantRegistry::register_kernel(QuantKernel kernel) {
    if (kernel.matmul_rows == nullptr) {
        throw std::invalid_argument("QuantRegistry::register_kernel: matmul_rows must not be null");
    }
    if (kernel.col_block < 1) {
        throw std::invalid_argument("QuantRegistry::register_kernel: col_block must be positive");
    }
    if (kernel.min_k_multiple < 1) {
        throw std::invalid_argument("QuantRegistry::register_kernel: min_k_multiple must be positive");
    }
    auto& map = kernel_map();
    if (map.contains(kernel.type)) {
        throw std::logic_error(
            "QuantRegistry::register_kernel: " + std::string(gguf::type_name(kernel.type)) + " is already registered");
    }
    map.emplace(kernel.type, kernel);
}

void QuantRegistry::unregister_kernel(gguf::Type type) { kernel_map().erase(type); }

const QuantKernel* QuantRegistry::find(gguf::Type type) const {
    const auto& map = kernel_map();
    const auto it = map.find(type);
    return it == map.end() ? nullptr : &it->second;
}

const QuantKernel& QuantRegistry::require(gguf::Type type) const {
    const QuantKernel* k = find(type);
    if (k == nullptr) {
        throw std::runtime_error(
            "QuantRegistry: unsupported GGML quant type " + std::string(gguf::type_name(type)) +
            " (no CPU kernel registered)");
    }
    if (k->missing_cpu_feature != nullptr) {
        if (const char* missing = k->missing_cpu_feature(detail::cpu_features())) {
            throw std::runtime_error(
                "QuantRegistry: GGML quant type " + std::string(gguf::type_name(type)) + " requires " + missing +
                ", which this CPU lacks");
        }
    }
    return *k;
}

ScopedRegistration::ScopedRegistration(QuantKernel kernel) : type_(kernel.type) {
    auto& reg = QuantRegistry::instance();
    if (const QuantKernel* existing = reg.find(type_)) {
        previous_ = *existing;
        reg.unregister_kernel(type_);
    }
    reg.register_kernel(kernel);
}

ScopedRegistration::~ScopedRegistration() {
    auto& reg = QuantRegistry::instance();
    reg.unregister_kernel(type_);
    if (previous_.has_value()) {
        reg.register_kernel(*previous_);
    }
}

}  // namespace ttiom::host
