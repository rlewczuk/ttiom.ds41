// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml/ref_mxfp4.h"
#include "host/cpu_features.hpp"
#include "host/kernels.hpp"
#include "ttiom/host/quant_registry.hpp"

namespace {

using namespace ttiom;
using namespace ttiom::host;

void dummy_matmul(const QuantMatmulArgs& /*args*/) {}

const char* require_fake_avx512bf16(const detail::CpuFeatures& f) { return f.avx512bf16 ? nullptr : "AVX512_BF16"; }

const char* require_no_features(const detail::CpuFeatures& /*f*/) { return nullptr; }

float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15U) << 31U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    const std::uint32_t mant = h & 0x3FFU;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign != 0 ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13U);
    } else {
        bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

TEST_SUITE("quant_registry") {
    TEST_CASE("register, find, require, unregister, and ScopedRegistration") {
        auto& reg = QuantRegistry::instance();
        CHECK(reg.find(gguf::Type::F32) == nullptr);

        QuantKernel k1{
            .type = gguf::Type::F32,
            .act_format = ActFormat::q8_k,
            .col_block = 32,
            .min_k_multiple = 256,
            .workspace_bytes = 0,
            .missing_cpu_feature = &require_no_features,
            .matmul_rows = &dummy_matmul,
        };
        {
            ScopedRegistration guard(k1);
            const QuantKernel* found = reg.find(gguf::Type::F32);
            REQUIRE(found != nullptr);
            CHECK(found->type == gguf::Type::F32);
            CHECK(found->act_format == ActFormat::q8_k);
            CHECK(found->col_block == 32);
            CHECK(found->min_k_multiple == 256);

            const QuantKernel& req = reg.require(gguf::Type::F32);
            CHECK(req.matmul_rows == &dummy_matmul);

            // Duplicate registration throws std::logic_error
            CHECK_THROWS_AS(reg.register_kernel(k1), std::logic_error);

            // Nested ScopedRegistration overrides and restores
            QuantKernel k2 = k1;
            k2.col_block = 64;
            {
                ScopedRegistration inner(k2);
                CHECK(reg.require(gguf::Type::F32).col_block == 64);
            }
            CHECK(reg.require(gguf::Type::F32).col_block == 32);
        }
        CHECK(reg.find(gguf::Type::F32) == nullptr);
    }

    TEST_CASE("invalid kernel descriptors are rejected") {
        auto& reg = QuantRegistry::instance();
        QuantKernel bad{
            .type = gguf::Type::F16,
            .act_format = ActFormat::q8_k,
            .col_block = 32,
            .min_k_multiple = 256,
            .workspace_bytes = 0,
            .missing_cpu_feature = nullptr,
            .matmul_rows = nullptr,
        };
        CHECK_THROWS_AS(reg.register_kernel(bad), std::invalid_argument);
        bad.matmul_rows = &dummy_matmul;
        bad.col_block = 0;
        CHECK_THROWS_AS(reg.register_kernel(bad), std::invalid_argument);
        bad.col_block = 32;
        bad.min_k_multiple = 0;
        CHECK_THROWS_AS(reg.register_kernel(bad), std::invalid_argument);
    }

    TEST_CASE("require throws naming unregistered type") {
        auto& reg = QuantRegistry::instance();
        try {
            (void)reg.require(gguf::Type::F16);
            FAIL("expected std::runtime_error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            CHECK(msg.find("F16") != std::string::npos);
        }
    }

    TEST_CASE("require throws naming missing CPU feature under ScopedCpuFeatures") {
        QuantKernel k{
            .type = gguf::Type::BF16,
            .act_format = ActFormat::q8_k,
            .col_block = 32,
            .min_k_multiple = 256,
            .workspace_bytes = 0,
            .missing_cpu_feature = &require_fake_avx512bf16,
            .matmul_rows = &dummy_matmul,
        };
        ScopedRegistration guard(k);

        detail::CpuFeatures no_bf16{};
        no_bf16.avx512f = true;
        no_bf16.avx512bf16 = false;
        detail::ScopedCpuFeatures fake(no_bf16);

        try {
            (void)QuantRegistry::instance().require(gguf::Type::BF16);
            FAIL("expected std::runtime_error");
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            CHECK(msg.find("AVX512_BF16") != std::string::npos);
            CHECK(msg.find("BF16") != std::string::npos);
        }

        detail::CpuFeatures has_bf16{};
        has_bf16.avx512bf16 = true;
        detail::ScopedCpuFeatures fake_ok(has_bf16);
        CHECK(QuantRegistry::instance().require(gguf::Type::BF16).type == gguf::Type::BF16);
    }

    TEST_CASE("K-quant kernels Q2_K..Q6_K are registered and ISA-gated") {
        auto& reg = QuantRegistry::instance();
        constexpr std::array<gguf::Type, 5> kTypes = {
            gguf::Type::Q2_K, gguf::Type::Q3_K, gguf::Type::Q4_K, gguf::Type::Q5_K, gguf::Type::Q6_K};
        detail::CpuFeatures all_ok{};
        all_ok.avx2 = true;
        all_ok.fma = true;
        all_ok.f16c = true;
        all_ok.avx512f = true;
        all_ok.avx512bw = true;
        all_ok.avx512dq = true;
        all_ok.avx512vl = true;
        all_ok.avx512vnni = true;
        all_ok.avx512vpopcntdq = true;

        for (gguf::Type t : kTypes) {
            const QuantKernel* found = reg.find(t);
            REQUIRE(found != nullptr);
            CHECK(found->type == t);
            CHECK(found->act_format == ActFormat::q8_k);
            CHECK(found->col_block == 32);
            CHECK(found->min_k_multiple == 256);
            CHECK(found->workspace_bytes == 0);
            CHECK(found->missing_cpu_feature != nullptr);
            CHECK(found->matmul_rows != nullptr);

            {
                detail::ScopedCpuFeatures fake_ok(all_ok);
                const QuantKernel& req = reg.require(t);
                CHECK(req.type == t);
            }

            detail::CpuFeatures no_vnni = all_ok;
            no_vnni.avx512vnni = false;
            detail::ScopedCpuFeatures fake(no_vnni);
            try {
                (void)reg.require(t);
                FAIL("expected std::runtime_error for missing AVX512_VNNI");
            } catch (const std::runtime_error& e) {
                const std::string msg = e.what();
                CHECK(msg.find(gguf::type_name(t)) != std::string::npos);
                CHECK(msg.find("AVX512_VNNI") != std::string::npos);
            }
        }
    }

    TEST_CASE("act_bytes and act_block_elems") {
        CHECK(act_block_elems(ActFormat::bf16_act_quant) == 32);
        CHECK(act_block_elems(ActFormat::q8_k) == 256);
        CHECK(act_block_elems(ActFormat::q8_0) == 32);
        CHECK(act_block_elems(ActFormat::q8_1) == 32);

        CHECK(act_bytes(ActFormat::bf16_act_quant, 256) == 512);
        CHECK(act_bytes(ActFormat::q8_k, 512) == 584);
        CHECK(act_bytes(ActFormat::q8_0, 64) == 68);
        CHECK(act_bytes(ActFormat::q8_1, 64) == 72);

        CHECK_THROWS_AS(act_bytes(ActFormat::bf16_act_quant, -32), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::bf16_act_quant, 16), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::q8_k, 128), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::q8_0, 10), std::invalid_argument);
        CHECK_THROWS_AS(act_bytes(ActFormat::q8_1, 10), std::invalid_argument);
    }

    TEST_CASE("quantize_act_row q8_0 matches ggml reference") {
        std::array<float, 64> x{};
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = static_cast<float>(static_cast<int>(i) - 31) * 0.25F;
        }
        std::vector<std::byte> got(act_bytes(ActFormat::q8_0, 64));
        std::vector<std::byte> ref(act_bytes(ActFormat::q8_0, 64));
        quantize_act_row(ActFormat::q8_0, x.data(), 64, got.data());
        quantize_row_q8_0_ref(x.data(), ref.data(), 64);
        CHECK(got == ref);
    }

    TEST_CASE("quantize_act_row q8_1 computes d, s, and qs accurately") {
        // Worked example: 32 elements, values [1, 1, ..., 1, 2] -> amax = 2.0, d = 2/127.
        // qs[0..30] = round(127/2) = 64, qs[31] = 127; sum(qs) = 31*64 + 127 = 2111; s = d * 2111.
        std::array<float, 32> x{};
        x.fill(1.0F);
        x[31] = 2.0F;
        std::vector<std::byte> buf(act_bytes(ActFormat::q8_1, 32));
        quantize_act_row(ActFormat::q8_1, x.data(), 32, buf.data());

        std::uint16_t d_bits = 0, s_bits = 0;
        std::memcpy(&d_bits, buf.data(), 2);
        std::memcpy(&s_bits, buf.data() + 2, 2);
        const float d = fp16_to_fp32(d_bits);
        const float s = fp16_to_fp32(s_bits);

        const float expected_d = 2.0F / 127.0F;
        CHECK(d == doctest::Approx(expected_d).epsilon(1e-3));
        std::int32_t sum_q = 0;
        for (int j = 0; j < 32; ++j) {
            const auto q = static_cast<std::int8_t>(buf[4 + static_cast<std::size_t>(j)]);
            CHECK(q == (j == 31 ? 127 : 64));
            sum_q += q;
        }
        CHECK(s == doctest::Approx(d * static_cast<float>(sum_q)).epsilon(1e-3));
    }

    TEST_CASE("ISTA types are registered with q8_k and CPU feature gating") {
        const auto& reg = QuantRegistry::instance();
        constexpr std::array<gguf::Type, 4> kIstaTypes = {
            gguf::Type::IQ2_XXS,
            gguf::Type::IQ2_XS,
            gguf::Type::IQ2_S,
            gguf::Type::IQ3_XXS,
        };
        for (const gguf::Type type : kIstaTypes) {
            const QuantKernel* k = reg.find(type);
            REQUIRE(k != nullptr);
            CHECK(k->type == type);
            CHECK(k->act_format == ActFormat::q8_k);
            CHECK(k->col_block == 64);
            CHECK(k->min_k_multiple == 256);
            CHECK(k->workspace_bytes == detail::matmul_workspace_bytes());
            CHECK(k->missing_cpu_feature == &detail::missing_cpu_feature);
            CHECK(k->matmul_rows != nullptr);
        }

        // Missing a required ISTA CPU feature throws naming both the type and the feature.
        detail::CpuFeatures missing_vnni{};
        missing_vnni.avx2 = true;
        missing_vnni.fma = true;
        missing_vnni.f16c = true;
        missing_vnni.avx512f = true;
        missing_vnni.avx512bw = true;
        missing_vnni.avx512dq = true;
        missing_vnni.avx512vl = true;
        missing_vnni.avx512vnni = false;
        missing_vnni.avx512vpopcntdq = true;
        {
            detail::ScopedCpuFeatures fake(missing_vnni);
            for (const gguf::Type type : kIstaTypes) {
                try {
                    (void)reg.require(type);
                    FAIL("expected std::runtime_error");
                } catch (const std::runtime_error& e) {
                    const std::string msg = e.what();
                    CHECK(msg.find(gguf::type_name(type)) != std::string::npos);
                    CHECK(msg.find("AVX512_VNNI") != std::string::npos);
                }
            }
        }

        // With all required features present, require() succeeds for all four types.
        detail::CpuFeatures all_ista = missing_vnni;
        all_ista.avx512vnni = true;
        {
            detail::ScopedCpuFeatures fake_ok(all_ista);
            for (const gguf::Type type : kIstaTypes) {
                CHECK(reg.require(type).type == type);
            }
        }
    }
}

}  // namespace
