// SPDX-License-Identifier: Apache-2.0

// DeepSeek's KvReachRule, KvReach (docs/architecture.md § 8.2.10): its ring reach rules. Expected reach values come
// from the Spec's arithmetic (006-CACHE/KV-IO spec § Ring reach), not from the code.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "models/deepseek/kv_reach.hpp"

namespace {

using ttiom::models::deepseek::KvReach;

constexpr std::uint32_t kOwn = 0, kChunk = 1;  // KvReach::source: deepseek::KvRingSel's values

// The device's S at chunk_tokens 2,048 (LayerTable::ring_slots() = 128 + 2,048) and prefill.layer_skip's lag
// T − 128 = 2,286.
constexpr std::int64_t kS = 2176;
constexpr std::int64_t kLag = 2286;

bool readable(const KvReach& r, std::int32_t s, std::int64_t R) {
    try {
        (void)r.source(s, R);
    } catch (const std::invalid_argument&) {
        return false;
    }
    return true;
}

// The reach of s is exactly `reach`: point_reach, the even R at the reach readable (or R = p when the reach is p)
// and the even R below it refused.
void check_reach(const KvReach& r, std::int32_t s, std::int64_t reach) {
    INFO("session " << s << ", position " << r.position(s) << ", reach " << reach);
    CHECK(r.point_reach(s) == reach);
    const std::int64_t first = reach % 2 == 0 ? reach : reach + 1;
    if (first <= r.position(s)) {
        CHECK(readable(r, s, first));
    } else {
        CHECK(readable(r, s, r.position(s)) == (reach <= r.position(s)));
    }
    const std::int64_t below = reach % 2 == 0 ? reach - 2 : reach - 1;
    if (below >= 0) {
        CHECK_FALSE(readable(r, s, below));
    }
}

}  // namespace

TEST_SUITE("kv") {
    TEST_CASE("KV: KvReach rule 1, reset and restore") {
        KvReach r(1, kS, 0);
        CHECK(r.position(0) == 0);
        check_reach(r, 0, 0);
        CHECK(readable(r, 0, 0));
        r.fed(0, 2048, false);
        r.fed(0, 2048, false);
        r.restored(0, 3000, true);  // lo = 2,873: readable from 3,000 only
        CHECK(r.position(0) == 3000);
        check_reach(r, 0, 3000);
        CHECK(r.source(0, 3000) == kOwn);
        r.restored(0, 100, true);  // R <= 127: everything
        check_reach(r, 0, 0);
        CHECK(readable(r, 0, 100));
        CHECK(readable(r, 0, 0));
        r.fed(0, 2048, false);
        r.fed(0, 2048, false);  // p 4,196, lo 2,020
        check_reach(r, 0, 2147);
        r.restored(0, 3000, false);  // in place: lo unchanged
        CHECK(r.position(0) == 3000);
        check_reach(r, 0, 2147);
        CHECK(readable(r, 0, 3000));
        CHECK_FALSE(readable(r, 0, 3002));
        CHECK_THROWS_AS(r.restored(0, 2000, false), std::invalid_argument);  // in place below the reach
        r.reset(0);
        CHECK(r.position(0) == 0);
        check_reach(r, 0, 0);
    }

    TEST_CASE("KV: KvReach rule 2, one KV set") {
        KvReach r(1, kS, 0);
        r.fed(0, 2048, false);
        check_reach(r, 0, 0);  // e − 2,049 < 0
        CHECK(readable(r, 0, 2048));
        r.fed(0, 2048, false);
        check_reach(r, 0, 4096 - 2049);
        CHECK(r.source(0, 2048) == kOwn);
        CHECK(readable(r, 0, 4096));
        CHECK_FALSE(readable(r, 0, 4097));
        r.fed(0, 1, false);  // a decode row to 4,097
        check_reach(r, 0, 4097 - 2049);
        CHECK(readable(r, 0, 4097));
        CHECK_FALSE(readable(r, 0, 4095));  // odd, not p
        for (int i = 0; i < 4; ++i) {
            r.fed(0, 32, false);  // short steps to 4,225
        }
        check_reach(r, 0, 4225 - 2049);
        r.fed(0, 4096, false);  // a Prefill Sweep to 8,321
        check_reach(r, 0, 8321 - 2049);
    }

    TEST_CASE("KV: KvReach rule 3, a chunk at several KV sets") {
        KvReach r(4, kS, 0);
        r.fed(0, 2048, false);
        check_reach(r, 0, 0);  // the chunk ring: e − 2,048
        CHECK(r.source(0, 0) == kChunk);
        CHECK(r.source(0, 2046) == kChunk);
        CHECK(r.source(0, 2048) == kOwn);  // own ring from e − 1
        r.fed(1, 2048, false);             // Session 1's chunk takes the chunk ring
        check_reach(r, 0, 2047);
        check_reach(r, 1, 0);
        r.fed(0, 2048, false);  // p 2,048 → e 4,096: lo_c = max(1,920, 1,921, 1,920)
        check_reach(r, 0, 4096 - 2048);
        CHECK(r.source(0, 2048) == kChunk);
        CHECK(r.source(0, 4094) == kChunk);
        CHECK(r.source(0, 4096) == kOwn);
        check_reach(r, 1, 2047);  // Session 1 lost it
        r.fed(2, 2048, false);
        check_reach(r, 0, 4095);
    }

    TEST_CASE("KV: KvReach rule 4, short steps at several KV sets") {
        KvReach r(4, kS, 0);
        r.fed(0, 2048, false);
        r.fed(0, 2047, false);  // e_c 4,095, own reach 4,094
        r.fed(0, 1, false);     // to 4,096: max(e_c − 1, e − 33) = 4,094; the chunk ring still joins
        CHECK(r.source(0, 4094) == kOwn);
        CHECK(r.source(0, 4092) == kChunk);
        check_reach(r, 0, 2048);  // lo_c = max(1,920, 1,921, 1,919)
        const std::vector<std::pair<std::int64_t, std::int64_t>> steps{
            {20, 4094}, {1, 4094}, {31, 4115}, {31, 4146}, {31, 4177}, {1, 4178}};
        std::int64_t e = 4096;
        for (const auto& [rows, own] : steps) {
            r.fed(0, rows, false);
            e += rows;
            INFO("step to " << e);
            CHECK(own == std::max<std::int64_t>(4095 - 1, e - 33));
            CHECK(r.source(0, own % 2 == 0 ? own : own + 1) == kOwn);
            const std::int64_t below = own % 2 == 0 ? own - 2 : own - 1;
            CHECK((!readable(r, 0, below) || r.source(0, below) != kOwn));
        }
        // The gap: the own ring starts past e_c, so the reach is the own ring's; the chunk ring's range stays.
        check_reach(r, 0, 4178);
        CHECK(r.source(0, 4094) == kChunk);
        CHECK_FALSE(readable(r, 0, 4096));
        r.fed(2, 2048, false);  // another set's chunk: the own ring alone
        check_reach(r, 0, 4178);
        CHECK_FALSE(readable(r, 0, 4094));
    }

    TEST_CASE("KV: KvReach rule 5, a skipped chunk") {
        KvReach r(1, kS, kLag);
        r.fed(0, 2048, true);
        r.fed(0, 2048, true);  // F = 4,096
        check_reach(r, 0, 4096 + 2413);
        CHECK_FALSE(readable(r, 0, 4096));  // p itself is below the reach
        r.fed(0, 2048, false);
        check_reach(r, 0, 4096 + 2413);
        CHECK_FALSE(readable(r, 0, 6144));
        r.fed(0, 2048, false);  // p 8,192 >= F + 2,413
        check_reach(r, 0, 4096 + 2413);
        CHECK(readable(r, 0, 4096 + 2414));
        CHECK_FALSE(readable(r, 0, 4096 + 2412));

        KvReach four(4, kS, kLag);  // the chunk ring too
        four.fed(0, 2048, true);
        check_reach(four, 0, 2048 + 2413);
        four.fed(0, 2048, false);
        four.fed(0, 2048, false);  // p 6,144: own reach 6,143, chunk lo_c max(4,334, 3,969, 3,968)
        check_reach(four, 0, 2048 + 2413);
        CHECK(four.source(0, 4462) == kChunk);
    }

    TEST_CASE("KV: KvReach check refusals") {
        KvReach r(2, kS, 0);
        r.fed(0, 2048, false);
        r.fed(0, 2048, false);
        r.fed(0, 3, false);  // p 4,099
        CHECK(readable(r, 0, 4099));
        CHECK_FALSE(readable(r, 0, 4100));  // above p
        CHECK_FALSE(readable(r, 0, 4097));  // odd, not p
        CHECK_FALSE(readable(r, 0, -2));
        CHECK_THROWS_AS((void)r.source(2, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)r.source(-1, 0), std::invalid_argument);
        CHECK_THROWS_AS((void)r.position(2), std::invalid_argument);
        CHECK_THROWS_AS(r.fed(2, 1, false), std::invalid_argument);
        CHECK_FALSE(readable(r, 0, 4097));
    }
}
