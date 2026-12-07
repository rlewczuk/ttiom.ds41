// SPDX-License-Identifier: Apache-2.0
//
// TESTKIT on the real Qwen golden sets ($TTIOM_DATA_DIR/refdata-qwen4, written by DATA): the sets against the
// Epic's values, the constants against s1's files, the selections against the sets and their ceiling reports, and
// l1's sparse indexer.topk. Reads headers, manifests, ids.json and the reports, plus l1's indexer.topk rows at the
// QSA layers (~43 MB mapped). Exits 77 ("skipped: ...") while TTIOM_DATA_DIR holds no refdata-qwen4/ or DATA is
// still writing it (its SHA256SUMS lists no model/s1/ or model/l1/manifest.json yet).

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "qwen4/ceiling_report.hpp"
#include "qwen4/golden.hpp"
#include "qwen4/selection.hpp"
#include "ref_dump.hpp"
#include "test_paths.hpp"
#include "testkit_checks.hpp"

using namespace ttiom::test::qwen4;
using ttiom::test::RefDump;

namespace {

const std::filesystem::path& root() {
    static const std::filesystem::path dir = [] {
        const auto p = ttiom::test::require_path("TTIOM_DATA_DIR") / "refdata-qwen4";
        if (!std::filesystem::is_directory(p)) {
            std::cerr << "skipped: no " << p.string() << "\n";
            std::exit(77);
        }
        // DATA writes a set's line last (SetWriter.finish): skip while it is still writing s1 or l1.
        for (const char* set : {"s1", "l1"}) {
            if (!golden_listed(p, set)) {
                std::cerr << "skipped: " << p.string() << " is incomplete: its SHA256SUMS lists no model/" << set
                          << "/manifest.json\n";
                std::exit(77);
            }
        }
        return p;
    }();
    return dir;
}

const Golden& golden(const std::string& set) {
    static const Golden s1 = Golden::open("s1", root());
    static const Golden l1 = Golden::open("l1", root());
    return set == "s1" ? s1 : l1;
}

const CeilingReport& report(const std::string& set) {
    static const CeilingReport s1 = CeilingReport::open("s1", root());
    static const CeilingReport l1 = CeilingReport::open("l1", root());
    return set == "s1" ? s1 : l1;
}

std::filesystem::path s1_file(int layer) {
    char name[32];
    std::snprintf(name, sizeof name, layer == kTop ? "top.safetensors" : "L%02d.safetensors", layer);
    return root() / "model" / "s1" / "prefill" / name;
}

bool has(const RefDump& f, const std::string& point) {
    for (const std::string& n : f.names()) {
        if (n == point) {
            return true;
        }
    }
    return false;
}

using Calls = std::vector<std::pair<std::int64_t, std::int64_t>>;

}  // namespace

TEST_SUITE("golden") {
    TEST_CASE("s1 and l1 hold the Epic's sizes, calls, states and s1's eos at 63") {
        const Golden& s1 = golden("s1");
        CHECK(s1.n_tokens() == 96);
        CHECK(s1.n_decode() == 8);
        CHECK(s1.calls() == Calls{{0, 64}, {64, 96}});
        CHECK(s1.state_at() == std::vector<std::int64_t>{64, 96, 104});
        CHECK(s1.tokens().at(63) == 248044);
        const Golden& l1 = golden("l1");
        CHECK(l1.n_tokens() == 2560);
        CHECK(l1.n_decode() == 8);
        CHECK(l1.calls() == Calls{{0, 2048}, {2048, 2496}, {2496, 2560}});
        CHECK(l1.state_at() == std::vector<std::int64_t>{2048, 2496, 2560, 2568});
        CHECK(report("s1").spec() == report("l1").spec());
    }

    TEST_CASE("the constants against s1's files") {
        CHECK_FALSE(std::filesystem::exists(s1_file(kLayers)));
        for (int layer = 0; layer < kLayers; ++layer) {
            CAPTURE(layer);
            const RefDump f = RefDump::open(s1_file(layer));
            const bool qsa = std::find(kQsaLayers.begin(), kQsaLayers.end(), layer) != kQsaLayers.end();
            CHECK(has(f, "qsa.k") == qsa);
            CHECK(has(f, "engram.out") == (layer == kEngramLayer));
            CHECK(f.shape("in") == std::vector<std::int64_t>{96, kHc * kDim});
            CHECK(f.shape("attn.x") == std::vector<std::int64_t>{96, kDim});
            CHECK(f.shape("router.logits") == std::vector<std::int64_t>{96, kExperts});
            CHECK(f.shape("router.picks") == std::vector<std::int64_t>{96, kPicks});
            // indexer.topk is an `all` point: s1 holds it at the QSA layers of its `all` rule only.
            const bool topk = qsa && (layer == 3 || layer == 7 || layer == 39);
            CHECK(has(f, "indexer.topk") == topk);
            if (has(f, "indexer.topk")) {
                CHECK(f.shape("indexer.topk") == std::vector<std::int64_t>{96, kBudget + 3});
            }
        }
        const RefDump top = RefDump::open(s1_file(kTop));
        CHECK(top.shape("logits") == std::vector<std::int64_t>{96, kVocab});
        CHECK(top.shape("final.x") == std::vector<std::int64_t>{96, kDim});
    }

    TEST_CASE("every selection run lies in its set, with the points and bounds it compares") {
        for (const Selection* sel : {&qwen4_fast(), &qwen4_full()}) {
            for (const Run& run : sel->runs) {
                CAPTURE(sel->name);
                checks::check_run(golden(run.set), report(run.set), run);
            }
        }
    }

    TEST_CASE("l1's QSA selection is sparse from position 2,051 on") {
        for (int layer : kQsaLayers) {
            checks::check_sparse_topk(golden("l1"), layer, 2051, kBudget, kBlock);
        }
    }
}
