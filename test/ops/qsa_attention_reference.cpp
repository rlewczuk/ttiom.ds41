// SPDX-License-Identifier: Apache-2.0

#include "qsa_attention_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

#include "act_quant.hpp"

namespace ttiom::test::qsa {

namespace {

void check_size(const char* name, std::size_t got, std::size_t want) {
    if (got != want) {
        throw std::invalid_argument(
            std::string("qsa_reference: ") + name + " has " + std::to_string(got) + " values, not " +
            std::to_string(want));
    }
}

// k distinct values of [0, range) in seeded random order (Floyd's sampling, then a shuffle).
std::vector<std::uint32_t> distinct(std::mt19937& rng, std::uint32_t range, std::uint32_t k) {
    std::unordered_set<std::uint32_t> chosen;
    std::vector<std::uint32_t> out;
    out.reserve(k);
    for (std::uint32_t j = range - k; j < range; ++j) {
        const std::uint32_t t = std::uniform_int_distribution<std::uint32_t>(0, j)(rng);
        const std::uint32_t pick = chosen.insert(t).second ? t : j;
        chosen.insert(pick);
        out.push_back(pick);
    }
    std::shuffle(out.begin(), out.end(), rng);
    return out;
}

}  // namespace

std::uint32_t valid_entries(std::span<const std::uint32_t> list_row) {
    return static_cast<std::uint32_t>(std::find(list_row.begin(), list_row.end(), kSkipRow) - list_row.begin());
}

void qsa_reference(
    int rows,
    int units,
    int seq,
    int list_len,
    std::span<const double> q,
    std::span<const double> k,
    std::span<const double> v,
    std::span<const std::uint32_t> list,
    double scale,
    std::span<double> out) {
    if (rows < 0 || units < 0 || seq < 0 || list_len < 0) {
        throw std::invalid_argument("qsa_reference: a negative size");
    }
    const auto r_n = static_cast<std::size_t>(rows);
    const auto kv_rows = static_cast<std::size_t>(units) * static_cast<std::size_t>(seq);
    check_size("q", q.size(), kQHeads * r_n * kHeadDim);
    check_size("k", k.size(), kv_rows * kKvHeads * kHeadDim);
    check_size("v", v.size(), kv_rows * kKvHeads * kHeadDim);
    check_size("list", list.size(), r_n * static_cast<std::size_t>(list_len));
    check_size("out", out.size(), r_n * kOutWidth);
    const auto s_n = static_cast<std::size_t>(seq);
    // Row s of KV head g of unit u: ((u·2 + g)·S + s)·256.
    auto kv_at = [&](std::uint32_t entry, int g) {
        return ((((entry / s_n) * kKvHeads) + static_cast<std::size_t>(g)) * s_n + (entry % s_n)) * kHeadDim;
    };
    std::vector<double> z;
    for (std::size_t r = 0; r < r_n; ++r) {
        const auto row = list.subspan(r * static_cast<std::size_t>(list_len), static_cast<std::size_t>(list_len));
        const std::uint32_t n = valid_entries(row);
        for (std::uint32_t j = 0; j < n; ++j) {
            if (row[j] >= kv_rows) {
                throw std::invalid_argument(
                    "qsa_reference: list[" + std::to_string(r) + ", " + std::to_string(j) +
                    "] = " + std::to_string(row[j]) + " >= U·S = " + std::to_string(kv_rows));
            }
        }
        for (int h = 0; h < kQHeads; ++h) {
            const int g = h / (kQHeads / kKvHeads);
            const double* qr = &q[((static_cast<std::size_t>(h) * r_n) + r) * kHeadDim];
            double* o = &out[(r * kOutWidth) + (static_cast<std::size_t>(h) * kHeadDim)];
            std::fill(o, o + kHeadDim, 0.0);
            if (n == 0) {
                continue;
            }
            z.assign(n, 0.0);
            double max = -std::numeric_limits<double>::infinity();
            for (std::uint32_t j = 0; j < n; ++j) {
                const double* kr = &k[kv_at(row[j], g)];
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) {
                    dot += qr[d] * kr[d];
                }
                z[j] = scale * dot;
                max = std::max(max, z[j]);
            }
            double sum = 0.0;
            for (double& e : z) {
                e = std::exp(e - max);
                sum += e;
            }
            for (std::uint32_t j = 0; j < n; ++j) {
                const double w = z[j] / sum;
                const double* vr = &v[kv_at(row[j], g)];
                for (int d = 0; d < kHeadDim; ++d) {
                    o[d] += w * vr[d];
                }
            }
        }
    }
}

std::vector<double> reference_rows(
    int rows,
    int units,
    int seq,
    int list_len,
    std::span<const float> q,
    std::span<const float> k,
    std::span<const float> v,
    std::span<const std::uint32_t> list,
    double scale) {
    if (rows < 0 || units < 0 || seq < 0 || list_len < 0) {
        throw std::invalid_argument("reference_rows: a negative size");
    }
    const auto r_n = static_cast<std::size_t>(rows);
    const auto l_n = static_cast<std::size_t>(list_len);
    const auto s_n = static_cast<std::size_t>(seq);
    const std::size_t kv_rows = static_cast<std::size_t>(units) * s_n;
    check_size("q", q.size(), kQHeads * r_n * kHeadDim);
    check_size("k", k.size(), kv_rows * kKvHeads * kHeadDim);
    check_size("v", v.size(), kv_rows * kKvHeads * kHeadDim);
    check_size("list", list.size(), r_n * l_n);
    std::vector<double> out(r_n * kOutWidth);
    const std::size_t threads =
        std::max<std::size_t>(1, std::min<std::size_t>(std::thread::hardware_concurrency(), r_n));
    const std::size_t block = (r_n + threads - 1) / threads;
    auto run = [&](std::size_t first, std::size_t count) {
        // The block's distinct valid entries, ascending; entry e becomes compact row index(e).
        std::vector<std::uint32_t> entries;
        for (std::size_t r = first; r < first + count; ++r) {
            const auto row = list.subspan(r * l_n, l_n);
            const std::uint32_t n = valid_entries(row);
            for (std::uint32_t j = 0; j < n; ++j) {
                if (row[j] >= kv_rows) {
                    throw std::invalid_argument(
                        "reference_rows: list[" + std::to_string(r) + ", " + std::to_string(j) +
                        "] = " + std::to_string(row[j]) + " >= U·S = " + std::to_string(kv_rows));
                }
            }
            entries.insert(entries.end(), row.begin(), row.begin() + n);
        }
        std::sort(entries.begin(), entries.end());
        entries.erase(std::unique(entries.begin(), entries.end()), entries.end());
        const std::size_t seq_c = std::max<std::size_t>(32, (entries.size() + 31) / 32 * 32);
        std::vector<double> kc(kKvHeads * seq_c * kHeadDim, 0.0), vc(kc.size(), 0.0);
        for (std::size_t i = 0; i < entries.size(); ++i) {
            const std::size_t e = entries[i];
            for (std::size_t g = 0; g < kKvHeads; ++g) {
                const std::size_t from = ((((e / s_n) * kKvHeads) + g) * s_n + (e % s_n)) * kHeadDim;
                const std::size_t to = ((g * seq_c) + i) * kHeadDim;
                std::copy_n(
                    k.begin() + static_cast<std::ptrdiff_t>(from),
                    kHeadDim,
                    kc.begin() + static_cast<std::ptrdiff_t>(to));
                std::copy_n(
                    v.begin() + static_cast<std::ptrdiff_t>(from),
                    kHeadDim,
                    vc.begin() + static_cast<std::ptrdiff_t>(to));
            }
        }
        std::vector<double> qc(kQHeads * count * kHeadDim);
        for (std::size_t h = 0; h < kQHeads; ++h) {
            std::copy_n(
                q.begin() + static_cast<std::ptrdiff_t>(((h * r_n) + first) * kHeadDim),
                count * kHeadDim,
                qc.begin() + static_cast<std::ptrdiff_t>(h * count * kHeadDim));
        }
        std::vector<std::uint32_t> lc(
            list.begin() + static_cast<std::ptrdiff_t>(first * l_n),
            list.begin() + static_cast<std::ptrdiff_t>((first + count) * l_n));
        for (std::uint32_t& e : lc) {
            if (e != kSkipRow) {
                e = static_cast<std::uint32_t>(std::lower_bound(entries.begin(), entries.end(), e) - entries.begin());
            }
        }
        qsa_reference(
            static_cast<int>(count),
            1,
            static_cast<int>(seq_c),
            list_len,
            qc,
            kc,
            vc,
            lc,
            scale,
            std::span(out).subspan(first * kOutWidth, count * kOutWidth));
    };
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(threads);
    for (std::size_t t = 0; t < threads; ++t) {
        const std::size_t first = t * block;
        if (first >= r_n) {
            break;
        }
        pool.emplace_back([&, t, first] {
            try {
                run(first, std::min(block, r_n - first));
            } catch (...) {
                errors[t] = std::current_exception();
            }
        });
    }
    for (std::thread& th : pool) {
        th.join();
    }
    for (const std::exception_ptr& e : errors) {
        if (e) {
            std::rethrow_exception(e);
        }
    }
    return out;
}

std::vector<std::uint32_t> qsa_list(std::span<const RowPicks> rows, std::uint32_t list_len) {
    if (list_len == 0) {
        std::size_t k_max = 0;
        for (const RowPicks& r : rows) {
            k_max = std::max(k_max, r.picks.size());
        }
        list_len = static_cast<std::uint32_t>((4 * k_max) + 4);
    }
    std::vector<std::uint32_t> list(rows.size() * list_len, kSkipRow);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const RowPicks& row = rows[r];
        if (row.tc > 3) {
            throw std::invalid_argument("qsa_list: row " + std::to_string(r) + " has tc = " + std::to_string(row.tc));
        }
        if ((4 * row.picks.size()) + row.tc > list_len) {
            throw std::invalid_argument(
                "qsa_list: row " + std::to_string(r) + "'s entries do not fit L = " + std::to_string(list_len));
        }
        std::uint32_t* out = &list[r * list_len];
        for (const std::uint32_t b : row.picks) {
            for (std::uint32_t j = 0; j < 4; ++j) {
                *out++ = (4 * b) + j;
            }
        }
        for (std::uint32_t j = 0; j < row.tc; ++j) {
            *out++ = (4 * row.tb) + j;
        }
    }
    return list;
}

RowPicks region_picks(std::uint32_t seed, std::uint32_t base, std::uint32_t span, std::uint32_t n) {
    if (base % 4 != 0 || span % 4 != 0) {
        throw std::invalid_argument("region_picks: base and span must be multiples of 4");
    }
    const std::uint32_t blocks = span / 4;
    const std::uint32_t tc = n % 4;
    const std::uint32_t need = (n / 4) + (tc != 0 ? 1 : 0);
    if (need > blocks) {
        throw std::invalid_argument(
            "region_picks: " + std::to_string(n) + " entries do not fit " + std::to_string(span) + " rows");
    }
    std::mt19937 rng(seed);
    std::vector<std::uint32_t> ids = distinct(rng, blocks, need);
    for (std::uint32_t& b : ids) {
        b += base / 4;
    }
    RowPicks row{.picks = ids, .tb = 0, .tc = tc};
    if (tc != 0) {
        row.tb = row.picks.back();
        row.picks.pop_back();
    }
    return row;
}

std::vector<RowPicks> causal_lists(
    std::uint32_t seed, std::uint32_t rows, std::uint32_t first_pos, std::uint32_t base, std::uint32_t k_max) {
    if (base % 4 != 0) {
        throw std::invalid_argument("causal_lists: base " + std::to_string(base) + " is not a multiple of 4");
    }
    std::mt19937 rng(seed);
    std::vector<RowPicks> out;
    out.reserve(rows);
    for (std::uint32_t i = 0; i < rows; ++i) {
        const std::uint32_t p = first_pos + i;
        const std::uint32_t tb = (p + 1) / 4;
        RowPicks row{.picks = distinct(rng, tb, std::min(k_max, tb)), .tb = tb + (base / 4), .tc = (p + 1) % 4};
        for (std::uint32_t& b : row.picks) {
            b += base / 4;
        }
        out.push_back(std::move(row));
    }
    return out;
}

void fill(std::uint32_t seed, std::span<float> values, float lo, float hi, bool bf16_exact) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : values) {
        x = dist(rng);
        if (bf16_exact) {
            x = devexp::round_bf16(x);
        }
    }
}

double row_rel_l2(std::span<const double> want, std::span<const float> got, int row) {
    const auto at = static_cast<std::size_t>(row) * kOutWidth;
    if (want.size() < at + kOutWidth || got.size() < at + kOutWidth) {
        throw std::invalid_argument("row_rel_l2: row " + std::to_string(row) + " is past the arrays");
    }
    double diff = 0.0;
    double norm = 0.0;
    for (std::size_t i = at; i < at + kOutWidth; ++i) {
        const double d = static_cast<double>(got[i]) - want[i];
        diff += d * d;
        norm += want[i] * want[i];
    }
    return norm == 0.0 ? std::sqrt(diff) : std::sqrt(diff / norm);
}

}  // namespace ttiom::test::qsa
