// SPDX-License-Identifier: Apache-2.0

#include "host/coded_pack_form.hpp"

#include <stdexcept>
#include <string>

#include "host/cpu_features.hpp"

namespace ttiom::host::detail {

namespace {

// n with thousands grouped: 5,120.
std::string grouped(int n) {
    std::string s = std::to_string(n);
    for (auto at = static_cast<std::ptrdiff_t>(s.size()) - 3; at > 0; at -= 3) {
        s.insert(static_cast<std::size_t>(at), ",");
    }
    return s;
}

}  // namespace

CodedPackForm::CodedPackForm(const CodedPack& pack, const char* who) : pack_(pack) { require_mxfp4_cpu_features(who); }

FileRange CodedPackForm::locate(int layer, int expert) const {
    const FileRange& r = pack_.expert(layer, expert).bytes;
    return {static_cast<std::uint32_t>(reader::Pack::coded), r.offset, r.size};
}

std::uint64_t CodedPackForm::slot_bytes(int layer, int expert) const {
    return (locate(layer, expert).size + 4095) / 4096 * 4096;
}

void CodedPackForm::check_regions(
    int dim, int inter, std::size_t stride, std::size_t record_bytes, const char* who) const {
    const auto d32 = static_cast<std::uint32_t>(dim), i32 = static_cast<std::uint32_t>(inter);
    const std::uint32_t shapes[3][2] = {{i32, d32}, {i32, d32}, {d32, i32}};  // n, k
    for (int l = 0; l < pack_.layers(); ++l) {
        for (int e = 0; e < pack_.experts(); ++e) {
            const CodedExpert& x = pack_.expert(l, e);
            bool fits = x.bytes.size == record_bytes;
            for (int m = 0; m < 3; ++m) {
                const CodedMatrix& t = x.matrices[static_cast<std::size_t>(m)];
                fits = fits && t.n == shapes[m][0] && t.k == shapes[m][1] &&
                       t.bytes.offset == x.bytes.offset + static_cast<std::uint64_t>(m) * stride;
            }
            if (!fits) {
                const CodedMatrix& g = x.matrices[0];
                const std::string d = grouped(dim), i = grouped(inter);
                throw std::invalid_argument(
                    std::string(who) + ": layer " + std::to_string(l) + " expert " + std::to_string(e) +
                    "'s gate is [" + std::to_string(g.n) + ", " + std::to_string(g.k) +
                    "]: the kernel needs gate and up [" + i + ", " + d + "] and down [" + d + ", " + i + "] (" + d +
                    " × " + i + "), " + std::to_string(stride) + " B apart (its region " +
                    std::to_string(x.bytes.size) + " B, its matrices at +" +
                    std::to_string(x.matrices[1].bytes.offset - x.bytes.offset) + " and +" +
                    std::to_string(x.matrices[2].bytes.offset - x.bytes.offset) + ")");
            }
        }
    }
}

}  // namespace ttiom::host::detail
