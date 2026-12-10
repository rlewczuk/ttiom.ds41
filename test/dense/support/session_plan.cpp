// SPDX-License-Identifier: Apache-2.0

#include "session_plan.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>

namespace ttiom::test::dense {

namespace {

using ttiom::dense::Logits;
using ttiom::dense::Mode;

const char* name(Mode m) {
    switch (m) {
        case Mode::Decode: return "Decode";
        case Mode::Score: return "Score";
        case Mode::Prefill: return "Prefill";
    }
    return "?";
}

std::string describe(const LogitRows& r) {
    return std::format(
        "step {}, S{} {} [{}, {})", r.step, r.part.session, name(r.part.mode), r.first, r.first + r.rows);
}

// The parts of a step entry whose rows logits() returns, in row order, with their (first position, rows).
struct Returned {
    const Part* part;
    std::int64_t first, rows;
};
std::vector<Returned> returned(const Plan::Entry& e) {
    std::vector<Returned> out;
    if (e.logits == Logits::Last) {
        const Part& p = e.parts.back();
        out.push_back({&p, p.first + p.rows - 1, 1});
    } else if (e.logits == Logits::All) {
        for (const Part& p : e.parts) {
            if (p.marked) {
                out.push_back({&p, p.first, p.rows});
            }
        }
    }
    return out;
}

std::vector<const Plan::Entry*> step_entries(const Plan& plan) {
    std::vector<const Plan::Entry*> out;
    const std::span<const Plan::Entry> entries = plan.entries();
    for (std::size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].reset) {
            out.push_back(entries.data() + i);
        }
    }
    return out;
}

}  // namespace

Plan& Plan::step(std::vector<Part> parts, Logits logits) {
    if (parts.empty()) {
        throw std::invalid_argument("Plan::step: no parts");
    }
    Entry e{.parts = std::move(parts), .logits = logits};
    bool unmarked = false;
    for (const Part& p : e.parts) {
        unmarked = unmarked || !p.marked;
        for (int i = 0; i < p.rows; ++i) {
            e.tokens.push_back(tokens_(p.stream < 0 ? p.session : p.stream, p.first + i));
            e.sessions.push_back(p.session);
            e.positions.push_back(p.first + i);
            e.modes.push_back(p.mode);
        }
    }
    if (logits == Logits::All && unmarked) {
        for (const Part& p : e.parts) {
            e.logit_rows.insert(e.logit_rows.end(), static_cast<std::size_t>(p.rows), p.marked ? 1 : 0);
        }
    }
    entries_.push_back(std::move(e));
    return *this;
}

Plan& Plan::reset(int session) {
    entries_.push_back({.reset = session});
    return *this;
}

std::vector<ttiom::dense::Step> Plan::steps() const {
    std::vector<ttiom::dense::Step> out;
    for (const Entry* e : step_entries(*this)) {
        out.push_back(ttiom::dense::Step{
            .mode = e->modes.front(),
            .tokens = e->tokens,
            .start_pos = e->positions.front(),
            .logits = e->logits,
            .sessions = e->sessions,
            .positions = e->positions,
            .modes = e->modes,
            .logit_rows = e->logit_rows});
    }
    return out;
}

std::vector<int> Plan::resets_before(std::size_t step) const {
    std::vector<int> out;
    std::size_t at = 0;
    for (const Entry& e : entries_) {
        if (e.reset) {
            if (at == step) {
                out.push_back(*e.reset);
            }
        } else if (++at > step) {
            break;
        }
    }
    return out;
}

std::int64_t Plan::logit_rows_of(int session) const {
    std::int64_t n = 0;
    for (const Entry* e : step_entries(*this)) {
        for (const Returned& r : returned(*e)) {
            n += r.part->session == session ? r.rows : 0;
        }
    }
    return n;
}

Plan Plan::alone(int session, int slot) const {
    Plan out(tokens_);
    for (const Entry& e : entries_) {
        if (e.reset) {
            if (*e.reset == session) {
                out.reset(slot);
            }
            continue;
        }
        std::vector<Part> parts;
        for (Part p : e.parts) {
            if (p.session == session) {
                p.stream = p.stream < 0 ? session : p.stream;
                p.session = slot;
                parts.push_back(p);
            }
        }
        if (parts.empty()) {
            continue;
        }
        const bool marked = std::any_of(parts.begin(), parts.end(), [](const Part& p) { return p.marked; });
        Logits logits = e.logits;
        if (logits == Logits::All && !marked) {
            logits = Logits::None;
        }
        out.step(std::move(parts), logits);
    }
    return out;
}

std::int64_t Record::rows_of(int session) const {
    std::int64_t n = 0;
    if (const auto it = sessions.find(session); it != sessions.end()) {
        for (const LogitRows& r : it->second) {
            n += r.rows;
        }
    }
    return n;
}

void record_step(ttiom::dense::LayerStack& stack, const Plan& plan, std::size_t step, Record& record) {
    const Plan::Entry& e = *step_entries(plan).at(step);
    const std::vector<Returned> parts = returned(e);
    if (parts.empty()) {
        return;
    }
    std::int64_t rows = 0;
    for (const Returned& r : parts) {
        rows += r.rows;
    }
    REQUIRE(rows > 0);
    const std::span<const float> logits = stack.logits();
    REQUIRE(logits.size() % static_cast<std::size_t>(rows) == 0);
    const std::size_t vocab = logits.size() / static_cast<std::size_t>(rows);
    std::size_t at = 0;
    for (const Returned& r : parts) {
        LogitRows out{.step = step, .part = *r.part, .first = r.first, .rows = r.rows};
        out.bits.resize(static_cast<std::size_t>(r.rows) * vocab);
        std::memcpy(out.bits.data(), logits.data() + at, out.bits.size() * sizeof(float));
        at += out.bits.size();
        record.sessions[r.part->session].push_back(std::move(out));
    }
}

Record run(
    ttiom::dense::LayerStack& stack,
    const Plan& plan,
    const std::function<void(std::size_t)>& after,
    const std::function<void(int)>& reset) {
    Record record;
    const std::vector<ttiom::dense::Step> steps = plan.steps();
    std::size_t i = 0;
    for (const Plan::Entry& e : plan.entries()) {
        if (e.reset) {
            if (reset) {
                reset(*e.reset);
            } else {
                stack.reset(*e.reset);
            }
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        stack.run(steps.at(i));
        if (e.logits != Logits::None) {
            stack.logits();
        }
        record.step_ms.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        record_step(stack, plan, i, record);
        if (after) {
            after(i);
        }
        ++i;
    }
    return record;
}

void expect_equal(const Record& a, int session_a, const Record& b, int session_b) {
    static const std::vector<LogitRows> none;
    const auto rows = [](const Record& r, int s) -> const std::vector<LogitRows>& {
        const auto it = r.sessions.find(s);
        return it == r.sessions.end() ? none : it->second;
    };
    const std::vector<LogitRows>& x = rows(a, session_a);
    const std::vector<LogitRows>& y = rows(b, session_b);
    REQUIRE(x.size() == y.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        INFO(describe(x[i]) << " against " << describe(y[i]));
        REQUIRE(x[i].first == y[i].first);
        REQUIRE(x[i].rows == y[i].rows);
        REQUIRE(x[i].bits.size() == y[i].bits.size());
        const auto diff = std::mismatch(x[i].bits.begin(), x[i].bits.end(), y[i].bits.begin());
        if (diff.first != x[i].bits.end()) {
            const auto at = static_cast<std::size_t>(diff.first - x[i].bits.begin());
            const std::size_t vocab = x[i].bits.size() / static_cast<std::size_t>(x[i].rows);
            FAIL_CHECK("logits differ first at row " << at / vocab << ", element " << at % vocab);
        }
    }
}

}  // namespace ttiom::test::dense
