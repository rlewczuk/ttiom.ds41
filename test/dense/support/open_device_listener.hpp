// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include <chrono>
#include <cstring>
#include <exception>
#include <iostream>

#include "device_fixture.hpp"

namespace ttiom::test::dense {

// Opens device() in test_case_start of the binary's first case of suite `device`, and logs "device open X s" (or
// "device open failed: …"). The device then opens before that case's timer starts (doctest starts it after every
// listener's test_case_start; priority 0 comes before TestTimes' write snapshot), so no case's time holds the open.
// Host suites open nothing, and -ltc runs no case. A binary that wants it registers it itself:
//   DOCTEST_REGISTER_LISTENER("<name>", 0, ttiom::test::dense::OpenDeviceBeforeFirstDeviceCase);
// Not registered in device_fixture.cpp: that would open the device early in every binary that links device().
struct OpenDeviceBeforeFirstDeviceCase : doctest::IReporter {
    bool tried = false;
    explicit OpenDeviceBeforeFirstDeviceCase(const doctest::ContextOptions&) {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override {}
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_start(const doctest::TestCaseData& in) override {
        if (tried || std::strcmp(in.m_test_suite, "device") != 0) {
            return;
        }
        tried = true;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            (void)device();
        } catch (const std::exception& e) {  // the case's own device() call fails with it
            std::clog << "device open failed: " << e.what() << "\n";
            return;
        }
        std::clog << "device open " << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()
                  << " s\n";
    }
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_end(const doctest::CurrentTestCaseStats&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}
};

}  // namespace ttiom::test::dense
