// SPDX-License-Identifier: Apache-2.0

// A deadline on a tt-metal device open, for the test guard (cmake/ttiom-test-guard.sh). Internal; the open sites
// (Device::Device, dense::open_device) and the host tests include it.

#pragma once

#include <memory>
#include <utility>

namespace ttiom::detail {

// While alive, ends the process when TTIOM_DEVICE_OPEN_TIMEOUT (seconds, a positive integer) passes: it prints
// "ttiom: device open did not return in N s" to stderr, creates the file TTIOM_DEVICE_OPEN_HUNG names (when set), so a
// parent that does not see the exit code (pytest over an engine subprocess) still learns of it, and calls
// std::_Exit(124). The board/UMD can hang at an open for longer than a test's timeout (UMD waits up to 300-900 s);
// this ends it early, and the guard then resets the device and reruns the test. Unset or empty: does nothing (no
// thread), as in production. A value that is not a positive integer throws std::invalid_argument.
class OpenDeadline {
public:
    OpenDeadline();
    ~OpenDeadline();
    OpenDeadline(const OpenDeadline&) = delete;
    OpenDeadline& operator=(const OpenDeadline&) = delete;
    OpenDeadline(OpenDeadline&&) = delete;
    OpenDeadline& operator=(OpenDeadline&&) = delete;

private:
    struct Watchdog;
    std::unique_ptr<Watchdog> watchdog_;
};

// Calls open() under an OpenDeadline: returns its value or passes on its exception.
template <class Open>
decltype(auto) open_with_deadline(Open&& open) {
    const OpenDeadline deadline;
    return std::forward<Open>(open)();
}

}  // namespace ttiom::detail
