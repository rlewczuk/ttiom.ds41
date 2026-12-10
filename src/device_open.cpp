// SPDX-License-Identifier: Apache-2.0

#include "device_open.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace ttiom::detail {

struct OpenDeadline::Watchdog {
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;
    std::thread thread;
};

OpenDeadline::OpenDeadline() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read before the open starts any thread of its own
    const char* env = std::getenv("TTIOM_DEVICE_OPEN_TIMEOUT");
    if (env == nullptr || *env == '\0') {
        return;
    }
    const std::string_view text(env);
    int seconds = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), seconds);
    if (error != std::errc{} || end != text.data() + text.size() || seconds <= 0) {
        throw std::invalid_argument(
            "TTIOM_DEVICE_OPEN_TIMEOUT: '" + std::string(text) + "' is not a positive number of seconds");
    }
    const char* hung = std::getenv("TTIOM_DEVICE_OPEN_HUNG");  // NOLINT(concurrency-mt-unsafe): as above
    std::string hung_path = hung == nullptr ? "" : hung;

    watchdog_ = std::make_unique<Watchdog>();
    watchdog_->thread = std::thread([w = watchdog_.get(), seconds, hung_path = std::move(hung_path)] {
        std::unique_lock lock(w->mutex);
        if (w->cv.wait_for(lock, std::chrono::seconds(seconds), [w] { return w->done; })) {
            return;
        }
        std::fprintf(stderr, "ttiom: device open did not return in %d s\n", seconds);
        std::fflush(stderr);
        if (!hung_path.empty()) {
            const int fd = ::open(hung_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (fd >= 0) {
                ::close(fd);
            }
        }
        std::_Exit(124);
    });
}

OpenDeadline::~OpenDeadline() {
    if (!watchdog_) {
        return;
    }
    {
        const std::lock_guard lock(watchdog_->mutex);
        watchdog_->done = true;
    }
    watchdog_->cv.notify_one();
    watchdog_->thread.join();
}

}  // namespace ttiom::detail
