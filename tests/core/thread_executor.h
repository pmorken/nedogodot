// std::thread-based executor for exercising nedo::Parallel in tests.
#pragma once

#include <atomic>
#include <thread>
#include <vector>

#include "parallel.h"

namespace nedo::test {

inline Parallel thread_parallel(size_t min_chunk = 4) {
  return Parallel(
      [](size_t chunks, const std::function<void(size_t)> &task) {
        std::atomic<size_t> next{0};
        const unsigned workers = std::max(2U, std::thread::hardware_concurrency());
        std::vector<std::thread> threads;
        for (unsigned t = 0; t < workers; ++t) {
          threads.emplace_back([&] {
            for (size_t c = next++; c < chunks; c = next++) {
              task(c);
            }
          });
        }
        for (auto &th : threads) {
          th.join();
        }
      },
      min_chunk);
}

} // namespace nedo::test
