// Parallel-for hook for the core. The core stays free of threading dependencies: callers
// (the Godot bindings, tests) supply an executor; the default runs serially.
#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>

namespace nedo {

// Splits [0, count) into chunks and runs body(begin, end) for each, possibly concurrently.
// Bodies must only write to disjoint data for their own range.
using RangeBody = std::function<void(size_t begin, size_t end)>;
using Executor = std::function<void(size_t chunks, const std::function<void(size_t chunk)> &task)>;

class Parallel {
public:
  Parallel() = default;
  explicit Parallel(Executor executor, size_t min_chunk = 64) : executor_(std::move(executor)), min_chunk_(min_chunk) {}

  void for_range(size_t count, const RangeBody &body) const {
    if (count == 0) {
      return;
    }
    if (!executor_ || count <= min_chunk_) {
      body(0, count);
      return;
    }
    const size_t chunks = std::min<size_t>((count + min_chunk_ - 1) / min_chunk_, 256);
    const size_t per_chunk = (count + chunks - 1) / chunks;
    executor_(chunks, [&](size_t chunk) {
      const size_t begin = chunk * per_chunk;
      const size_t end = std::min(count, begin + per_chunk);
      if (begin < end) {
        body(begin, end);
      }
    });
  }

  [[nodiscard]] bool is_serial() const { return !executor_; }

private:
  Executor executor_;
  size_t min_chunk_ = 64;
};

} // namespace nedo
