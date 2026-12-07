#include "godot_parallel.h"

#include <cstdint>

#include <godot_cpp/classes/worker_thread_pool.hpp>
#include <godot_cpp/variant/callable_method_pointer.hpp>

namespace godot {

namespace {

using Task = std::function<void(size_t)>;

// WorkerThreadPool calls this with the element index followed by the bound context pointer.
void run_chunk(uint32_t index, uint64_t task_address) {
  const auto *task = reinterpret_cast<const Task *>(static_cast<uintptr_t>(task_address));
  (*task)(index);
}

} // namespace

nedo::Parallel make_worker_pool_parallel(size_t min_chunk) {
  return nedo::Parallel(
      [](size_t chunks, const Task &task) {
        WorkerThreadPool *pool = WorkerThreadPool::get_singleton();
        const auto address = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&task));
        const Callable callable = callable_mp_static(&run_chunk).bind(address);
        const int64_t group = pool->add_group_task(callable, static_cast<int32_t>(chunks), -1, true);
        pool->wait_for_group_task_completion(group);
      },
      min_chunk);
}

} // namespace godot
