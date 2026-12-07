// nedo::Parallel executor backed by Godot's WorkerThreadPool.
#pragma once

#include "parallel.h"

namespace godot {

// Returns an executor that spreads chunks over WorkerThreadPool and blocks until all finish.
nedo::Parallel make_worker_pool_parallel(size_t min_chunk = 64);

} // namespace godot
