// Shared, lazily loaded network weights keyed by resource path.
#pragma once

#include <memory>

#include <godot_cpp/variant/string.hpp>

#include "network.h"

namespace godot {

// Returns the weights for `path`, loading them on first use. On failure returns null and sets `error`.
std::shared_ptr<const nedo::NetworkWeights> load_weights_cached(const String &path, String &error);

} // namespace godot
