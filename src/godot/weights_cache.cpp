#include "weights_cache.h"

#include <map>
#include <mutex>
#include <string>

#include <godot_cpp/classes/file_access.hpp>

#include "tensor_archive.h"

namespace godot {

std::shared_ptr<const nedo::NetworkWeights> load_weights_cached(const String &path, String &error) {
  static std::mutex mutex;
  static std::map<std::string, std::weak_ptr<const nedo::NetworkWeights>> cache;
  const std::string key(path.utf8().get_data());
  const std::lock_guard<std::mutex> lock(mutex);
  if (auto cached = cache[key].lock()) {
    return cached;
  }
  if (!FileAccess::file_exists(path)) {
    error = "weights file not found: " + path;
    return nullptr;
  }
  const PackedByteArray bytes = FileAccess::get_file_as_bytes(path);
  nedo::TensorArchive archive;
  nedo::Status status = archive.parse(bytes.ptr(), static_cast<size_t>(bytes.size()));
  auto weights = std::make_shared<nedo::NetworkWeights>();
  if (status.ok()) {
    status = weights->load(archive);
  }
  if (!status.ok()) {
    error = String::utf8(status.message().c_str());
    return nullptr;
  }
  cache[key] = weights;
  return weights;
}

} // namespace godot
