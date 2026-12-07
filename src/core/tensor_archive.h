// Reader for the NeDO tensor archive format (.nta fixtures, .nedow weights).
// The byte layout is documented in tools/reference/nta.py.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "status.h"

namespace nedo {

enum class DType : uint8_t { Float32 = 1, Int32 = 2 };

struct Tensor {
  DType dtype = DType::Float32;
  std::vector<uint32_t> shape;
  std::vector<float> f32;   // populated when dtype == Float32
  std::vector<int32_t> i32; // populated when dtype == Int32

  [[nodiscard]] size_t size() const;
  [[nodiscard]] size_t dim(size_t axis) const { return axis < shape.size() ? shape[axis] : 1; }
};

class TensorArchive {
public:
  Status parse(const uint8_t *data, size_t size);
  Status load_file(const std::string &path);

  [[nodiscard]] bool has(const std::string &name) const { return tensors_.count(name) != 0; }
  // Returns nullptr if missing.
  [[nodiscard]] const Tensor *find(const std::string &name) const;
  [[nodiscard]] const std::map<std::string, Tensor> &tensors() const { return tensors_; }

private:
  std::map<std::string, Tensor> tensors_;
};

uint32_t crc32(const uint8_t *data, size_t size);

} // namespace nedo
