#include "tensor_archive.h"

#include <array>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>

namespace nedo {

namespace {

constexpr std::array<char, 4> kMagic = {'N', 'D', 'T', 'A'};
constexpr uint32_t kVersion = 1;
constexpr size_t kMaxDims = 8;

class Reader {
public:
  Reader(const uint8_t *data, size_t size) : data_(data), size_(size) {}

  template <typename T> bool read(T &out) {
    if (size_ - pos_ < sizeof(T)) {
      return false;
    }
    std::memcpy(&out, data_ + pos_, sizeof(T)); // the format is little-endian, as are our targets
    pos_ += sizeof(T);
    return true;
  }

  bool read_bytes(void *out, size_t count) {
    if (size_ - pos_ < count) {
      return false;
    }
    std::memcpy(out, data_ + pos_, count);
    pos_ += count;
    return true;
  }

  [[nodiscard]] size_t remaining() const { return size_ - pos_; }

private:
  const uint8_t *data_;
  size_t size_;
  size_t pos_ = 0;
};

std::array<uint32_t, 256> make_crc_table() {
  std::array<uint32_t, 256> table{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) {
      c = (c & 1U) != 0U ? 0xEDB88320U ^ (c >> 1U) : c >> 1U;
    }
    table[i] = c;
  }
  return table;
}

} // namespace

uint32_t crc32(const uint8_t *data, size_t size) {
  static const std::array<uint32_t, 256> table = make_crc_table();
  uint32_t crc = 0xFFFFFFFFU;
  for (size_t i = 0; i < size; ++i) {
    crc = table[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8U);
  }
  return crc ^ 0xFFFFFFFFU;
}

size_t Tensor::size() const {
  size_t n = 1;
  for (const uint32_t d : shape) {
    n *= d;
  }
  return n;
}

const Tensor *TensorArchive::find(const std::string &name) const {
  const auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

Status TensorArchive::parse(const uint8_t *data, size_t size) {
  tensors_.clear();
  std::map<std::string, Tensor> parsed; // committed to tensors_ only on success
  if (data == nullptr || size < 16) {
    return Status::error("tensor archive: file too small");
  }
  if (std::memcmp(data, kMagic.data(), kMagic.size()) != 0) {
    return Status::error("tensor archive: bad magic (not a NeDO tensor archive)");
  }
  uint32_t stored_crc = 0;
  std::memcpy(&stored_crc, data + size - 4, 4);
  if (crc32(data, size - 4) != stored_crc) {
    return Status::error("tensor archive: checksum mismatch (file is corrupt)");
  }

  Reader reader(data + 4, size - 8);
  uint32_t version = 0;
  uint32_t count = 0;
  if (!reader.read(version) || !reader.read(count)) {
    return Status::error("tensor archive: truncated header");
  }
  if (version != kVersion) {
    return Status::error("tensor archive: unsupported version " + std::to_string(version));
  }

  for (uint32_t entry = 0; entry < count; ++entry) {
    uint16_t name_len = 0;
    if (!reader.read(name_len)) {
      return Status::error("tensor archive: truncated entry header");
    }
    std::string name(name_len, '\0');
    uint8_t dtype = 0;
    uint8_t ndim = 0;
    if (!reader.read_bytes(name.data(), name_len) || !reader.read(dtype) || !reader.read(ndim)) {
      return Status::error("tensor archive: truncated entry header");
    }
    if (dtype != static_cast<uint8_t>(DType::Float32) && dtype != static_cast<uint8_t>(DType::Int32)) {
      return Status::error("tensor archive: '" + name + "' has unknown dtype");
    }
    if (ndim > kMaxDims) {
      return Status::error("tensor archive: '" + name + "' has too many dimensions");
    }
    Tensor tensor;
    tensor.dtype = static_cast<DType>(dtype);
    tensor.shape.resize(ndim);
    uint64_t elements = 1;
    for (uint8_t d = 0; d < ndim; ++d) {
      if (!reader.read(tensor.shape[d])) {
        return Status::error("tensor archive: truncated shape for '" + name + "'");
      }
      elements *= tensor.shape[d];
      if (elements > reader.remaining()) {
        return Status::error("tensor archive: '" + name + "' payload exceeds file size");
      }
    }
    const size_t bytes = static_cast<size_t>(elements) * 4;
    bool read_ok = false;
    if (tensor.dtype == DType::Float32) {
      tensor.f32.resize(static_cast<size_t>(elements));
      read_ok = reader.read_bytes(tensor.f32.data(), bytes);
    } else {
      tensor.i32.resize(static_cast<size_t>(elements));
      read_ok = reader.read_bytes(tensor.i32.data(), bytes);
    }
    if (!read_ok) {
      return Status::error("tensor archive: truncated payload for '" + name + "'");
    }
    if (!parsed.emplace(std::move(name), std::move(tensor)).second) {
      return Status::error("tensor archive: duplicate tensor name");
    }
  }
  if (reader.remaining() != 0) {
    return Status::error("tensor archive: trailing bytes after last entry");
  }
  tensors_ = std::move(parsed);
  return {};
}

Status TensorArchive::load_file(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return Status::error("tensor archive: cannot open '" + path + "'");
  }
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  return parse(bytes.data(), bytes.size());
}

} // namespace nedo
