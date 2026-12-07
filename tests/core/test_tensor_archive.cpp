#include <cstring>
#include <fstream>
#include <iterator>

#include "test_support.h"

using namespace nedo;

namespace {

std::vector<uint8_t> read_bytes(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  REQUIRE(file.good());
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void reseal(std::vector<uint8_t> &bytes) {
  const uint32_t crc = crc32(bytes.data(), bytes.size() - 4);
  std::memcpy(bytes.data() + bytes.size() - 4, &crc, 4);
}

} // namespace

TEST_CASE("crc32 matches the standard check value") {
  const char *text = "123456789";
  CHECK(crc32(reinterpret_cast<const uint8_t *>(text), 9) == 0xCBF43926U);
}

TEST_CASE("weights archive loads with expected tensors") {
  TensorArchive archive;
  const Status status = archive.load_file(NEDO_WEIGHTS_PATH);
  INFO(status.message());
  REQUIRE(status.ok());
  const Tensor *w = archive.find("input_encoder.0.weight");
  REQUIRE(w != nullptr);
  CHECK(w->dtype == DType::Float32);
  CHECK(w->shape == std::vector<uint32_t>{96, 9});
  REQUIRE(archive.find("config.width") != nullptr);
  CHECK(archive.find("config.width")->i32.at(0) == 96);
  CHECK(archive.find("does.not.exist") == nullptr);
}

TEST_CASE("corrupt archives are rejected with a message") {
  const std::vector<uint8_t> good = read_bytes(std::string(NEDO_FIXTURE_DIR) + "/network_initial.nta");
  TensorArchive archive;
  REQUIRE(archive.parse(good.data(), good.size()).ok());

  SUBCASE("flipped payload byte fails checksum") {
    std::vector<uint8_t> bad = good;
    bad[bad.size() / 2] ^= 0x5A;
    const Status s = archive.parse(bad.data(), bad.size());
    CHECK_FALSE(s.ok());
    CHECK(s.message().find("checksum") != std::string::npos);
  }
  SUBCASE("bad magic") {
    std::vector<uint8_t> bad = good;
    bad[0] = 'X';
    CHECK_FALSE(archive.parse(bad.data(), bad.size()).ok());
  }
  SUBCASE("truncated (resealed so only structure checks can catch it)") {
    std::vector<uint8_t> bad(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(good.size() / 2));
    bad.resize(bad.size() + 4);
    reseal(bad);
    const Status s = archive.parse(bad.data(), bad.size());
    CHECK_FALSE(s.ok());
    CHECK(archive.tensors().empty());
  }
  SUBCASE("unsupported version") {
    std::vector<uint8_t> bad = good;
    bad[4] = 99;
    reseal(bad);
    CHECK(archive.parse(bad.data(), bad.size()).message().find("version") != std::string::npos);
  }
  SUBCASE("too small / null") {
    CHECK_FALSE(archive.parse(nullptr, 0).ok());
    CHECK_FALSE(archive.parse(good.data(), 8).ok());
  }
}
