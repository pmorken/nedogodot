// Lightweight error reporting for the core (Godot builds have C++ exceptions disabled).
#pragma once

#include <string>
#include <utility>

namespace nedo {

class Status {
public:
  Status() = default;
  static Status error(std::string message) { return Status(std::move(message)); }

  [[nodiscard]] bool ok() const { return !failed_; }
  [[nodiscard]] const std::string &message() const { return message_; }

private:
  explicit Status(std::string message) : failed_(true), message_(std::move(message)) {}
  bool failed_ = false;
  std::string message_;
};

} // namespace nedo
