#pragma once

// Command-line parsing helpers shared by the tools.

#include <charconv>
#include <format>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace seekr::tools {

// Exit status for a wrong command line (0 is success, 1 any other error).
inline constexpr int kUsageExit = 2;

// A wrong command line: the tool prints the message and its usage, and exits with kUsageExit.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The whole of `text` must be a number of type T: "10x", "" and (for unsigned T) "-1" fail.
template <typename T>
T parse_number(std::string_view option, std::string_view text) {
  T value{};
  const char* end = text.data() + text.size();
  const auto [parsed_to, error] = std::from_chars(text.data(), end, value);
  if (error != std::errc{} || parsed_to != end) {
    throw UsageError(std::format("invalid value for {}: '{}'", option, text));
  }
  return value;
}

// `text` must be one of the names in `choices`; returns the value next to it.
template <typename T>
T parse_choice(std::string_view option, std::string_view text,
               std::initializer_list<std::pair<std::string_view, T>> choices) {
  std::string names;
  for (const auto& [name, value] : choices) {
    if (text == name) return value;
    names += (names.empty() ? "" : ", ");
    names += name;
  }
  throw UsageError(std::format("invalid value for {}: '{}' (expected {})", option, text, names));
}

}  // namespace seekr::tools
