#pragma once

#include <string_view>

namespace seekr {

// Seekr's version as "MAJOR.MINOR.PATCH". The single source of truth is the
// project(VERSION ...) line in the top-level CMakeLists.txt.
std::string_view version() noexcept;

}  // namespace seekr
