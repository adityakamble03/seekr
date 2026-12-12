#include "seekr/version.hpp"

// SEEKR_VERSION is injected by CMake (target_compile_definitions in the
// top-level CMakeLists.txt). Failing loudly here beats shipping a binary
// with a made-up version string.
#ifndef SEEKR_VERSION
#error "SEEKR_VERSION must be defined by the build system"
#endif

namespace seekr {

std::string_view version() noexcept { return SEEKR_VERSION; }

}  // namespace seekr
