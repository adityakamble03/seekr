#include "seekr/version.hpp"

#include <gtest/gtest.h>

// Besides checking the value, this test proves the build plumbing works: the
// public header is on the include path, the library links into the test
// binary, and CTest discovers GoogleTest cases.
TEST(Version, MatchesCMakeProjectVersion) { EXPECT_EQ(seekr::version(), SEEKR_EXPECTED_VERSION); }
