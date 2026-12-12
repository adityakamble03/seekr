#pragma once

#include <string>

namespace seekr::text {

// Reduces an English word to its stem with the Porter (1980) algorithm, so related words become
// the same term: "connected", "connecting" and "connections" all give "connect". A stem need not
// be a word ("ponies" -> "poni"); it only has to be shared by related words.
//
// This follows Martin Porter's reference implementation, which departs from the published paper
// in three small ways (listed in the .cpp), and reproduces the official 23,531-word test
// vocabulary exactly. Expects lowercase ASCII, as produced by tokenize(); other bytes, such as
// digits, are treated as consonants.
std::string porter_stem(std::string word);

}  // namespace seekr::text
