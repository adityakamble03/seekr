#include "seekr/index/segment.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/index/inverted_index.hpp"
#include "seekr/index/postings.hpp"

namespace seekr::index {
namespace {

InvertedIndex make_index() {
  InvertedIndex index;
  index.add_document({"doc-α", "The quick brown fox", "jumps over the lazy dog"});
  index.add_document({"", "", ""});  // an empty id and an empty document are both allowed
  index.add_document({"42", "", "Quick foxes, lazy dogs: the fox and the dog"});
  return index;
}

// Documents with ids "<prefix>0", "<prefix>1", ...
InvertedIndex index_of(const std::vector<std::string>& texts, const std::string& prefix = "d") {
  InvertedIndex index;
  for (std::size_t i = 0; i < texts.size(); ++i) {
    index.add_document({prefix + std::to_string(i), "", texts[i]});
  }
  return index;
}

PostingList decode(const EncodedPostings& postings) {
  PostingList list;
  for (PostingCursor cursor(postings); cursor.doc() != kNoMoreDocs; cursor.next()) {
    list.docs.push_back(cursor.doc());
    list.freqs.push_back(cursor.freq());
  }
  return list;
}

// Checks that `segment` holds exactly what `index` does.
void expect_same(const Segment& segment, const InvertedIndex& index) {
  ASSERT_EQ(segment.num_docs(), index.num_docs());
  for (DocId doc = 0; doc < index.num_docs(); ++doc) {
    EXPECT_EQ(segment.external_id(doc), index.document(doc).id);
    EXPECT_EQ(segment.title(doc), index.document(doc).title);
    EXPECT_EQ(segment.text(doc), index.document(doc).text);
    EXPECT_EQ(segment.doc_length(doc), index.doc_length(doc));
  }
  EXPECT_EQ(segment.total_length(), index.total_length());
  ASSERT_EQ(segment.num_terms(), index.num_terms());
  for (std::size_t i = 0; i < segment.num_terms(); ++i) {
    if (i > 0) {
      EXPECT_LT(segment.term_at(i - 1), segment.term_at(i));  // sorted
    }
    const PostingList* expected = index.postings(segment.term_at(i));
    ASSERT_NE(expected, nullptr) << segment.term_at(i);
    EXPECT_EQ(decode(segment.postings_at(i)), *expected) << segment.term_at(i);
  }
}

std::filesystem::path make_temp_dir(const std::string& name) {
  const std::filesystem::path dir = std::filesystem::path(testing::TempDir()) / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

TEST(Segment, HoldsTheDocumentsAndPostingsOfAnIndex) {
  const InvertedIndex index = make_index();
  expect_same(Segment::from_bytes(build_segment(index)), index);
}

TEST(Segment, FindLooksUpTerms) {
  const InvertedIndex index = make_index();
  const Segment segment = Segment::from_bytes(build_segment(index));
  for (const auto& [term, list] : index.dictionary()) {
    const auto found = segment.find(term);
    ASSERT_TRUE(found.has_value()) << term;
    EXPECT_EQ(decode(*found), list);
  }
  // Before the first term, between terms, after the last; and unanalyzed forms.
  for (const std::string_view missing : {"", "a", "dogg", "zzz", "foxes", "Quick"}) {
    EXPECT_FALSE(segment.find(missing).has_value()) << missing;
  }
}

TEST(Segment, AnEmptyIndexGivesAnEmptySegment) {
  const Segment segment = Segment::from_bytes(build_segment(InvertedIndex{}));
  EXPECT_EQ(segment.num_docs(), 0u);
  EXPECT_EQ(segment.num_terms(), 0u);
  EXPECT_EQ(segment.total_length(), 0u);
  EXPECT_FALSE(segment.find("cat").has_value());
}

TEST(Segment, StartsWithTheMagicNumberAndVersion) {
  // The whole empty segment: header, one offset (0) each for ids, titles and texts, and the
  // closing term row (zeros).
  EXPECT_EQ(build_segment(InvertedIndex{}),
            std::string("SEEKRSEG\x02\0\0\0", 12) + std::string(4 + 4 + 3 * 8 + 20, '\0'));
}

TEST(Segment, SameContentsGiveTheSameBytes) {
  const std::vector<std::string> texts{"b a c", "c c d", "a e"};
  EXPECT_EQ(build_segment(index_of(texts)), build_segment(index_of(texts)));
}

TEST(Segment, RejectsOtherData) {
  EXPECT_THROW(Segment::from_bytes(""), std::runtime_error);
  EXPECT_THROW(Segment::from_bytes("SEEKRSEG"), std::runtime_error);
  EXPECT_THROW(Segment::from_bytes("{\"_id\": \"not a segment\"}"), std::runtime_error);
}

TEST(Segment, RejectsOtherFormatVersions) {
  std::string bytes = build_segment(make_index());
  bytes[8] = 1;  // the version's low byte; version 1 had no titles or texts
  EXPECT_THROW(Segment::from_bytes(bytes), std::runtime_error);
}

TEST(Segment, RejectsEveryTruncation) {
  const std::string bytes = build_segment(make_index());
  for (std::size_t size = 0; size < bytes.size(); ++size) {
    EXPECT_THROW(Segment::from_bytes(bytes.substr(0, size)), std::runtime_error) << size;
  }
}

TEST(Segment, RejectsTrailingBytes) {
  EXPECT_THROW(Segment::from_bytes(build_segment(make_index()) + '\0'), std::runtime_error);
}

TEST(Segment, RejectsHugeCounts) {
  // Claims 2^32 - 1 documents in a 64-byte segment.
  std::string bytes = build_segment(InvertedIndex{});
  bytes.replace(12, 4, "\xFF\xFF\xFF\xFF");
  EXPECT_THROW(Segment::from_bytes(bytes), std::runtime_error);
}

TEST(Segment, RejectsUnsortedTerms) {
  // The terms "xq" and "xr" are stored back to back as "xqxr"; swapping them breaks the order
  // that find() relies on.
  std::string bytes = build_segment(index_of({"xq xr"}));
  const std::size_t terms = bytes.find("xqxr");
  ASSERT_NE(terms, std::string::npos);
  bytes.replace(terms, 4, "xrxq");
  EXPECT_THROW(Segment::from_bytes(bytes), std::runtime_error);
}

TEST(Segment, SurvivesAnySingleCorruptByte) {
  // Flipping any one byte must give std::runtime_error, when the segment is opened or when a
  // posting list is decoded, or a segment that reads without errors: never a crash, an
  // out-of-bounds read (the ASan build checks) or another exception, such as bad_alloc.
  const std::string bytes = build_segment(make_index());
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    std::string corrupt = bytes;
    corrupt[i] = static_cast<char>(corrupt[i] ^ 0xFF);
    try {
      const Segment segment = Segment::from_bytes(corrupt);
      for (DocId doc = 0; doc < segment.num_docs(); ++doc) {
        static_cast<void>(segment.external_id(doc));
        static_cast<void>(segment.title(doc));
        static_cast<void>(segment.text(doc));
        static_cast<void>(segment.doc_length(doc));
      }
      for (std::size_t term = 0; term < segment.num_terms(); ++term) {
        static_cast<void>(segment.find(segment.term_at(term)));
        static_cast<void>(decode(segment.postings_at(term)));
      }
    } catch (const std::runtime_error&) {
      // rejected: fine
    }
  }
}

TEST(Segment, OpensAFileWithMmap) {
  const std::filesystem::path path = make_temp_dir("seekr_segment_open") / "a.seg";
  const InvertedIndex index = make_index();
  const std::string bytes = build_segment(index);
  std::ofstream(path, std::ios::binary) << bytes;

  std::vector<Segment> copies;
  {
    const Segment segment = Segment::open(path);
    EXPECT_EQ(segment.bytes(), bytes);
    copies.push_back(segment);
  }
  // A copy keeps the file mapped after the original is gone.
  expect_same(copies.front(), index);
}

TEST(Segment, OpenNamesTheFileItRejects) {
  const std::filesystem::path dir = make_temp_dir("seekr_segment_bad");
  std::ofstream(dir / "bad.seg") << "garbage";
  try {
    Segment::open(dir / "bad.seg");
    FAIL() << "expected std::runtime_error";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("bad.seg"), std::string::npos) << error.what();
  }
  EXPECT_THROW(Segment::open(dir / "missing.seg"), std::runtime_error);
}

TEST(SegmentWriter, RejectsMisuse) {
  const std::vector<DocId> docs{0};
  const std::vector<std::uint32_t> freqs{1};
  SegmentWriter writer;
  writer.add_document("a", "", "", 1);
  EXPECT_THROW(writer.add_term("", docs, freqs), std::invalid_argument);
  writer.add_term("m", docs, freqs);
  EXPECT_THROW(writer.add_term("m", docs, freqs), std::invalid_argument);  // repeated
  EXPECT_THROW(writer.add_term("b", docs, freqs), std::invalid_argument);  // out of order
  EXPECT_THROW(writer.add_term("z", std::vector<DocId>{1}, freqs), std::invalid_argument);
  EXPECT_THROW(writer.add_document("b", "", "", 1), std::invalid_argument);  // after a term
  // A rejected call changes nothing: the segment holds just "a" and "m".
  writer.add_term("n", docs, freqs);
  const Segment segment = Segment::from_bytes(writer.finish());
  EXPECT_EQ(segment.num_docs(), 1u);
  EXPECT_EQ(segment.num_terms(), 2u);
}

TEST(MergeSegments, GivesTheSameBytesAsIndexingEverythingTogether) {
  // Terms in one part only, in some, in all; an empty part; a part without terms.
  const std::vector<std::vector<std::string>> parts{
      {"apple banana", "banana cherry"}, {}, {"cherry date", "the"}, {"apple date eggplant"}};
  std::vector<std::string> all;
  std::vector<Segment> segments;
  for (const auto& part : parts) {
    all.insert(all.end(), part.begin(), part.end());
    // Ids continue across parts, so that they match the ids of `all`.
    InvertedIndex index;
    for (const std::string& text : part) {
      index.add_document(
          {"d" + std::to_string(all.size() - part.size() + index.num_docs()), "", text});
    }
    segments.push_back(Segment::from_bytes(build_segment(index)));
  }
  EXPECT_EQ(merge_segments(segments), build_segment(index_of(all)));
}

TEST(MergeSegments, OfRandomSplitsGivesTheSameBytes) {
  constexpr std::string_view kWords[] = {"red", "green", "blue", "cyan", "plum", "gold", "teal"};
  std::mt19937 rng(11);
  for (int round = 0; round < 30; ++round) {
    // Up to 400 documents, so that some posting lists span several blocks.
    std::vector<std::string> texts(std::uniform_int_distribution<std::size_t>(0, 400)(rng));
    for (std::string& text : texts) {
      for (auto words = std::uniform_int_distribution<int>(0, 6)(rng); words > 0; --words) {
        text += kWords[std::uniform_int_distribution<std::size_t>(0, std::size(kWords) - 1)(rng)];
        text += ' ';
      }
    }
    std::vector<Segment> segments;
    for (std::size_t first = 0; first < texts.size() || segments.empty();) {
      const std::size_t size =
          std::min(texts.size() - first, std::uniform_int_distribution<std::size_t>(0, 150)(rng));
      InvertedIndex index;
      for (std::size_t i = first; i < first + size; ++i) {
        index.add_document({"d" + std::to_string(i), "", texts[i]});
      }
      segments.push_back(Segment::from_bytes(build_segment(index)));
      first += size;
    }
    ASSERT_EQ(merge_segments(segments), build_segment(index_of(texts))) << "round " << round;
  }
}

TEST(MergeSegments, OfNothingGivesAnEmptySegment) {
  EXPECT_EQ(merge_segments({}), build_segment(InvertedIndex{}));
}

TEST(ExternalId, NumbersDocumentsAcrossSegments) {
  const std::vector<Segment> segments{
      Segment::from_bytes(build_segment(index_of({"a", "b"}, "x"))),
      Segment::from_bytes(build_segment(InvertedIndex{})),
      Segment::from_bytes(build_segment(index_of({"c"}, "y"))),
  };
  const auto external_id = [&](DocId doc) {
    const SegmentDoc found = find_document(segments, doc);
    return found.segment.external_id(found.doc);
  };
  EXPECT_EQ(external_id(0), "x0");
  EXPECT_EQ(external_id(1), "x1");
  EXPECT_EQ(external_id(2), "y0");
  EXPECT_THROW(external_id(3), std::out_of_range);
}

}  // namespace
}  // namespace seekr::index
