#include "seekr/index/index.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "seekr/dense/hnsw.hpp"
#include "seekr/index/file_io.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/index/segment.hpp"

namespace seekr::index {
namespace {

using Counts = std::vector<std::size_t>;

std::filesystem::path make_temp_dir(const std::string& name) {
  const std::filesystem::path dir = std::filesystem::path(testing::TempDir()) / name;
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

std::set<std::string> files_in(const std::filesystem::path& dir) {
  std::set<std::string> names;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    names.insert(entry.path().filename().string());
  }
  return names;
}

// A batch of documents with ids "<prefix>0", "<prefix>1", ...
InvertedIndex batch(std::size_t num_docs, const std::string& prefix) {
  InvertedIndex documents;
  for (std::size_t i = 0; i < num_docs; ++i) {
    documents.add_document(
        {prefix + std::to_string(i), "", "word" + std::to_string(i % 7) + " shared"});
  }
  return documents;
}

Counts doc_counts(const Index& index) {
  Counts counts;
  for (const Segment& segment : index.segments()) counts.push_back(segment.num_docs());
  return counts;
}

std::vector<std::string> all_ids(const Index& index) {
  std::vector<std::string> ids;
  for (DocId doc = 0; doc < index.num_docs(); ++doc) {
    const SegmentDoc found = find_document(index.segments(), doc);
    ids.emplace_back(found.segment.external_id(found.doc));
  }
  return ids;
}

TEST(SegmentsToMerge, MergesTheNewestRunOfOneTier) {
  EXPECT_EQ(segments_to_merge(Counts{}, 10), 0u);
  EXPECT_EQ(segments_to_merge(Counts{5}, 10), 0u);
  EXPECT_EQ(segments_to_merge(Counts(9, 5), 10), 0u);
  EXPECT_EQ(segments_to_merge(Counts(10, 5), 10), 10u);
  EXPECT_EQ(segments_to_merge(Counts{1, 9, 3, 3, 3, 3, 3, 3, 3, 3}, 10), 10u);  // all tier 0
  // A bigger segment before a run of small ones isn't part of it.
  EXPECT_EQ(segments_to_merge(Counts{500, 5, 5, 5, 5, 5, 5, 5, 5, 5}, 10), 0u);
  EXPECT_EQ(segments_to_merge(Counts{500, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5}, 10), 10u);
  // A segment of another tier inside the run breaks it.
  EXPECT_EQ(segments_to_merge(Counts{5, 5, 5, 50, 5, 5, 5, 5, 5, 5, 5}, 10), 0u);
  EXPECT_EQ(segments_to_merge(Counts{40, 40}, 2), 2u);
  EXPECT_EQ(segments_to_merge(Counts{80, 40}, 2), 0u);
  EXPECT_THROW(segments_to_merge(Counts{1, 1}, 1), std::invalid_argument);
}

TEST(SegmentsToMerge, KeepsLogarithmicallyManySegments) {
  // Add 2000 single-document segments, merging as the policy says. Like counting in base F, the
  // segments then hold the digits of the total: at most F - 1 per tier, sizes never increasing.
  for (const std::size_t factor : {2u, 3u, 10u}) {
    Counts counts;
    for (std::size_t total = 1; total <= 2000; ++total) {
      counts.push_back(1);
      while (const std::size_t n = segments_to_merge(counts, factor)) {
        const auto first = counts.end() - static_cast<std::ptrdiff_t>(n);
        const std::size_t merged = std::accumulate(first, counts.end(), std::size_t{0});
        counts.erase(first, counts.end());
        counts.push_back(merged);
      }
      std::size_t digits = 0;
      for (std::size_t rest = total; rest > 0; rest /= factor) ++digits;
      ASSERT_LE(counts.size(), (factor - 1) * digits) << "factor " << factor << ", " << total;
      ASSERT_TRUE(std::ranges::is_sorted(counts, std::greater<>{}));
      ASSERT_EQ(std::accumulate(counts.begin(), counts.end(), std::size_t{0}), total);
    }
  }
}

TEST(Index, CreateMakesAnEmptyIndexThatOpens) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_create") / "new";
  const Index created = Index::create(dir);  // creates the missing directory
  EXPECT_EQ(created.num_docs(), 0u);
  EXPECT_TRUE(created.segments().empty());
  EXPECT_EQ(files_in(dir), std::set<std::string>{"manifest.json"});
  EXPECT_EQ(Index::open(dir).num_docs(), 0u);
}

TEST(Index, CreateRefusesADirectoryWithAnIndex) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_exists");
  Index::create(dir);
  EXPECT_THROW(Index::create(dir), std::runtime_error);
}

TEST(Index, OpenFailsWithoutAnIndex) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_none");
  EXPECT_THROW(Index::open(dir), std::runtime_error);
  EXPECT_THROW(Index::open(dir / "missing"), std::runtime_error);
}

TEST(Index, RejectsAMergeFactorBelowTwo) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_factor");
  EXPECT_THROW(Index::create(dir, {.merge_factor = 1}), std::invalid_argument);
}

TEST(Index, AddWritesOneSegmentPerBatch) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_add");
  Index index = Index::create(dir);
  index.add(batch(3, "a"));
  index.add(InvertedIndex{});  // an empty batch adds nothing
  index.add(batch(2, "b"));
  EXPECT_EQ(doc_counts(index), (Counts{3, 2}));
  EXPECT_EQ(files_in(dir),
            (std::set<std::string>{"manifest.json", "seg-000001.seg", "seg-000002.seg"}));
  const std::vector<std::string> expected_ids{"a0", "a1", "a2", "b0", "b1"};
  EXPECT_EQ(all_ids(index), expected_ids);

  // Reopening gives the same index, and new segments get new file numbers.
  Index reopened = Index::open(dir);
  EXPECT_EQ(doc_counts(reopened), (Counts{3, 2}));
  EXPECT_EQ(all_ids(reopened), expected_ids);
  reopened.add(batch(1, "c"));
  EXPECT_TRUE(files_in(dir).contains("seg-000003.seg"));
  EXPECT_EQ(all_ids(Index::open(dir)).back(), "c0");
}

TEST(Index, MergesAsThePolicySaysAndKeepsTheDocumentOrder) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_merge");
  Index index = Index::create(dir, {.merge_factor = 2});
  std::vector<std::string> expected_ids;
  const std::vector<Counts> expected_counts{{1}, {2}, {2, 1}, {4}, {4, 1}, {4, 2}, {4, 2, 1}, {8}};
  for (std::size_t i = 0; i < expected_counts.size(); ++i) {
    const std::string prefix(1, static_cast<char>('a' + i));
    index.add(batch(1, prefix));
    expected_ids.push_back(prefix + "0");
    EXPECT_EQ(doc_counts(index), expected_counts[i]) << "after batch " << i;
    EXPECT_EQ(all_ids(index), expected_ids);
    // The merged-away files are gone: only the manifest and the live segments remain.
    EXPECT_EQ(files_in(dir).size(), 1 + index.segments().size());
  }
  EXPECT_EQ(all_ids(Index::open(dir)), expected_ids);
}

TEST(Index, RemovesFilesLeftByACrashAtTheNextCommit) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_leftovers");
  Index index = Index::create(dir);
  std::ofstream(dir / "seg-000099.seg") << "never committed";
  std::ofstream(dir / "seg-000001.seg.tmp") << "half written";
  std::ofstream(dir / "notes.txt") << "not Seekr's";
  index.add(batch(2, "a"));
  EXPECT_EQ(files_in(dir), (std::set<std::string>{"manifest.json", "notes.txt", "seg-000001.seg"}));
}

// A vector index of `count` vectors: node i's points in direction i.
dense::HnswIndex vectors_for(std::size_t count) {
  dense::HnswIndex vectors(8);
  std::vector<float> values(8 * count, 0.0f);
  for (std::size_t i = 0; i < count; ++i) values[8 * i + i % 8] = 1.0f;
  vectors.add(values);
  return vectors;
}

TEST(Index, CommitsVectorsTogetherWithDocuments) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_vectors");
  Index index = Index::create(dir, {.merge_factor = 3});
  EXPECT_FALSE(index.has_vectors());
  EXPECT_THROW(index.load_vectors(), std::runtime_error);

  index.add(batch(2, "a"));
  const dense::HnswIndex two = vectors_for(2);
  index.add(InvertedIndex{}, &two);  // vectors for documents that are already there
  EXPECT_TRUE(index.has_vectors());
  EXPECT_EQ(index.load_vectors().to_bytes(), two.to_bytes());
  EXPECT_EQ(files_in(dir),
            (std::set<std::string>{"manifest.json", "seg-000001.seg", "vec-000002.hnsw"}));

  const dense::HnswIndex three = vectors_for(3);
  index.add(batch(1, "b"), &three);  // the old vector file is replaced
  EXPECT_EQ(files_in(dir), (std::set<std::string>{"manifest.json", "seg-000001.seg",
                                                  "seg-000003.seg", "vec-000004.hnsw"}));
  EXPECT_EQ(Index::open(dir).load_vectors().to_bytes(), three.to_bytes());

  // This add also triggers a merge, which keeps the vectors.
  const dense::HnswIndex four = vectors_for(4);
  index.add(batch(1, "c"), &four);
  EXPECT_EQ(doc_counts(index), Counts{4});
  EXPECT_EQ(Index::open(dir).load_vectors().to_bytes(), four.to_bytes());
  EXPECT_EQ(files_in(dir).size(), 3u);
}

TEST(Index, RejectsVectorsThatDoNotMatchTheDocuments) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_vector_mismatch");
  Index index = Index::create(dir);
  const dense::HnswIndex two = vectors_for(2);
  const dense::HnswIndex three = vectors_for(3);
  EXPECT_THROW(index.add(batch(2, "a"), &three), std::invalid_argument);
  EXPECT_EQ(index.num_docs(), 0u);
  index.add(batch(2, "a"), &two);
  EXPECT_THROW(index.add(batch(1, "b")), std::invalid_argument);        // no vectors for it
  EXPECT_THROW(index.add(batch(1, "b"), &two), std::invalid_argument);  // one too few
  EXPECT_EQ(index.num_docs(), 2u);

  // A vector file that is valid, but for another number of documents.
  write_file_atomically(dir / "vec-000002.hnsw", three.to_bytes());
  EXPECT_THROW(Index::open(dir).load_vectors(), std::runtime_error);
  std::filesystem::remove(dir / "vec-000002.hnsw");
  EXPECT_THROW(Index::open(dir).load_vectors(), std::runtime_error);
}

TEST(Index, AddsSeveralSegmentsAsOne) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_add_segments");
  Index index = Index::create(dir);
  index.add(batch(2, "a"));
  const std::vector<Segment> segments{Segment::from_bytes(build_segment(batch(1, "b"))),
                                      Segment::from_bytes(build_segment(batch(2, "c")))};
  index.add(segments);
  EXPECT_EQ(doc_counts(index), (Counts{2, 3}));
  EXPECT_EQ(all_ids(index), (std::vector<std::string>{"a0", "a1", "b0", "c0", "c1"}));
}

TEST(Index, RejectsCorruptManifests) {
  const std::filesystem::path dir = make_temp_dir("seekr_index_manifest");
  {
    Index index = Index::create(dir);
    index.add(batch(2, "a"));
  }
  const auto open_with = [&](const std::string& manifest) {
    std::ofstream(dir / kManifestFileName) << manifest;
    try {
      Index::open(dir);
      ADD_FAILURE() << "accepted " << manifest;
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find(kManifestFileName), std::string::npos)
          << error.what();
    }
  };
  open_with("");
  open_with("not json");
  open_with("[1, 2]");
  open_with(R"({"next_file": 2, "segments": [1]})");                       // no version
  open_with(R"({"format_version": 3, "next_file": 2, "segments": [1]})");  // future version
  open_with(R"({"format_version": 2, "segments": [1]})");                  // no next_file
  open_with(R"({"format_version": 2, "next_file": -2, "segments": [1]})");
  open_with(R"({"format_version": 2, "next_file": 2, "segments": 1})");
  open_with(R"({"format_version": 2, "next_file": 2, "segments": ["1"]})");
  open_with(R"({"format_version": 2, "next_file": 2, "segments": [2]})");     // >= next_file
  open_with(R"({"format_version": 2, "next_file": 3, "segments": [1, 1]})");  // repeated
  open_with(R"({"format_version": 2, "next_file": 2, "segments": [1], "vectors": 2})");
  open_with(R"({"format_version": 2, "next_file": 2, "segments": [1], "vectors": "1"})");

  // A valid manifest that lists a missing segment file: the error names that file.
  std::ofstream(dir / kManifestFileName)
      << R"({"format_version": 2, "next_file": 9, "segments": [1, 8]})";
  try {
    Index::open(dir);
    FAIL() << "expected std::runtime_error";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("seg-000008.seg"), std::string::npos) << error.what();
  }
}

}  // namespace
}  // namespace seekr::index
