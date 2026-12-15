#include "seekr/dense/hnsw.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/index/encoding.hpp"
#include "seekr/search/top_k.hpp"

namespace seekr::dense {
namespace {

using Hits = std::vector<search::SearchHit>;
using NodeId = HnswIndex::NodeId;

constexpr std::size_t kDim = 24;

// `count` vectors in clusters, as embeddings of documents on a number of topics would be: each is
// one of `clusters` random centres plus noise.
std::vector<float> clustered_vectors(std::mt19937& rng, std::size_t count, std::size_t clusters) {
  std::normal_distribution<float> normal;
  std::vector<float> centres(clusters * kDim);
  for (float& x : centres) x = normal(rng);
  std::vector<float> vectors;
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t cluster = std::uniform_int_distribution<std::size_t>(0, clusters - 1)(rng);
    for (std::size_t d = 0; d < kDim; ++d) {
      vectors.push_back(centres[cluster * kDim + d] + 0.5f * normal(rng));
    }
  }
  return vectors;
}

std::span<const float> row(const std::vector<float>& vectors, std::size_t i) {
  return std::span(vectors).subspan(i * kDim, kDim);
}

// The fraction of the 10 true nearest neighbours that search() finds, over all `queries`.
double recall_at_10(const HnswIndex& index, const std::vector<float>& queries, std::size_t ef) {
  std::size_t found = 0;
  std::size_t total = 0;
  for (std::size_t q = 0; q < queries.size() / kDim; ++q) {
    const Hits approximate = index.search(row(queries, q), 10, ef);
    for (const search::SearchHit& hit : index.exact_search(row(queries, q), 10)) {
      found += static_cast<std::size_t>(std::ranges::count(approximate, hit));
      ++total;
    }
  }
  return static_cast<double>(found) / static_cast<double>(total);
}

// Checks what must hold for every node's links, however the graph was built.
void expect_valid_graph(const HnswIndex& index) {
  for (std::size_t i = 0; i < index.size(); ++i) {
    const auto node = static_cast<NodeId>(i);
    for (std::size_t level = 0; level <= index.level(node); ++level) {
      const std::span<const NodeId> links = index.links(node, level);
      ASSERT_LE(links.size(), index.max_links(level));
      ASSERT_EQ(std::set<NodeId>(links.begin(), links.end()).size(), links.size()) << "duplicates";
      for (const NodeId other : links) {
        ASSERT_LT(other, index.size());
        ASSERT_NE(other, node);
        ASSERT_GE(index.level(other), level);
      }
    }
  }
}

TEST(Hnsw, ExactSearchRanksByCosineSimilarity) {
  HnswIndex index(2);
  index.add(std::vector<float>{0, 5, 1, 1, 10, 0, -1, 0});  // lengths don't matter
  const Hits hits = index.exact_search(std::vector<float>{2, 0}, 3);
  ASSERT_EQ(hits.size(), 3u);
  EXPECT_EQ(hits[0].doc, 2u);
  EXPECT_FLOAT_EQ(hits[0].score, 1.0f);
  EXPECT_EQ(hits[1].doc, 1u);
  EXPECT_FLOAT_EQ(hits[1].score, std::sqrt(0.5f));
  EXPECT_EQ(hits[2].doc, 0u);
  EXPECT_FLOAT_EQ(hits[2].score, 0.0f);
}

TEST(Hnsw, AnEmptyIndexFindsNothing) {
  HnswIndex index(kDim);
  EXPECT_EQ(index.search(std::vector<float>(kDim, 1.0f), 10, 50), Hits{});
  index.add({});
  EXPECT_EQ(index.size(), 0u);
}

TEST(Hnsw, SmallIndexesAreSearchedExactly) {
  // With at most 2m + 1 vectors no link is ever dropped, so the graph is connected, and with ef at
  // least the number of vectors the search visits all of them.
  std::mt19937 rng(1);
  const std::vector<float> vectors = clustered_vectors(rng, 33, 4);
  const std::vector<float> queries = clustered_vectors(rng, 20, 4);
  HnswIndex index(kDim, {.m = 16});
  for (std::size_t i = 0; i < 33; ++i) {
    index.add(row(vectors, i));
    for (std::size_t q = 0; q < 20; ++q) {
      ASSERT_EQ(index.search(row(queries, q), 5, 40), index.exact_search(row(queries, q), 5));
      ASSERT_EQ(index.search(row(queries, q), 100, 1).size(), i + 1);  // k above ef and size()
    }
  }
}

TEST(Hnsw, FindsMostTrueNeighboursAndMoreWithHigherEf) {
  std::mt19937 rng(2);
  const std::vector<float> vectors = clustered_vectors(rng, 5000, 50);
  const std::vector<float> queries = clustered_vectors(rng, 100, 50);
  HnswIndex index(kDim, {.m = 12, .ef_construction = 100});
  index.add(vectors);
  expect_valid_graph(index);

  const double low = recall_at_10(index, queries, 10);
  const double high = recall_at_10(index, queries, 100);
  EXPECT_GT(low, 0.6);
  EXPECT_GT(high, 0.98);
  EXPECT_GT(high, low);
}

TEST(Hnsw, CrossesBetweenFarApartClusters) {
  // Ten tight clusters, added one after another: the closest neighbours of a vector are all in its
  // own cluster. Only links chosen for their direction (see select_neighbors) lead from one
  // cluster to the next, so without them searches get stuck in the cluster they start in.
  std::mt19937 rng(3);
  std::normal_distribution<float> normal;
  std::vector<float> vectors;
  std::vector<float> centres;
  for (std::size_t cluster = 0; cluster < 10; ++cluster) {
    std::vector<float> centre(kDim);
    for (float& x : centre) x = normal(rng);
    centres.insert(centres.end(), centre.begin(), centre.end());
    for (std::size_t i = 0; i < 300; ++i) {
      for (const float x : centre) vectors.push_back(x + 0.01f * normal(rng));
    }
  }
  HnswIndex index(kDim, {.m = 8, .ef_construction = 50});
  index.add(vectors);
  for (std::size_t cluster = 0; cluster < 10; ++cluster) {
    const Hits hits = index.search(row(centres, cluster), 10, 50);
    ASSERT_EQ(hits.size(), 10u);
    for (const search::SearchHit& hit : hits) EXPECT_EQ(hit.doc / 300, cluster);
  }
}

TEST(Hnsw, LayersShrinkByAFactorOfM) {
  std::mt19937 rng(4);
  HnswIndex index(kDim, {.m = 8, .ef_construction = 10});
  index.add(clustered_vectors(rng, 20'000, 50), 4);
  std::size_t on_layer1 = 0;
  std::size_t on_layer2 = 0;
  for (NodeId node = 0; node < index.size(); ++node) {
    on_layer1 += index.level(node) >= 1 ? 1u : 0u;
    on_layer2 += index.level(node) >= 2 ? 1u : 0u;
  }
  EXPECT_NEAR(static_cast<double>(on_layer1), 20'000.0 / 8, 250);   // standard deviation 47
  EXPECT_NEAR(static_cast<double>(on_layer2), 20'000.0 / 64, 100);  // standard deviation 18
}

TEST(Hnsw, HowVectorsAreSplitIntoAddsDoesNotMatter) {
  std::mt19937 rng(5);
  const std::vector<float> vectors = clustered_vectors(rng, 500, 10);
  HnswIndex together(kDim);
  together.add(vectors);
  HnswIndex one_by_one(kDim);
  for (std::size_t i = 0; i < 500; ++i) one_by_one.add(row(vectors, i));
  EXPECT_EQ(together.to_bytes(), one_by_one.to_bytes());
}

TEST(Hnsw, ThreadsBuildAnEquallyGoodGraph) {
  // ThreadSanitizer checks this test and the next one for data races (the `tsan` preset).
  std::mt19937 rng(6);
  const std::vector<float> vectors = clustered_vectors(rng, 5000, 50);
  const std::vector<float> queries = clustered_vectors(rng, 100, 50);
  HnswIndex index(kDim, {.m = 12, .ef_construction = 100});
  index.add(std::span(vectors).first(2000 * kDim), 8);
  index.add(std::span(vectors).subspan(2000 * kDim), 8);  // and onto an existing graph
  ASSERT_EQ(index.size(), 5000u);
  expect_valid_graph(index);
  EXPECT_GT(recall_at_10(index, queries, 100), 0.98);
}

TEST(Hnsw, ThreadsThatInsertNeighboursAtTheSameTimeDoNotCorruptTheGraph) {
  // Many tiny graphs with as many threads as vectors: the threads keep finding each other's
  // half-inserted nodes, including their own node through another's links, and two new nodes
  // link to each other from both sides. m = 2 puts half the nodes on upper layers.
  std::mt19937 rng(11);
  for (int round = 0; round < 300; ++round) {
    HnswIndex index(kDim, {.m = 2, .ef_construction = 20, .seed = static_cast<unsigned>(round)});
    index.add(clustered_vectors(rng, 24, 1), 12);
    expect_valid_graph(index);
    if (HasFatalFailure()) return;
  }
}

TEST(Hnsw, ThreadsCanSearchAtTheSameTime) {
  std::mt19937 rng(7);
  const std::vector<float> queries = clustered_vectors(rng, 50, 20);
  HnswIndex index(kDim);
  index.add(clustered_vectors(rng, 1000, 20));
  std::vector<Hits> expected;
  for (std::size_t q = 0; q < 50; ++q) expected.push_back(index.search(row(queries, q), 10, 50));
  std::vector<std::future<void>> threads;
  for (int t = 0; t < 8; ++t) {
    threads.push_back(std::async(std::launch::async, [&] {
      for (std::size_t q = 0; q < 50; ++q) {
        EXPECT_EQ(index.search(row(queries, q), 10, 50), expected[q]);
      }
    }));
  }
  for (std::future<void>& thread : threads) thread.get();
}

TEST(Hnsw, HandlesManyEqualVectors) {
  std::vector<float> vectors;
  for (int i = 0; i < 200; ++i) vectors.insert(vectors.end(), {1.0f, 2.0f});
  HnswIndex index(2, {.m = 4, .ef_construction = 20});
  index.add(vectors);
  expect_valid_graph(index);
  EXPECT_EQ(index.search(std::vector<float>{1.0f, 2.0f}, 5, 10).size(), 5u);
}

TEST(Hnsw, RejectsBadArguments) {
  EXPECT_THROW(HnswIndex(0), std::invalid_argument);
  EXPECT_THROW(HnswIndex(4, {.m = 1}), std::invalid_argument);
  EXPECT_THROW(HnswIndex(4, {.m = 2000}), std::invalid_argument);
  EXPECT_THROW(HnswIndex(4, {.ef_construction = 0}), std::invalid_argument);

  HnswIndex index(2);
  index.add(std::vector<float>{1, 0});
  EXPECT_THROW(index.add(std::vector<float>{1, 0, 1}), std::invalid_argument);
  EXPECT_THROW(index.add(std::vector<float>{1, 0, 0, 0}), std::invalid_argument);
  EXPECT_EQ(index.size(), 1u);  // a rejected add() changes nothing
  EXPECT_THROW(index.search(std::vector<float>{1, 0, 0}, 1, 1), std::invalid_argument);
  EXPECT_THROW(index.search(std::vector<float>{0, 0}, 1, 1), std::invalid_argument);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(index.exact_search(std::vector<float>{nan, 0}, 1), std::invalid_argument);
}

TEST(HnswFile, RoundTrips) {
  std::mt19937 rng(8);
  const std::vector<float> queries = clustered_vectors(rng, 20, 10);
  for (const std::size_t count : std::vector<std::size_t>{0, 1, 2, 700}) {
    HnswIndex index(kDim, {.m = 5, .ef_construction = 30, .seed = 9});
    index.add(clustered_vectors(rng, count, 10));
    const std::string bytes = index.to_bytes();
    HnswIndex loaded = HnswIndex::from_bytes(bytes);
    EXPECT_EQ(loaded.to_bytes(), bytes);
    for (std::size_t q = 0; q < 20; ++q) {
      EXPECT_EQ(loaded.search(row(queries, q), 10, 20), index.search(row(queries, q), 10, 20));
    }
    // A loaded index can grow, and grows the same way.
    const std::vector<float> more = clustered_vectors(rng, 50, 10);
    index.add(more);
    loaded.add(more);
    EXPECT_EQ(loaded.to_bytes(), index.to_bytes());
  }
}

TEST(HnswFile, RejectsOtherDataAndEveryTruncation) {
  std::mt19937 rng(9);
  HnswIndex index(kDim, {.m = 3, .ef_construction = 10});
  index.add(clustered_vectors(rng, 20, 2));
  const std::string bytes = index.to_bytes();
  EXPECT_THROW(HnswIndex::from_bytes("SEEKRSEG" + bytes.substr(8)), std::runtime_error);
  EXPECT_THROW(HnswIndex::from_bytes(bytes + '\0'), std::runtime_error);
  for (std::size_t size = 0; size < bytes.size(); ++size) {
    EXPECT_THROW(HnswIndex::from_bytes(std::string_view(bytes).substr(0, size)),
                 std::runtime_error);
  }
  EXPECT_THROW(HnswIndex::open("/no/such/file"), std::runtime_error);
}

TEST(HnswFile, RejectsLinksAndVectorsThatWouldBreakASearch) {
  std::mt19937 rng(12);
  HnswIndex index(kDim, {.m = 2, .ef_construction = 10});
  index.add(clustered_vectors(rng, 30, 1));
  const std::string bytes = index.to_bytes();
  const auto expect_rejected = [&](std::size_t offset, std::uint32_t value, std::string_view what) {
    std::string patch;
    index::put_u32(patch, value);
    EXPECT_THROW(HnswIndex::from_bytes(std::string(bytes).replace(offset, 4, patch)),
                 std::runtime_error)
        << what;
  };

  // Find a node that isn't on layer 1, and where the first link on layer 1 of another is stored:
  // after the 40-byte header and a byte per node come each node's link lists, layer by layer.
  NodeId low = 0;
  while (index.level(low) > 0) ++low;
  std::size_t offset = 40 + index.size();
  NodeId high = 0;
  for (; index.level(high) == 0 || index.links(high, 1).empty(); ++high) {
    for (std::size_t level = 0; level <= index.level(high); ++level) {
      offset += 4 + 4 * index.links(high, level).size();
    }
  }
  const std::size_t layer0_links = offset;
  const std::size_t layer1_links = offset + 4 + 4 * index.links(high, 0).size();
  ASSERT_EQ(index::load_u32(bytes.data() + layer1_links), index.links(high, 1).size());

  expect_rejected(layer1_links + 4, low, "a link to a node that isn't on the layer");
  expect_rejected(layer0_links + 4, 30, "a link to a node that doesn't exist");
  expect_rejected(layer0_links, 5, "more links than m allows");
  expect_rejected(32 + 4, low, "an entry point below the top layer");
  expect_rejected(bytes.size() - 4, std::bit_cast<std::uint32_t>(2.0f), "a vector of length > 1");
  expect_rejected(bytes.size() - 4,
                  std::bit_cast<std::uint32_t>(std::numeric_limits<float>::quiet_NaN()), "NaN");
}

TEST(HnswFile, SurvivesAnySingleCorruptByte) {
  // Every corrupt file is either rejected with std::runtime_error, or gives an index that can be
  // searched without reading out of bounds (the ASan build checks).
  std::mt19937 rng(10);
  HnswIndex index(kDim, {.m = 3, .ef_construction = 10});
  index.add(clustered_vectors(rng, 40, 4));
  const std::vector<float> query = clustered_vectors(rng, 1, 1);
  const std::string bytes = index.to_bytes();
  std::size_t rejected = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    for (const char flip : {'\x01', '\x80', '\xFF'}) {
      std::string corrupt = bytes;
      corrupt[i] = static_cast<char>(corrupt[i] ^ flip);
      try {
        const HnswIndex loaded = HnswIndex::from_bytes(corrupt);
        EXPECT_LE(loaded.search(std::span(query).first(loaded.dim()), 10, 20).size(), 10u);
      } catch (const std::runtime_error&) {
        ++rejected;
      }
    }
  }
  EXPECT_GT(rejected, bytes.size() / 4);
}

}  // namespace
}  // namespace seekr::dense
