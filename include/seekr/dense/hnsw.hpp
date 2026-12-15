#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/dense/distance.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/search/top_k.hpp"

namespace seekr::dense {

struct HnswParams {
  // Links a new vector gets on each layer. Layer 0 allows up to 2 m per vector, the others m.
  // More links find more of the true neighbours, but take more memory and time. 2 to 1024.
  std::size_t m = 16;
  // How many candidates to consider when choosing a new vector's links. More gives a better
  // graph and a slower build. At least 1.
  std::size_t ef_construction = 200;
  // For the random layers. The same seed gives the same layers.
  std::uint64_t seed = 1;
};

// Approximate nearest-neighbour search by cosine similarity, with a Hierarchical Navigable Small
// World graph (Malkov and Yashunin, 2016).
//
// Every vector is a node of a graph and links to some of the vectors near it. A search walks the
// graph: from a starting node it moves to whichever linked node is closest to the query, until
// nothing gets closer. To cross the data quickly it starts on sparse upper layers. Every node is
// on layer 0, about 1 in m is also on layer 1, 1 in m^2 on layer 2, and so on, like a skip list.
//
// Vectors are numbered 0, 1, 2, ... in the order they are added, so that vector d can be the
// embedding of document d. They are stored normalized, in memory.
//
// Thread safety: any number of threads may search at once, but not while vectors are added.
class HnswIndex {
 public:
  using NodeId = index::DocId;

  // Throws std::invalid_argument if dim is 0 or a parameter is out of range.
  explicit HnswIndex(std::size_t dim, HnswParams params = {});

  std::size_t size() const noexcept { return levels_.size(); }
  std::size_t dim() const noexcept { return dim_; }
  const HnswParams& params() const noexcept { return params_; }

  // Adds `vectors`, which holds one vector after another, dim() floats each. With several threads
  // the graph depends on their timing, and so do the results of later searches, slightly; with
  // one it is always the same. Throws std::invalid_argument, and adds nothing, if the size is not
  // a multiple of dim() or a vector is all zeros or not finite; std::length_error if there are
  // too many vectors. If memory runs out, the index is left unusable.
  void add(std::span<const float> vectors, std::size_t num_threads = 1);

  // The k vectors most similar to `query`, best first, with their cosine similarities, and equal
  // ones by lower id. Approximate: it may miss some. `ef` is the number of candidates kept while
  // searching (at least k is used); more find more of the true neighbours and take longer.
  // Throws std::invalid_argument if the query has the wrong size, is all zeros or isn't finite.
  std::vector<search::SearchHit> search(std::span<const float> query, std::size_t k,
                                        std::size_t ef) const;

  // The same by comparing the query with every vector: exact, but O(size() * dim()). It is the
  // reference that the recall of search() is measured against.
  std::vector<search::SearchHit> exact_search(std::span<const float> query, std::size_t k) const;

  // The index as bytes, in the format described in docs/DESIGN.md, and back. from_bytes() checks
  // everything it reads and throws std::runtime_error if the bytes aren't a valid index.
  std::string to_bytes() const;
  static HnswIndex from_bytes(std::string_view bytes);
  static HnswIndex open(const std::filesystem::path& path);  // errors name the file

  // The graph: the highest layer of `node`, and its links on a layer up to that one.
  std::size_t level(NodeId node) const noexcept { return levels_[node]; }
  std::span<const NodeId> links(NodeId node, std::size_t level) const noexcept;
  std::size_t max_links(std::size_t level) const noexcept {
    return level == 0 ? 2 * params_.m : params_.m;
  }

 private:
  // A node and its distance to the vector at hand. The distance is minus the inner product, so
  // that closer is smaller, as in the paper. Ordered by distance, then by id, so that the order
  // never depends on chance.
  struct Candidate {
    float distance;
    NodeId node;
    friend auto operator<=>(const Candidate&, const Candidate&) = default;
  };
  // The links of one node on one layer, inside links0_ or upper_links_: slot 0 holds their
  // number, and the slots after it the linked nodes.
  using LinkSlots = std::span<NodeId>;

  struct BuildLocks;

  const float* vector(NodeId node) const noexcept { return vectors_.data() + node * dim_; }
  float distance(const float* a, const float* b) const noexcept { return -dot_(a, b, dim_); }
  LinkSlots link_slots(NodeId node, std::size_t level) noexcept;
  std::vector<float> normalized_query(std::span<const float> query) const;

  void insert(NodeId node, BuildLocks* locks);
  void add_links(NodeId node, std::size_t level, std::span<const Candidate> targets,
                 BuildLocks* locks);
  std::vector<Candidate> search_layer(const float* query, std::span<const Candidate> entries,
                                      std::size_t ef, std::size_t level, BuildLocks* locks) const;
  std::vector<Candidate> select_neighbors(std::span<const Candidate> candidates,
                                          std::size_t max) const;

  std::size_t dim_;
  HnswParams params_;
  DotProduct dot_ = best_dot_product();

  std::vector<float> vectors_;        // size() * dim_ floats; node i's start at i * dim_
  std::vector<std::uint8_t> levels_;  // each node's highest layer
  // Layer 0 holds every node, so its links are in one array with a fixed number of slots per
  // node: no pointer to follow. Few nodes are on the layers above; each has its own array there,
  // with the same number of slots per layer, starting with layer 1.
  std::vector<NodeId> links0_;
  std::vector<std::vector<NodeId>> upper_links_;
  // Where every search starts: a node on the highest layer. Meaningless while size() is 0.
  NodeId entry_ = 0;
};

}  // namespace seekr::dense
