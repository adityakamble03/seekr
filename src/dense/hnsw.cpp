#include "seekr/dense/hnsw.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/dense/distance.hpp"
#include "seekr/index/encoding.hpp"
#include "seekr/index/file_io.hpp"
#include "seekr/search/top_k.hpp"

namespace seekr::dense {
namespace {

constexpr std::string_view kMagic = "SEEKRHNS";
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::size_t kMaxDim = 65'536;
constexpr std::size_t kMaxM = 1024;
constexpr std::size_t kMaxVectors = index::kMaxDocs;

// Vectors are written to files as they are in memory.
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4,
              "index files hold little-endian 32-bit floats");

// The highest layer of a node: layer l with probability 1/m^l - 1/m^(l+1), so each layer has
// 1/m of the nodes of the one below. The paper draws floor(-ln(u) / ln(m)) for a random u in
// (0, 1]. Here u is a hash of the seed and the node's number (the splitmix64 generator), not the
// next output of a shared generator, so the layers don't depend on the order in which threads
// insert the nodes.
std::uint8_t random_level(std::uint64_t seed, std::size_t node, std::size_t m) {
  std::uint64_t bits = seed + (std::uint64_t{node} + 1) * 0x9E3779B97F4A7C15u;
  bits = (bits ^ (bits >> 30)) * 0xBF58476D1CE4E5B9u;
  bits = (bits ^ (bits >> 27)) * 0x94D049BB133111EBu;
  bits ^= bits >> 31;
  const double u = (static_cast<double>(bits >> 11) + 1.0) * 0x1p-53;  // 1 to 2^53, over 2^53
  // At most 53, for m = 2 and the smallest u.
  return static_cast<std::uint8_t>(-std::log(u) / std::log(static_cast<double>(m)));
}

// Which nodes a search has seen. Clearing a flag per node before every search would take O(n), so
// each node holds the number of the last search that saw it, and starting a search just takes
// the next number.
class VisitedSet {
 public:
  void start(std::size_t num_nodes) {
    if (seen_in_.size() < num_nodes) seen_in_.resize(num_nodes, 0);
    if (++search_ == 0) {  // after 2^32 searches the numbers start over
      std::ranges::fill(seen_in_, 0);
      search_ = 1;
    }
  }

  // Marks `node`; returns whether it was new.
  bool insert(std::size_t node) {
    if (seen_in_[node] == search_) return false;
    seen_in_[node] = search_;
    return true;
  }

 private:
  std::vector<std::uint32_t> seen_in_;
  std::uint32_t search_ = 0;
};

void check_params(std::size_t dim, const HnswParams& params) {
  if (dim == 0 || dim > kMaxDim) throw std::invalid_argument("bad vector dimension");
  if (params.m < 2 || params.m > kMaxM) throw std::invalid_argument("HNSW m must be 2 to 1024");
  if (params.ef_construction == 0 ||
      params.ef_construction > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("HNSW ef_construction must be at least 1");
  }
}

}  // namespace

// What threads that insert at the same time share. The links of a node are guarded by one of
// `links`, picked by its number: a fixed number of mutexes takes less memory than one per node,
// and threads rarely want the same one. A thread never holds two of these mutexes at once, so
// they can't deadlock.
struct HnswIndex::BuildLocks {
  std::array<std::mutex, 1024> links;
  std::mutex entry;  // guards entry_

  std::mutex& links_of(NodeId node) { return links[node % links.size()]; }
};

HnswIndex::HnswIndex(std::size_t dim, HnswParams params) : dim_(dim), params_(params) {
  check_params(dim, params);
}

std::span<const HnswIndex::NodeId> HnswIndex::links(NodeId node, std::size_t level) const noexcept {
  const std::size_t slots = max_links(level) + 1;
  const NodeId* first =
      level == 0 ? links0_.data() + node * slots : upper_links_[node].data() + (level - 1) * slots;
  return {first + 1, first[0]};
}

HnswIndex::LinkSlots HnswIndex::link_slots(NodeId node, std::size_t level) noexcept {
  const std::size_t slots = max_links(level) + 1;
  NodeId* first =
      level == 0 ? links0_.data() + node * slots : upper_links_[node].data() + (level - 1) * slots;
  return {first, slots};
}

// --- Building -----------------------------------------------------------------------------------

void HnswIndex::add(std::span<const float> vectors, std::size_t num_threads) {
  if (vectors.size() % dim_ != 0) {
    throw std::invalid_argument(std::format("vectors must have {} dimensions", dim_));
  }
  const std::size_t first = size();
  const std::size_t last = first + vectors.size() / dim_;
  if (last == first) return;
  if (last > kMaxVectors) throw std::length_error("the vector index is full");

  std::vector<float> normalized(vectors.begin(), vectors.end());
  for (std::size_t i = 0; i < normalized.size(); i += dim_) {
    normalize(std::span(normalized).subspan(i, dim_));
  }

  // Make room for everything first. The threads below then never resize a container that another
  // one is reading.
  vectors_.insert(vectors_.end(), normalized.begin(), normalized.end());
  levels_.reserve(last);
  upper_links_.reserve(last);
  for (std::size_t node = first; node < last; ++node) {
    levels_.push_back(random_level(params_.seed, node, params_.m));
    upper_links_.emplace_back(levels_.back() * (params_.m + 1), 0);
  }
  links0_.resize(last * (2 * params_.m + 1), 0);

  std::size_t next = first;
  if (first == 0) {  // the very first node has nothing to link to
    entry_ = 0;
    next = 1;
  }
  if (num_threads <= 1) {
    for (; next < last; ++next) insert(static_cast<NodeId>(next), nullptr);
    return;
  }

  // Each thread takes the next node until there are none left.
  BuildLocks locks;
  std::atomic<std::size_t> next_node = next;
  const auto work = [&] {
    for (std::size_t node = next_node++; node < last; node = next_node++) {
      insert(static_cast<NodeId>(node), &locks);
    }
  };
  std::vector<std::future<void>> threads;
  for (std::size_t i = 0; i < num_threads; ++i) {
    threads.push_back(std::async(std::launch::async, work));
  }
  for (std::future<void>& thread : threads) thread.get();  // rethrows what the thread threw
}

// Algorithm 1 of the paper. `locks` is null if no other thread is inserting.
void HnswIndex::insert(NodeId node, BuildLocks* locks) {
  const float* const query = vector(node);
  const std::size_t node_level = levels_[node];
  const auto lock_entry = [locks] {
    return locks ? std::unique_lock(locks->entry) : std::unique_lock<std::mutex>();
  };

  NodeId entry = 0;
  {
    const auto lock = lock_entry();
    entry = entry_;
  }
  const std::size_t top_level = levels_[entry];

  // On the layers above the new node's, only look for the way down: the closest node there.
  std::vector<Candidate> nearest{{distance(query, vector(entry)), entry}};
  for (std::size_t level = top_level; level > node_level; --level) {
    nearest = search_layer(query, nearest, 1, level, locks);
  }
  // On each of its own layers, link it with some of the closest nodes, in both directions. What
  // was found on one layer is where the search of the next one starts.
  for (std::size_t level = std::min(node_level, top_level) + 1; level-- > 0;) {
    // If other threads are inserting, one of them may already have found the new node, on a
    // layer above, and linked to it here. Then this search finds it too: hence one candidate
    // more, and it is dropped.
    nearest = search_layer(query, nearest, params_.ef_construction + 1, level, locks);
    std::erase_if(nearest, [node](const Candidate& found) { return found.node == node; });

    const std::vector<Candidate> selected = select_neighbors(nearest, params_.m);
    add_links(node, level, selected, locks);
    for (const Candidate& neighbor : selected) {
      const Candidate back{neighbor.distance, node};
      add_links(neighbor.node, level, std::span(&back, 1), locks);
    }
  }

  if (node_level > top_level) {
    const auto lock = lock_entry();
    // Another thread may have raised the top layer in the meantime.
    if (node_level > levels_[entry_]) entry_ = node;
  }
}

// Links `node` to each of `targets` on one layer (one-way). If it then has too many links, it
// keeps the best, as select_neighbors() chooses.
void HnswIndex::add_links(NodeId node, std::size_t level, std::span<const Candidate> targets,
                          BuildLocks* locks) {
  const auto lock =
      locks ? std::unique_lock(locks->links_of(node)) : std::unique_lock<std::mutex>();
  const LinkSlots slots = link_slots(node, level);
  for (const Candidate& target : targets) {
    const std::size_t count = slots[0];
    const std::span<NodeId> linked = slots.subspan(1, count);
    // With several threads, two new nodes can find each other, and each links both ways.
    if (std::ranges::find(linked, target.node) != linked.end()) continue;
    if (count < max_links(level)) {
      slots[1 + count] = target.node;
      ++slots[0];
      continue;
    }
    std::vector<Candidate> candidates{target};
    for (const NodeId other : linked) {
      candidates.push_back({distance(vector(node), vector(other)), other});
    }
    std::ranges::sort(candidates);
    const std::vector<Candidate> kept = select_neighbors(candidates, max_links(level));
    slots[0] = static_cast<NodeId>(kept.size());
    std::ranges::transform(kept, slots.begin() + 1, &Candidate::node);
  }
}

// Algorithm 4 of the paper: which of `candidates` (sorted, closest first) to link a node to. Not
// simply the `max` closest: those may all be in one cluster and all link to each other, and then
// no link leads out of it. A candidate is taken only if it is closer to the node than to every
// neighbour taken before it. Otherwise it can be reached through that neighbour, and the link
// is better spent in another direction.
std::vector<HnswIndex::Candidate> HnswIndex::select_neighbors(std::span<const Candidate> candidates,
                                                              std::size_t max) const {
  std::vector<Candidate> selected;
  for (const Candidate& candidate : candidates) {
    if (selected.size() == max) break;
    const bool reachable = std::ranges::any_of(selected, [&](const Candidate& neighbor) {
      return distance(vector(candidate.node), vector(neighbor.node)) < candidate.distance;
    });
    if (!reachable) selected.push_back(candidate);
  }
  return selected;
}

// --- Searching ----------------------------------------------------------------------------------

// Algorithm 2 of the paper: the (about) `ef` nodes closest to `query` on one layer, closest first,
// found by walking the graph from `entries`. A best-first search: it always expands the closest
// node not yet expanded, and stops when that one is further away than all `ef` results, since its
// links then most likely lead further away still.
std::vector<HnswIndex::Candidate> HnswIndex::search_layer(const float* query,
                                                          std::span<const Candidate> entries,
                                                          std::size_t ef, std::size_t level,
                                                          BuildLocks* locks) const {
  // One set per thread, kept between searches, since a new one would have to be zeroed.
  thread_local VisitedSet visited;
  visited.start(size());

  // To be expanded, closest first; and the best found, furthest first, so that the one to drop
  // is at the top.
  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> to_expand;
  std::priority_queue<Candidate> results;
  const auto add = [&](const Candidate& candidate) {
    to_expand.push(candidate);
    results.push(candidate);
    if (results.size() > ef) results.pop();
  };
  for (const Candidate& entry : entries) {
    visited.insert(entry.node);
    add(entry);
  }

  std::vector<NodeId> linked;
  while (!to_expand.empty()) {
    const Candidate closest = to_expand.top();
    to_expand.pop();
    if (results.size() == ef && closest.distance > results.top().distance) break;
    {
      // Copied, so that the lock isn't held while distances are computed.
      const auto lock =
          locks ? std::unique_lock(locks->links_of(closest.node)) : std::unique_lock<std::mutex>();
      const std::span<const NodeId> current = links(closest.node, level);
      linked.assign(current.begin(), current.end());
    }
    // The vectors are all over memory, and waiting for them one by one takes longer than the
    // arithmetic. Asking for all of them first lets the waits overlap: 25% faster on 57,638 real
    // embeddings. The start of each is enough, since the processor fetches the rest by itself.
    for (const NodeId node : linked) __builtin_prefetch(vector(node));
    for (const NodeId node : linked) {
      if (!visited.insert(node)) continue;
      const Candidate candidate{distance(query, vector(node)), node};
      if (results.size() < ef || candidate < results.top()) add(candidate);
    }
  }

  std::vector<Candidate> sorted(results.size());
  for (std::size_t i = results.size(); i-- > 0; results.pop()) sorted[i] = results.top();
  return sorted;
}

std::vector<float> HnswIndex::normalized_query(std::span<const float> query) const {
  if (query.size() != dim_) {
    throw std::invalid_argument(
        std::format("query has {} dimensions, the index {}", query.size(), dim_));
  }
  std::vector<float> normalized(query.begin(), query.end());
  normalize(normalized);
  return normalized;
}

// Algorithm 5 of the paper.
std::vector<search::SearchHit> HnswIndex::search(std::span<const float> query, std::size_t k,
                                                 std::size_t ef) const {
  const std::vector<float> normalized = normalized_query(query);
  if (size() == 0 || k == 0) return {};

  std::vector<Candidate> nearest{{distance(normalized.data(), vector(entry_)), entry_}};
  for (std::size_t level = levels_[entry_]; level > 0; --level) {
    nearest = search_layer(normalized.data(), nearest, 1, level, nullptr);
  }
  nearest = search_layer(normalized.data(), nearest, std::max(ef, k), 0, nullptr);

  std::vector<search::SearchHit> hits;
  for (const Candidate& found : std::span(nearest).first(std::min(k, nearest.size()))) {
    hits.push_back({found.node, -found.distance});
  }
  return hits;
}

std::vector<search::SearchHit> HnswIndex::exact_search(std::span<const float> query,
                                                       std::size_t k) const {
  const std::vector<float> normalized = normalized_query(query);
  search::TopK top(k);
  for (std::size_t node = 0; node < size(); ++node) {
    const auto id = static_cast<NodeId>(node);
    top.push({id, dot_(normalized.data(), vector(id), dim_)});
  }
  return top.take_sorted();
}

// --- Files --------------------------------------------------------------------------------------

std::string HnswIndex::to_bytes() const {
  std::string out;
  out.reserve(64 + size() * (1 + 4 * (1 + max_links(0))) + vectors_.size() * sizeof(float));
  out.append(kMagic);
  index::put_u32(out, kFormatVersion);
  index::put_u32(out, static_cast<std::uint32_t>(dim_));
  index::put_u32(out, static_cast<std::uint32_t>(params_.m));
  index::put_u32(out, static_cast<std::uint32_t>(params_.ef_construction));
  index::put_u64(out, params_.seed);
  index::put_u32(out, static_cast<std::uint32_t>(size()));
  index::put_u32(out, entry_);
  for (const std::uint8_t level : levels_) out.push_back(static_cast<char>(level));
  for (std::size_t node = 0; node < size(); ++node) {
    for (std::size_t level = 0; level <= levels_[node]; ++level) {
      const std::span<const NodeId> linked = links(static_cast<NodeId>(node), level);
      index::put_u32(out, static_cast<std::uint32_t>(linked.size()));
      for (const NodeId other : linked) index::put_u32(out, other);
    }
  }
  const auto floats = std::as_bytes(std::span(vectors_));
  out.append(reinterpret_cast<const char*>(floats.data()), floats.size());
  return out;
}

HnswIndex HnswIndex::from_bytes(std::string_view bytes) {
  index::SectionReader in(bytes);
  if (in.remaining() < kMagic.size() || in.take(kMagic.size()) != kMagic) {
    throw std::runtime_error("not a Seekr vector index");
  }
  if (const std::uint32_t version = in.u32(); version != kFormatVersion) {
    throw std::runtime_error(
        std::format("vector index format version {}, expected {}", version, kFormatVersion));
  }
  const std::size_t dim = in.u32();
  HnswParams params;
  params.m = in.u32();
  params.ef_construction = in.u32();
  params.seed = in.u64();
  const std::size_t count = in.u32();
  const NodeId entry = in.u32();
  try {
    check_params(dim, params);
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(error.what());
  }

  // count < 2^32 and dim <= 2^16, so no size below overflows 64 bits. Checking up front that the
  // vectors can fit also keeps a corrupt count from causing a huge allocation.
  const std::uint64_t vector_bytes = std::uint64_t{count} * dim * sizeof(float);
  if (count + vector_bytes > in.remaining()) throw std::runtime_error("truncated file");

  HnswIndex result(dim, params);
  for (const char level : in.take(count))
    result.levels_.push_back(static_cast<unsigned char>(level));
  if (count > 0 &&
      (entry >= count || result.levels_[entry] != *std::ranges::max_element(result.levels_))) {
    throw std::runtime_error("bad entry point");
  }
  result.entry_ = entry;

  result.links0_.resize(count * (2 * params.m + 1), 0);
  result.upper_links_.resize(count);
  for (std::size_t node = 0; node < count; ++node) {
    const std::size_t top_level = result.levels_[node];
    result.upper_links_[node].resize(top_level * (params.m + 1), 0);
    for (std::size_t level = 0; level <= top_level; ++level) {
      const std::uint32_t num_links = in.u32();
      if (num_links > result.max_links(level)) throw std::runtime_error("too many links");
      const LinkSlots slots = result.link_slots(static_cast<NodeId>(node), level);
      slots[0] = num_links;
      for (std::uint32_t i = 1; i <= num_links; ++i) {
        const NodeId other = in.u32();
        // A search follows links without checking, so they must lead to nodes on this layer.
        if (other >= count || result.levels_[other] < level) throw std::runtime_error("bad link");
        slots[i] = other;
      }
    }
  }

  const std::string_view floats = in.take(vector_bytes);
  if (in.remaining() != 0) throw std::runtime_error("trailing bytes after the vectors");
  result.vectors_.resize(count * dim);
  std::ranges::copy(floats, reinterpret_cast<char*>(result.vectors_.data()));
  for (std::size_t node = 0; node < count; ++node) {
    const float* v = result.vector(static_cast<NodeId>(node));
    // Written so that NaN fails too.
    if (!(std::abs(dot_scalar(v, v, dim) - 1.0f) < 1e-3f)) {
      throw std::runtime_error("a vector is not normalized");
    }
  }
  return result;
}

HnswIndex HnswIndex::open(const std::filesystem::path& path) {
  const index::MappedFile file(path);  // its errors name the file already
  try {
    return from_bytes(file.bytes());
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
}

}  // namespace seekr::dense
