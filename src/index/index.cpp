#include "seekr/index/index.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "seekr/dense/hnsw.hpp"
#include "seekr/index/file_io.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/index/segment.hpp"

namespace seekr::index {
namespace {

constexpr std::uint64_t kManifestVersion = 2;

void check_options(const IndexOptions& options) {
  if (options.merge_factor < 2) throw std::invalid_argument("merge factor must be at least 2");
}

// floor(log_F doc_count), in integers (0 for an empty segment, which is never written anyway).
std::size_t tier(std::size_t doc_count, std::size_t merge_factor) {
  std::size_t result = 0;
  for (; doc_count >= merge_factor; doc_count /= merge_factor) ++result;
  return result;
}

std::string segment_name(std::uint64_t number) { return std::format("seg-{:06}.seg", number); }
std::string vectors_name(std::uint64_t number) { return std::format("vec-{:06}.hnsw", number); }

std::uint64_t get_number(const nlohmann::json& manifest, std::string_view key) {
  const auto it = manifest.find(key);
  if (it == manifest.end() || !it->is_number_unsigned()) {
    throw std::runtime_error(std::format("\"{}\" missing or not a number", key));
  }
  return it->get<std::uint64_t>();
}

}  // namespace

std::size_t segments_to_merge(std::span<const std::size_t> doc_counts, std::size_t merge_factor) {
  if (merge_factor < 2) throw std::invalid_argument("merge factor must be at least 2");
  if (doc_counts.empty()) return 0;
  const std::size_t newest_tier = tier(doc_counts.back(), merge_factor);
  std::size_t run = 0;  // how many of the newest segments are in that tier
  for (auto it = doc_counts.rbegin(); it != doc_counts.rend(); ++it) {
    if (tier(*it, merge_factor) != newest_tier) break;
    ++run;
  }
  return run >= merge_factor ? run : 0;
}

Index::Index(std::filesystem::path dir, IndexOptions options)
    : dir_(std::move(dir)), options_(options) {
  check_options(options_);
}

// The manifest, e.g.
//   {"format_version": 2, "next_file": 8, "segments": [3, 6], "vectors": 7}
// ("vectors" is null if the index has none).
void Index::write_manifest(const std::filesystem::path& dir, const Manifest& manifest) {
  nlohmann::json json = {
      {"format_version", kManifestVersion},
      {"next_file", manifest.next_file},
      {"segments", manifest.segments},
      {"vectors", nullptr},
  };
  if (manifest.vectors) json["vectors"] = *manifest.vectors;
  write_file_atomically(dir / kManifestFileName, json.dump(2) + "\n");
}

Index::Manifest Index::read_manifest(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("no index in " + path.parent_path().string());
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (in.bad()) throw std::runtime_error("cannot read " + path.string());

  try {
    const auto json = nlohmann::json::parse(text);  // throws nlohmann::json::exception
    if (!json.is_object()) throw std::runtime_error("not a JSON object");
    if (const std::uint64_t version = get_number(json, "format_version");
        version != kManifestVersion) {
      throw std::runtime_error(
          std::format("manifest format version {}, expected {}", version, kManifestVersion));
    }
    Manifest manifest;
    manifest.next_file = get_number(json, "next_file");
    const auto segments = json.find("segments");
    if (segments == json.end() || !segments->is_array()) {
      throw std::runtime_error("\"segments\" missing or not an array");
    }
    for (const nlohmann::json& number : *segments) {
      if (!number.is_number_unsigned()) throw std::runtime_error("bad segment number");
      const auto value = number.get<std::uint64_t>();
      // Newer segments have higher numbers and come later, so the list strictly increases.
      if (value >= manifest.next_file ||
          (!manifest.segments.empty() && value <= manifest.segments.back())) {
        throw std::runtime_error("bad segment number");
      }
      manifest.segments.push_back(value);
    }
    if (const auto vectors = json.find("vectors"); vectors != json.end() && !vectors->is_null()) {
      manifest.vectors = get_number(json, "vectors");
      if (*manifest.vectors >= manifest.next_file) throw std::runtime_error("bad vectors number");
    }
    return manifest;
  } catch (const std::exception& error) {  // nlohmann::json::exception, or one of ours
    throw std::runtime_error(path.string() + ": " + error.what());
  }
}

Index Index::create(const std::filesystem::path& dir, IndexOptions options) {
  check_options(options);
  std::filesystem::create_directories(dir);
  if (std::filesystem::exists(dir / kManifestFileName)) {
    throw std::runtime_error(dir.string() + " already holds an index");
  }
  Index index(dir, options);
  write_manifest(dir, index.manifest_);  // commits the empty index
  return index;
}

Index Index::open(const std::filesystem::path& dir, IndexOptions options) {
  Index index(dir, options);
  index.manifest_ = read_manifest(dir / kManifestFileName);
  std::uint64_t total_docs = 0;
  for (const std::uint64_t number : index.manifest_.segments) {
    index.segments_.push_back(Segment::open(dir / segment_name(number)));
    total_docs += index.segments_.back().num_docs();
  }
  if (total_docs > kMaxDocs) throw std::runtime_error(dir.string() + ": too many documents");
  return index;
}

dense::HnswIndex Index::load_vectors() const {
  if (!has_vectors()) throw std::runtime_error(dir_.string() + " has no vectors");
  const std::filesystem::path path = dir_ / vectors_name(*manifest_.vectors);
  dense::HnswIndex vectors = dense::HnswIndex::open(path);
  if (vectors.size() != num_docs()) {
    throw std::runtime_error(
        std::format("{}: {} vectors for {} documents", path.string(), vectors.size(), num_docs()));
  }
  return vectors;
}

std::size_t Index::num_docs() const noexcept {
  std::size_t total = 0;
  for (const Segment& segment : segments_) total += segment.num_docs();
  return total;
}

void Index::add(const InvertedIndex& documents, const dense::HnswIndex* vectors) {
  const Segment segment = Segment::from_bytes(build_segment(documents));
  add(std::span(&segment, 1), vectors);
}

void Index::add(std::span<const Segment> segments, const dense::HnswIndex* vectors) {
  std::size_t new_docs = 0;
  for (const Segment& segment : segments) new_docs += segment.num_docs();
  if (new_docs > kMaxDocs - num_docs()) throw std::length_error("the index is full");
  if (vectors && vectors->size() != num_docs() + new_docs) {
    throw std::invalid_argument(
        std::format("{} vectors for {} documents", vectors->size(), num_docs() + new_docs));
  }
  if (!vectors && has_vectors() && new_docs > 0) {
    throw std::invalid_argument("the index has vectors, so new documents need them too");
  }
  if (new_docs == 0 && !vectors) return;
  if (new_docs == 0) {
    commit(0, "", vectors);
  } else if (segments.size() == 1) {
    commit(0, segments[0].bytes(), vectors);  // as it is: merging one would give the same bytes
  } else {
    commit(0, merge_segments(segments), vectors);
  }

  std::vector<std::size_t> doc_counts;
  while (true) {
    doc_counts.clear();
    for (const Segment& segment : segments_) doc_counts.push_back(segment.num_docs());
    const std::size_t count = segments_to_merge(doc_counts, options_.merge_factor);
    if (count == 0) break;
    // Merging doesn't change any DocId, so the vectors stay as they are.
    commit(count, merge_segments(std::span(segments_).last(count)), nullptr);
  }
}

// Commits one change. `segment_bytes`, if not empty, becomes a new segment in place of the newest
// `replaced` ones (with 0, it is simply added at the end). `vectors`, if not null, becomes the
// vector index.
void Index::commit(std::size_t replaced, std::string_view segment_bytes,
                   const dense::HnswIndex* vectors) {
  Manifest next = manifest_;
  std::vector<Segment> segments = segments_;
  next.segments.resize(next.segments.size() - replaced);
  segments.erase(segments.end() - static_cast<std::ptrdiff_t>(replaced), segments.end());
  if (!segment_bytes.empty()) {
    const std::uint64_t number = next.next_file++;
    const std::filesystem::path path = dir_ / segment_name(number);
    write_file_atomically(path, segment_bytes);
    segments.push_back(Segment::open(path));  // maps the file just written, which also checks it
    next.segments.push_back(number);
  }
  if (vectors) {
    next.vectors = next.next_file++;
    write_file_atomically(dir_ / vectors_name(*next.vectors), vectors->to_bytes());
  }
  write_manifest(dir_, next);  // the commit point

  // Committed: make this object match the disk. Nothing here throws.
  manifest_ = std::move(next);
  segments_ = std::move(segments);
  remove_unused_files();
}

// Deletes the files that the manifest no longer lists: those just replaced, and any left behind
// by a crash (a file written but never committed, a .tmp file). Removing a file
// that some reader has mapped is safe on POSIX: the mapping keeps the data until it is unmapped.
// Best effort: a file that can't be removed only wastes space, so errors are ignored.
void Index::remove_unused_files() const noexcept {
  try {
    for (const auto& entry : std::filesystem::directory_iterator(dir_)) {
      const std::string name = entry.path().filename().string();
      if (!name.starts_with("seg-") && !name.starts_with("vec-")) continue;
      const bool live =
          std::ranges::any_of(manifest_.segments,
                              [&](std::uint64_t number) { return segment_name(number) == name; }) ||
          (manifest_.vectors && vectors_name(*manifest_.vectors) == name);
      if (live) continue;
      std::error_code ignored;
      std::filesystem::remove(entry.path(), ignored);
    }
  } catch (const std::exception&) {
    // see above
  }
}

}  // namespace seekr::index
