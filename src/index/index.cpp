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

#include "seekr/index/file_io.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/index/segment.hpp"

namespace seekr::index {
namespace {

constexpr std::uint64_t kManifestVersion = 1;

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

// The manifest, e.g. {"format_version": 1, "next_segment": 8, "segments": [3, 7]}: the numbers
// of the live segment files in DocId order, and the number the next new file will get. File
// numbers are never reused, so a file name always means the same contents.
void write_manifest(const std::filesystem::path& dir, std::uint64_t next_number,
                    const std::vector<std::uint64_t>& numbers) {
  const nlohmann::json manifest = {
      {"format_version", kManifestVersion},
      {"next_segment", next_number},
      {"segments", numbers},
  };
  write_file_atomically(dir / kManifestFileName, manifest.dump(2) + "\n");
}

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

Index Index::create(const std::filesystem::path& dir, IndexOptions options) {
  check_options(options);
  std::filesystem::create_directories(dir);
  if (std::filesystem::exists(dir / kManifestFileName)) {
    throw std::runtime_error(dir.string() + " already holds an index");
  }
  Index index(dir, options);
  write_manifest(dir, index.next_number_, index.numbers_);  // commits the empty index
  return index;
}

Index Index::open(const std::filesystem::path& dir, IndexOptions options) {
  Index index(dir, options);
  const std::filesystem::path manifest_path = dir / kManifestFileName;
  std::ifstream in(manifest_path, std::ios::binary);
  if (!in) throw std::runtime_error("no index in " + dir.string());
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  if (in.bad()) throw std::runtime_error("cannot read " + manifest_path.string());

  try {
    const auto manifest = nlohmann::json::parse(text);  // throws nlohmann::json::exception
    if (!manifest.is_object()) throw std::runtime_error("not a JSON object");
    if (const std::uint64_t version = get_number(manifest, "format_version");
        version != kManifestVersion) {
      throw std::runtime_error(
          std::format("manifest format version {}, expected {}", version, kManifestVersion));
    }
    index.next_number_ = get_number(manifest, "next_segment");
    const auto segments = manifest.find("segments");
    if (segments == manifest.end() || !segments->is_array()) {
      throw std::runtime_error("\"segments\" missing or not an array");
    }
    for (const nlohmann::json& number : *segments) {
      if (!number.is_number_unsigned()) throw std::runtime_error("bad segment number");
      const auto value = number.get<std::uint64_t>();
      // Newer segments have higher numbers and come later, so the list strictly increases.
      if (value >= index.next_number_ ||
          (!index.numbers_.empty() && value <= index.numbers_.back())) {
        throw std::runtime_error("bad segment number");
      }
      index.numbers_.push_back(value);
    }
  } catch (const std::exception& error) {  // nlohmann::json::exception, or one of ours
    throw std::runtime_error(manifest_path.string() + ": " + error.what());
  }

  std::uint64_t total_docs = 0;
  for (const std::uint64_t number : index.numbers_) {
    index.segments_.push_back(Segment::open(index.segment_path(number)));
    total_docs += index.segments_.back().num_docs();
  }
  if (total_docs > kMaxDocs) throw std::runtime_error(dir.string() + ": too many documents");
  return index;
}

std::size_t Index::num_docs() const noexcept {
  std::size_t total = 0;
  for (const Segment& segment : segments_) total += segment.num_docs();
  return total;
}

void Index::add(const InvertedIndex& documents) {
  if (documents.num_docs() == 0) return;
  if (documents.num_docs() > kMaxDocs - num_docs()) throw std::length_error("the index is full");
  replace_newest(0, build_segment(documents));

  std::vector<std::size_t> doc_counts;
  while (true) {
    doc_counts.clear();
    for (const Segment& segment : segments_) doc_counts.push_back(segment.num_docs());
    const std::size_t count = segments_to_merge(doc_counts, options_.merge_factor);
    if (count == 0) break;
    replace_newest(count, merge_segments(std::span(segments_).last(count)));
  }
}

std::filesystem::path Index::segment_path(std::uint64_t number) const {
  return dir_ / segment_name(number);
}

// Writes `segment_bytes` as a new segment file and commits a manifest in which it replaces the
// newest `count` segments (with count = 0 it is simply added at the end).
void Index::replace_newest(std::size_t count, std::string_view segment_bytes) {
  const std::uint64_t number = next_number_;
  const std::filesystem::path path = segment_path(number);
  write_file_atomically(path, segment_bytes);
  Segment segment = Segment::open(path);  // maps the file just written, which also checks it

  const auto kept = static_cast<std::ptrdiff_t>(numbers_.size() - count);
  std::vector<std::uint64_t> numbers(numbers_.begin(), numbers_.begin() + kept);
  numbers.push_back(number);
  segments_.reserve(segments_.size() + 1);    // so that nothing below the commit can throw
  write_manifest(dir_, number + 1, numbers);  // the commit point

  // Committed: make this object match the disk.
  segments_.erase(segments_.begin() + kept, segments_.end());
  segments_.push_back(std::move(segment));
  numbers_ = std::move(numbers);
  next_number_ = number + 1;
  remove_unused_files();
}

// Deletes the segment files that the manifest no longer lists: those just merged away, and any
// left behind by a crash (a segment written but never committed, a .tmp file). Removing a file
// that some reader has mapped is safe on POSIX: the mapping keeps the data until it is unmapped.
// Best effort: a file that can't be removed only wastes space, so errors are ignored.
void Index::remove_unused_files() const noexcept {
  try {
    for (const auto& entry : std::filesystem::directory_iterator(dir_)) {
      const std::string name = entry.path().filename().string();
      if (!name.starts_with("seg-")) continue;
      const bool live = std::ranges::any_of(
          numbers_, [&](std::uint64_t number) { return segment_name(number) == name; });
      if (live) continue;
      std::error_code ignored;
      std::filesystem::remove(entry.path(), ignored);
    }
  } catch (const std::exception&) {
    // see above
  }
}

}  // namespace seekr::index
