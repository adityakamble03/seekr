#include "seekr/index/index_io.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/index/inverted_index.hpp"

namespace seekr::index {
namespace {

constexpr std::string_view kMagic = "SEEKRIDX";
constexpr std::uint32_t kFormatVersion = 1;

// Smallest possible encodings, used to bound counts read from a file: a document is at least
// its id length (the id may be empty); a term at least its length, one byte, its df and one
// (DocId, frequency) pair.
constexpr std::size_t kMinDocBytes = 4;
constexpr std::size_t kMinTermBytes = 4 + 1 + 4 + 4 + 4;
constexpr std::size_t kPostingBytes = 4 + 4;

std::uint32_t to_u32(std::size_t value) {
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("value too large for the index format");
  }
  return static_cast<std::uint32_t>(value);
}

// Byte by byte, so the file is little-endian whatever the machine's own byte order.
void put_u32(std::string& out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    out.push_back(static_cast<char>((value >> shift) & 0xFFu));
  }
}

void put_string(std::string& out, std::string_view text) {
  put_u32(out, to_u32(text.size()));
  out.append(text);
}

// Reads from a byte buffer front to back. Every read is bounds-checked and throws
// std::runtime_error past the end, so no input can make it read out of bounds.
class ByteReader {
 public:
  explicit ByteReader(std::string_view bytes) : bytes_(bytes) {}

  std::size_t remaining() const noexcept { return bytes_.size(); }

  std::string_view take(std::size_t n) {
    if (n > bytes_.size()) throw std::runtime_error("unexpected end of data");
    const std::string_view head = bytes_.substr(0, n);
    bytes_.remove_prefix(n);
    return head;
  }

  std::uint32_t u32() {
    const std::string_view bytes = take(4);
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      value |= std::uint32_t{static_cast<unsigned char>(bytes[i])} << (8 * i);
    }
    return value;
  }

  // take() checks the length against the remaining bytes before the string is allocated.
  std::string string() { return std::string(take(u32())); }

  // A count of items that each take at least `min_item_bytes`. A count that could not fit in the
  // remaining bytes is rejected before the caller allocates anything for it.
  std::uint32_t count(std::size_t min_item_bytes) {
    const std::uint32_t n = u32();
    if (n > remaining() / min_item_bytes) throw std::runtime_error("count exceeds the data left");
    return n;
  }

 private:
  std::string_view bytes_;
};

}  // namespace

std::string serialize(const InvertedIndex& index) {
  std::string out;
  out.append(kMagic);
  put_u32(out, kFormatVersion);

  put_u32(out, to_u32(index.num_docs()));
  for (DocId doc = 0; doc < index.num_docs(); ++doc) put_string(out, index.external_id(doc));

  // An unordered_map's iteration order depends on its insertion history and on the standard
  // library, so terms are sorted first: the file is then a function of the index's contents alone.
  std::vector<const TermDictionary::value_type*> terms;
  terms.reserve(index.num_terms());
  for (const auto& entry : index.dictionary()) terms.push_back(&entry);
  std::ranges::sort(terms, {},
                    [](const auto* entry) -> const std::string& { return entry->first; });

  put_u32(out, to_u32(terms.size()));
  for (const auto* entry : terms) {
    const auto& [term, list] = *entry;
    put_string(out, term);
    put_u32(out, to_u32(list.docs.size()));
    for (const DocId doc : list.docs) put_u32(out, doc);
    for (const std::uint32_t freq : list.freqs) put_u32(out, freq);
  }
  return out;
}

InvertedIndex deserialize(std::string_view bytes) {
  ByteReader in(bytes);
  if (in.remaining() < kMagic.size() || in.take(kMagic.size()) != kMagic) {
    throw std::runtime_error("not a Seekr index");
  }
  if (const std::uint32_t version = in.u32(); version != kFormatVersion) {
    throw std::runtime_error(
        std::format("index format version {}, expected {}", version, kFormatVersion));
  }

  std::vector<std::string> external_ids(in.count(kMinDocBytes));
  for (std::string& id : external_ids) id = in.string();

  const std::uint32_t num_terms = in.count(kMinTermBytes);
  TermDictionary postings;
  postings.reserve(num_terms);
  for (std::uint32_t i = 0; i < num_terms; ++i) {
    std::string term = in.string();
    const std::uint32_t doc_freq = in.count(kPostingBytes);
    PostingList list;
    list.docs.resize(doc_freq);
    list.freqs.resize(doc_freq);
    for (DocId& doc : list.docs) doc = in.u32();
    for (std::uint32_t& freq : list.freqs) freq = in.u32();
    if (!postings.emplace(std::move(term), std::move(list)).second) {
      throw std::runtime_error("duplicate term");
    }
  }
  if (in.remaining() != 0) throw std::runtime_error("trailing bytes after the index");

  // The bytes parsed; from_parts() checks that what they describe is a valid index.
  try {
    return InvertedIndex::from_parts(std::move(external_ids), std::move(postings));
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(std::string("inconsistent index: ") + error.what());
  }
}

void write_index(const InvertedIndex& index, const std::filesystem::path& dir) {
  const std::string bytes = serialize(index);
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / kIndexFileName;
  std::filesystem::path temp_path = path;
  temp_path += ".tmp";
  {
    std::ofstream out(temp_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create " + temp_path.string());
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) throw std::runtime_error("cannot write " + temp_path.string());
  }
  std::filesystem::rename(temp_path, path);
}

InvertedIndex read_index(const std::filesystem::path& dir) {
  const std::filesystem::path path = dir / kIndexFileName;
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  std::string bytes(std::filesystem::file_size(path), '\0');
  in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!in) throw std::runtime_error("cannot read " + path.string());
  try {
    return deserialize(bytes);
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
}

}  // namespace seekr::index
