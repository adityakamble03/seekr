#include "seekr/index/segment.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "seekr/index/encoding.hpp"
#include "seekr/index/file_io.hpp"
#include "seekr/index/inverted_index.hpp"
#include "seekr/index/postings.hpp"

namespace seekr::index {
namespace {

constexpr std::string_view kMagic = "SEEKRSEG";
constexpr std::uint32_t kFormatVersion = 1;
constexpr std::size_t kTermRowBytes = 8 + 8 + 4;  // term offset, postings offset, doc freq

// Reads a segment's sections front to back. take() throws std::runtime_error instead of reading
// past the end, so a corrupt count or offset is caught before it is used.
class SectionReader {
 public:
  explicit SectionReader(std::string_view bytes) : rest_(bytes) {}

  std::size_t remaining() const noexcept { return rest_.size(); }

  std::string_view take(std::uint64_t size) {
    if (size > rest_.size()) throw std::runtime_error("truncated segment");
    const std::string_view section = rest_.substr(0, size);
    rest_.remove_prefix(size);
    return section;
  }

  std::uint32_t u32() { return load_u32(take(4).data()); }

 private:
  std::string_view rest_;
};

}  // namespace

// --- Reading ----------------------------------------------------------------------------------

Segment::Segment(std::shared_ptr<const void> storage, std::string_view bytes)
    : storage_(std::move(storage)), bytes_(bytes) {
  SectionReader in(bytes);
  if (in.remaining() < kMagic.size() || in.take(kMagic.size()) != kMagic) {
    throw std::runtime_error("not a Seekr segment");
  }
  if (const std::uint32_t version = in.u32(); version != kFormatVersion) {
    throw std::runtime_error(
        std::format("segment format version {}, expected {}", version, kFormatVersion));
  }
  num_docs_ = in.u32();
  num_terms_ = in.u32();

  // Every size below is computed in 64 bits from 32-bit counts, so it can't overflow, and take()
  // rejects it if the file is too short: no count is trusted before it is checked.
  doc_lengths_ = in.take(4 * std::uint64_t{num_docs_});
  id_offsets_ = in.take(8 * (std::uint64_t{num_docs_} + 1));
  for (std::size_t doc = 0; doc <= num_docs_; ++doc) {
    const std::uint64_t offset = load_u64(id_offsets_.data() + 8 * doc);
    const std::uint64_t previous = doc == 0 ? 0 : load_u64(id_offsets_.data() + 8 * (doc - 1));
    if (offset < previous || (doc == 0 && offset != 0)) {
      throw std::runtime_error("bad external id offsets");
    }
  }
  ids_ = in.take(load_u64(id_offsets_.data() + 8 * num_docs_));

  term_rows_ = in.take(kTermRowBytes * (std::uint64_t{num_terms_} + 1));
  // Terms and posting lists are never empty, so both offsets strictly increase.
  for (std::size_t i = 0; i <= num_terms_; ++i) {
    const bool first = i == 0;
    if (first ? term_offset(i) != 0 : term_offset(i) <= term_offset(i - 1)) {
      throw std::runtime_error("bad term offsets");
    }
    if (first ? postings_offset(i) != 0 : postings_offset(i) <= postings_offset(i - 1)) {
      throw std::runtime_error("bad posting list offsets");
    }
  }
  terms_ = in.take(term_offset(num_terms_));
  postings_ = in.take(postings_offset(num_terms_));
  if (in.remaining() != 0) throw std::runtime_error("trailing bytes after the segment");

  // find() binary-searches the terms, so they must be sorted.
  for (std::size_t i = 1; i < num_terms_; ++i) {
    if (term_at(i - 1) >= term_at(i)) throw std::runtime_error("terms out of order");
  }
  for (std::size_t i = 0; i < num_terms_; ++i) {
    const std::string_view list =
        postings_.substr(postings_offset(i), postings_offset(i + 1) - postings_offset(i));
    EncodedPostings::parse(list, doc_freq(i), num_docs_);  // throws if the block table is bad
  }
  for (DocId doc = 0; doc < num_docs_; ++doc) total_length_ += doc_length(doc);
}

Segment Segment::open(const std::filesystem::path& path) {
  auto file = std::make_shared<const MappedFile>(path);  // its errors name the file already
  try {
    return Segment(file, file->bytes());
  } catch (const std::runtime_error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
}

Segment Segment::from_bytes(std::string bytes) {
  // The string lives on the heap, inside the shared_ptr, so views of it stay valid.
  auto owned = std::make_shared<const std::string>(std::move(bytes));
  return Segment(owned, *owned);
}

std::string_view Segment::external_id(DocId doc) const noexcept {
  const std::uint64_t begin = load_u64(id_offsets_.data() + 8 * std::size_t{doc});
  const std::uint64_t end = load_u64(id_offsets_.data() + 8 * (std::size_t{doc} + 1));
  return ids_.substr(begin, end - begin);
}

std::uint32_t Segment::doc_length(DocId doc) const noexcept {
  return load_u32(doc_lengths_.data() + 4 * std::size_t{doc});
}

std::uint64_t Segment::term_offset(std::size_t i) const noexcept {
  return load_u64(term_rows_.data() + kTermRowBytes * i);
}

std::uint64_t Segment::postings_offset(std::size_t i) const noexcept {
  return load_u64(term_rows_.data() + kTermRowBytes * i + 8);
}

std::uint32_t Segment::doc_freq(std::size_t i) const noexcept {
  return load_u32(term_rows_.data() + kTermRowBytes * i + 16);
}

std::string_view Segment::term_at(std::size_t i) const noexcept {
  return terms_.substr(term_offset(i), term_offset(i + 1) - term_offset(i));
}

EncodedPostings Segment::postings_at(std::size_t i) const noexcept {
  return EncodedPostings(doc_freq(i), postings_.substr(postings_offset(i), postings_offset(i + 1) -
                                                                               postings_offset(i)));
}

std::optional<EncodedPostings> Segment::find(std::string_view term) const {
  std::size_t low = 0;  // binary search for the first term >= `term`
  std::size_t high = num_terms_;
  while (low < high) {
    const std::size_t mid = low + (high - low) / 2;
    if (term_at(mid) < term) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  if (low == num_terms_ || term_at(low) != term) return std::nullopt;
  return postings_at(low);
}

// --- Writing ----------------------------------------------------------------------------------

void SegmentWriter::add_document(std::string_view external_id, std::uint32_t length) {
  if (num_terms_ > 0) throw std::invalid_argument("documents must be added before terms");
  if (lengths_.size() >= kMaxDocs) throw std::length_error("too many documents for a segment");
  lengths_.push_back(length);
  ids_.append(external_id);
  id_ends_.push_back(ids_.size());
}

void SegmentWriter::add_term(std::string_view term, std::span<const DocId> docs,
                             std::span<const std::uint32_t> freqs) {
  if (term.empty()) throw std::invalid_argument("empty term");
  const std::string_view last_term = std::string_view(terms_).substr(last_term_start_);
  if (num_terms_ > 0 && term <= last_term) {
    throw std::invalid_argument("terms must be added in increasing order");
  }
  if (num_terms_ >= std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("too many terms for a segment");
  }
  // Encode first: it validates the postings, and nothing is changed if it throws.
  std::string encoded;
  encode_postings(docs, freqs, lengths_, encoded);

  put_u64(term_rows_, terms_.size());
  put_u64(term_rows_, postings_.size());
  put_u32(term_rows_, static_cast<std::uint32_t>(docs.size()));  // <= kMaxDocs: docs are distinct
  last_term_start_ = terms_.size();
  terms_.append(term);
  postings_ += encoded;
  ++num_terms_;
}

std::string SegmentWriter::finish() const {
  std::string out;
  out.append(kMagic);
  put_u32(out, kFormatVersion);
  put_u32(out, static_cast<std::uint32_t>(lengths_.size()));  // both checked when added
  put_u32(out, static_cast<std::uint32_t>(num_terms_));
  for (const std::uint32_t length : lengths_) put_u32(out, length);
  put_u64(out, 0);
  for (const std::uint64_t end : id_ends_) put_u64(out, end);
  out += ids_;
  out += term_rows_;
  // A closing row, so that term i's bytes always run from row i's offsets to row i + 1's.
  put_u64(out, terms_.size());
  put_u64(out, postings_.size());
  put_u32(out, 0);
  out += terms_;
  out += postings_;
  return out;
}

std::string build_segment(const InvertedIndex& index) {
  SegmentWriter writer;
  for (DocId doc = 0; doc < index.num_docs(); ++doc) {
    writer.add_document(index.external_id(doc), index.doc_length(doc));
  }
  // The dictionary is a hash map, in no particular order; the segment needs its terms sorted.
  std::vector<const TermDictionary::value_type*> terms;
  terms.reserve(index.num_terms());
  for (const auto& entry : index.dictionary()) terms.push_back(&entry);
  std::ranges::sort(terms, {},
                    [](const auto* entry) -> const std::string& { return entry->first; });
  for (const auto* entry : terms)
    writer.add_term(entry->first, entry->second.docs, entry->second.freqs);
  return writer.finish();
}

std::string merge_segments(std::span<const Segment> segments) {
  std::uint64_t total_docs = 0;
  for (const Segment& segment : segments) total_docs += segment.num_docs();
  if (total_docs > kMaxDocs) throw std::length_error("too many documents for a segment");

  SegmentWriter writer;
  for (const Segment& segment : segments) {
    for (DocId doc = 0; doc < segment.num_docs(); ++doc) {
      writer.add_document(segment.external_id(doc), segment.doc_length(doc));
    }
  }

  // A k-way merge of the segments' sorted term lists. next[s] is segment s's next term; each
  // step takes the smallest of them and concatenates its postings from every segment that has
  // it, in segment order, shifting DocIds by the documents of the segments before.
  std::vector<std::size_t> next(segments.size(), 0);
  PostingList merged;
  while (true) {
    std::optional<std::string_view> term;
    for (std::size_t s = 0; s < segments.size(); ++s) {
      if (next[s] == segments[s].num_terms()) continue;
      const std::string_view candidate = segments[s].term_at(next[s]);
      if (!term || candidate < *term) term = candidate;
    }
    if (!term) break;  // every segment's terms are used up

    merged.docs.clear();
    merged.freqs.clear();
    DocId base = 0;
    for (std::size_t s = 0; s < segments.size(); ++s) {
      if (next[s] < segments[s].num_terms() && segments[s].term_at(next[s]) == *term) {
        for (PostingCursor cursor(segments[s].postings_at(next[s])); cursor.doc() != kNoMoreDocs;
             cursor.next()) {
          merged.docs.push_back(base + cursor.doc());
          merged.freqs.push_back(cursor.freq());
        }
        ++next[s];
      }
      base += static_cast<DocId>(segments[s].num_docs());  // total_docs <= kMaxDocs: no overflow
    }
    writer.add_term(*term, merged.docs, merged.freqs);
  }
  return writer.finish();
}

std::string_view external_id(std::span<const Segment> segments, DocId doc) {
  std::size_t local = doc;
  for (const Segment& segment : segments) {
    if (local < segment.num_docs()) return segment.external_id(static_cast<DocId>(local));
    local -= segment.num_docs();
  }
  throw std::out_of_range(std::format("no document {}", doc));
}

}  // namespace seekr::index
