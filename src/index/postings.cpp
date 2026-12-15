#include "seekr/index/postings.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/index/encoding.hpp"
#include "seekr/index/inverted_index.hpp"

namespace seekr::index {
namespace {

// The number of postings in block `block` of a list of `doc_freq`: kBlockSize, except in the last.
std::size_t block_count(std::uint32_t doc_freq, std::size_t block) {
  return std::min(kBlockSize, doc_freq - block * kBlockSize);
}

[[noreturn]] void corrupt() { throw std::runtime_error("corrupt posting list"); }

std::uint32_t to_offset(std::size_t size) {
  if (size > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("posting list too large for the segment format");
  }
  return static_cast<std::uint32_t>(size);
}

// The impacts of one block's postings (see Impact), highest frequency first.
std::vector<Impact> block_impacts(std::span<const DocId> docs, std::span<const std::uint32_t> freqs,
                                  std::span<const std::uint32_t> doc_lengths) {
  std::vector<Impact> pairs;
  for (std::size_t i = 0; i < docs.size(); ++i) {
    pairs.push_back({.freq = freqs[i], .length = doc_lengths[docs[i]]});
  }
  // Highest frequency first, and among equal frequencies the shortest document first. Then each
  // pair is beaten by an earlier one unless it is shorter than all of them, and those that are
  // shorter are exactly the impacts.
  std::ranges::sort(pairs, [](const Impact& a, const Impact& b) {
    return a.freq != b.freq ? a.freq > b.freq : a.length < b.length;
  });
  std::vector<Impact> impacts;
  for (const Impact& pair : pairs) {
    if (impacts.empty() || pair.length < impacts.back().length) impacts.push_back(pair);
  }
  return impacts;
}

}  // namespace

void encode_postings(std::span<const DocId> docs, std::span<const std::uint32_t> freqs,
                     std::span<const std::uint32_t> doc_lengths, std::string& out) {
  if (docs.empty()) throw std::invalid_argument("empty posting list");
  if (docs.size() != freqs.size()) {
    throw std::invalid_argument("posting list has different numbers of ids and frequencies");
  }
  for (std::size_t i = 0; i < docs.size(); ++i) {
    if (docs[i] >= doc_lengths.size()) {
      throw std::invalid_argument("posting list refers to a missing document");
    }
    if (i > 0 && docs[i] <= docs[i - 1]) {
      throw std::invalid_argument("posting list is not in increasing DocId order");
    }
    if (freqs[i] == 0) throw std::invalid_argument("posting list has a zero frequency");
  }

  std::string table;
  std::string impacts;
  std::string blocks;
  DocId previous = 0;  // the DocId the next gap is taken from
  for (std::size_t first = 0; first < docs.size(); first += kBlockSize) {
    const std::size_t last = std::min(first + kBlockSize, docs.size());
    for (std::size_t i = first; i < last; ++i) {
      put_varint(blocks, docs[i] - previous);
      previous = docs[i];
    }
    for (std::size_t i = first; i < last; ++i) put_varint(blocks, freqs[i]);
    for (const Impact& impact : block_impacts(docs.subspan(first, last - first),
                                              freqs.subspan(first, last - first), doc_lengths)) {
      put_varint(impacts, impact.freq);
      put_varint(impacts, impact.length);
    }
    put_u32(table, docs[last - 1]);
    put_u32(table, to_offset(blocks.size()));
    put_u32(table, to_offset(impacts.size()));
  }
  out += table;
  out += impacts;
  out += blocks;
}

EncodedPostings::EncodedPostings(std::uint32_t doc_freq, std::string_view bytes)
    : doc_freq_(doc_freq) {
  const std::size_t table_bytes = num_blocks() * kBlockInfoBytes;
  table_ = bytes.substr(0, table_bytes);
  const std::size_t impact_bytes = block_info(num_blocks() - 1).impacts_end;
  impacts_ = bytes.substr(table_bytes, impact_bytes);
  blocks_ = bytes.substr(table_bytes + impact_bytes);
}

EncodedPostings EncodedPostings::parse(std::string_view bytes, std::uint32_t doc_freq,
                                       std::size_t num_docs) {
  if (doc_freq == 0) throw std::runtime_error("empty posting list");
  // Without this a corrupt df could make idf negative or NaN.
  if (doc_freq > num_docs) throw std::runtime_error("posting list longer than the segment");
  const std::size_t table_bytes = index::num_blocks(doc_freq) * kBlockInfoBytes;
  if (bytes.size() < table_bytes) throw std::runtime_error("truncated block table");
  // The last entry's impacts_end is the size of the impacts.
  if (load_u32(bytes.data() + table_bytes - kBlockInfoBytes + 8) > bytes.size() - table_bytes) {
    throw std::runtime_error("truncated impacts");
  }
  const EncodedPostings postings(doc_freq, bytes);

  BlockInfo previous;
  for (std::size_t block = 0; block < postings.num_blocks(); ++block) {
    const BlockInfo info = postings.block_info(block);
    if ((block > 0 && info.last_doc <= previous.last_doc) || info.last_doc >= num_docs) {
      throw std::runtime_error("bad DocId in block table");
    }
    if (info.end <= previous.end || info.end > postings.blocks_.size()) {
      throw std::runtime_error("bad block size in block table");
    }
    if (info.impacts_end <= previous.impacts_end) {  // every block has at least one impact
      throw std::runtime_error("bad impacts size in block table");
    }
    previous = info;
  }
  if (previous.end != postings.blocks_.size()) {
    throw std::runtime_error("posting list has unused bytes");
  }
  return postings;
}

std::size_t EncodedPostings::find_block(std::size_t first, DocId target) const noexcept {
  const std::size_t n = num_blocks();
  // Probe first, first + 1, first + 3, first + 7, ... until a block ends at or after target.
  std::size_t low = first;  // every block in [first, low) ends before target
  std::size_t probe = first;
  std::size_t step = 1;
  while (probe < n && block_info(probe).last_doc < target) {
    low = probe + 1;
    probe += step;
    step *= 2;
  }
  // The answer is in [low, probe]: block `probe`, if it exists, ends at or after target.
  // Binary search for it.
  std::size_t high = std::min(probe, n);
  while (low < high) {
    const std::size_t mid = low + (high - low) / 2;
    if (block_info(mid).last_doc < target) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  return low;
}

PostingCursor::PostingCursor(const EncodedPostings& postings) : postings_(postings) {
  load_block(0);  // parse() guarantees at least one block
}

void PostingCursor::next() {
  ++pos_;
  if (pos_ == count_ && block_ + 1 < postings_.num_blocks()) load_block(block_ + 1);
}

void PostingCursor::advance(DocId target) {
  if (doc() >= target) return;  // also true at the end
  if (postings_.block_info(block_).last_doc < target) {
    // Skip the blocks that end before target using the table alone, without decoding them.
    const std::size_t block = postings_.find_block(block_ + 1, target);
    if (block == postings_.num_blocks()) {  // every DocId in the list is below target
      pos_ = count_;
      return;
    }
    load_block(block);
  }
  // The current block ends at or after target, so the first DocId >= target is in it. Binary
  // search for it, without branching on the data: each step halves [first, first + length] with
  // a conditional move. Where target falls is unpredictable, so the branches of std::lower_bound
  // would often be mispredicted; this was measurably faster (see docs/DESIGN.md).
  const DocId* first = docs_.data() + pos_;
  std::size_t length = count_ - pos_;  // >= 1, as doc() < target
  while (length > 1) {
    const std::size_t half = length / 2;
    first = first[half] < target ? first + half : first;
    length -= half;
  }
  pos_ = static_cast<std::size_t>(first - docs_.data()) + (*first < target ? 1 : 0);
}

void PostingCursor::load_block(std::size_t block) {
  const BlockInfo info = postings_.block_info(block);
  std::size_t begin = 0;
  DocId doc = 0;  // the DocId the first gap is taken from
  if (block > 0) {
    const BlockInfo previous = postings_.block_info(block - 1);
    begin = previous.end;
    doc = previous.last_doc;
  }
  const std::size_t count = block_count(postings_.doc_freq(), block);
  const char* pos = postings_.blocks().data() + begin;
  const char* const end = postings_.blocks().data() + info.end;

  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t gap = read_varint(pos, end);
    // DocIds strictly increase, so every gap is at least 1, except that the list's very first
    // DocId may be 0. No DocId may pass the block's last one (this also rules out overflow).
    if ((gap == 0 && (block > 0 || i > 0)) || gap > info.last_doc - doc) corrupt();
    doc += gap;
    docs_[i] = doc;
  }
  if (doc != info.last_doc) corrupt();
  for (std::size_t i = 0; i < count; ++i) {
    freqs_[i] = read_varint(pos, end);
    if (freqs_[i] == 0) corrupt();
  }
  if (pos != end) corrupt();  // the block must use exactly its bytes

  block_ = block;
  count_ = count;
  pos_ = 0;
}

}  // namespace seekr::index
