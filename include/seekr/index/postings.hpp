#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "seekr/index/encoding.hpp"
#include "seekr/index/inverted_index.hpp"

namespace seekr::index {

// The on-disk format of one term's posting list (see docs/DESIGN.md):
//
//   block table:  one 12-byte BlockInfo per block
//   impacts:      each block's impacts (see Impact), as varint pairs: frequency, length
//   blocks:       back to back; each holds up to kBlockSize postings as
//                 varint DocId gaps, then varint term frequencies
//
// A block's first gap is from the previous block's last DocId (from 0 for the first block), so
// each block decodes on its own. The table lets a cursor skip blocks without decoding them, and
// the impacts give the best BM25 score in a block without decoding it, for Block-Max WAND.
inline constexpr std::size_t kBlockSize = 128;
inline constexpr std::size_t kBlockInfoBytes = 12;

constexpr std::size_t num_blocks(std::size_t doc_freq) noexcept {
  return (doc_freq + kBlockSize - 1) / kBlockSize;
}

// One block table entry: three little-endian uint32_t, in this order.
struct BlockInfo {
  DocId last_doc = 0;             // the block's last (largest) DocId
  std::uint32_t end = 0;          // offset just past the block's bytes, from the first block's
  std::uint32_t impacts_end = 0;  // offset just past the block's impacts, from the first block's

  friend bool operator==(const BlockInfo&, const BlockInfo&) = default;
};

// A (term frequency, document length) pair of a posting. A block's impacts are the pairs of its
// postings that no other posting in the block beats on both counts: none has an equal or higher
// frequency in an equally long or shorter document. BM25 rises with the frequency and falls with
// the length, for any k1 and b, so the block's best posting always has one of these pairs: the
// highest score over the impacts is the block's exact maximum, computed at query time. (Lucene
// stores the same, under the same name.) A block has a handful of impacts, rarely more than ten.
struct Impact {
  std::uint32_t freq = 0;
  std::uint32_t length = 0;

  friend bool operator==(const Impact&, const Impact&) = default;
};

// Appends the encoding of the posting list (docs, freqs) to `out`. doc_lengths[d] is document
// d's length, for the impacts. Throws std::invalid_argument unless docs is non-empty, strictly
// increasing and below doc_lengths.size(), and freqs has the same size and no zero. Throws
// std::length_error if the blocks or the impacts take 4 GiB or more (offsets are 32 bits).
void encode_postings(std::span<const DocId> docs, std::span<const std::uint32_t> freqs,
                     std::span<const std::uint32_t> doc_lengths, std::string& out);

// One term's encoded posting list, as stored in a segment: a view of its bytes, not yet decoded.
class EncodedPostings {
 public:
  // Splits `bytes` into the block table, the impacts and the blocks, and checks the table: last
  // DocIds, block ends and impact ends strictly increasing, within the bytes and below num_docs.
  // Throws std::runtime_error if not. A PostingCursor and for_each_impact() can then never read
  // outside `bytes`; they check what they decode. (Whether the impacts are really those of the
  // block is not checked: wrong ones could only make Block-Max WAND skip too much or too little.)
  static EncodedPostings parse(std::string_view bytes, std::uint32_t doc_freq,
                               std::size_t num_docs);

  std::uint32_t doc_freq() const noexcept { return doc_freq_; }
  std::size_t num_blocks() const noexcept { return index::num_blocks(doc_freq_); }

  // Entry `block` of the block table. Precondition: block < num_blocks(). (Defined here, to be
  // inlined: the search reads the table in its inner loop.)
  BlockInfo block_info(std::size_t block) const noexcept {
    const char* entry = table_.data() + block * kBlockInfoBytes;
    return {.last_doc = load_u32(entry),
            .end = load_u32(entry + 4),
            .impacts_end = load_u32(entry + 8)};
  }

  // The first block at or after `first` whose last DocId is >= target, or num_blocks() if there
  // is none. Like PostingCursor::advance(), it gallops: O(log d) table lookups to skip d blocks.
  std::size_t find_block(std::size_t first, DocId target) const noexcept;

  // Calls visit(Impact) for each impact of `block` (precondition: block < num_blocks()). Throws
  // std::runtime_error if they are corrupt.
  template <typename Visitor>
  void for_each_impact(std::size_t block, Visitor visit) const {
    const char* pos = impacts_.data() + (block == 0 ? 0 : block_info(block - 1).impacts_end);
    const char* const end = impacts_.data() + block_info(block).impacts_end;
    while (pos != end) {
      const std::uint32_t freq = read_varint(pos, end);
      visit(Impact{.freq = freq, .length = read_varint(pos, end)});
    }
  }

  std::string_view blocks() const noexcept { return blocks_; }

 private:
  // Segment parse()s every list once, when it is opened, and later builds them with this
  // constructor, without checking each block table again on every lookup.
  friend class Segment;

  // Precondition: `bytes` holds at least the table, and the impacts its last entry claims.
  EncodedPostings(std::uint32_t doc_freq, std::string_view bytes);

  std::uint32_t doc_freq_;
  std::string_view table_;
  std::string_view impacts_;
  std::string_view blocks_;
};

// Walks an encoded posting list in increasing DocId order. It decodes one block at a time into a
// buffer of kBlockSize postings, and skips blocks with the block table, so advancing far ahead
// decodes only the block it lands in. The bytes must outlive the cursor.
//
// Decoding checks the data against the block table: gaps must keep DocIds increasing and end
// exactly at the block's last DocId, frequencies must be non-zero, and the block must use exactly
// its bytes. Corrupt data throws std::runtime_error from the constructor, next() or advance().
class PostingCursor {
 public:
  explicit PostingCursor(const EncodedPostings& postings);  // on the first posting

  // The current document, or kNoMoreDocs once the list is used up.
  DocId doc() const noexcept { return pos_ < count_ ? docs_[pos_] : kNoMoreDocs; }
  // The current document's term frequency. Precondition: doc() != kNoMoreDocs.
  std::uint32_t freq() const noexcept { return freqs_[pos_]; }
  // The block the cursor is in.
  std::size_t block() const noexcept { return block_; }
  const EncodedPostings& postings() const noexcept { return postings_; }

  // Moves to the next posting. Precondition: doc() != kNoMoreDocs.
  void next();
  // Moves to the first posting whose DocId is >= target (stays put if it is already on one).
  void advance(DocId target);

 private:
  void load_block(std::size_t block);

  EncodedPostings postings_;
  std::size_t block_ = 0;  // the decoded block
  std::size_t count_ = 0;  // postings in the decoded block
  std::size_t pos_ = 0;    // the current posting in docs_/freqs_; == count_ at the end
  std::array<DocId, kBlockSize> docs_{};
  std::array<std::uint32_t, kBlockSize> freqs_{};
};

}  // namespace seekr::index
