#include "seekr/index/postings.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "seekr/index/inverted_index.hpp"

namespace seekr::index {
namespace {

using Lengths = std::vector<std::uint32_t>;

// Random lengths of 1-1000 for `num_docs` documents.
Lengths random_lengths(std::mt19937& rng, std::size_t num_docs) {
  Lengths lengths(num_docs);
  for (std::uint32_t& length : lengths) {
    length = std::uniform_int_distribution<std::uint32_t>(1, 1000)(rng);
  }
  return lengths;
}

// `size` distinct random DocIds below num_docs, sorted, with random frequencies: mostly small,
// some huge, so that gaps and frequencies take varints of every length.
PostingList random_list(std::mt19937& rng, std::size_t size, std::size_t num_docs) {
  std::vector<DocId> all(num_docs);
  std::iota(all.begin(), all.end(), DocId{0});
  std::ranges::shuffle(all, rng);
  PostingList list;
  list.docs.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(size));
  std::ranges::sort(list.docs);
  for (std::size_t i = 0; i < size; ++i) {
    const bool huge = std::uniform_int_distribution<int>(0, 20)(rng) == 0;
    list.freqs.push_back(
        std::uniform_int_distribution<std::uint32_t>(1, huge ? 4'000'000u : 3u)(rng));
  }
  return list;
}

std::string encode(const PostingList& list, const Lengths& lengths) {
  std::string out;
  encode_postings(list.docs, list.freqs, lengths, out);
  return out;
}

EncodedPostings parse(std::string_view bytes, const PostingList& list, std::size_t num_docs) {
  return EncodedPostings::parse(bytes, static_cast<std::uint32_t>(list.docs.size()), num_docs);
}

PostingList decode(const EncodedPostings& postings) {
  PostingList list;
  for (PostingCursor cursor(postings); cursor.doc() != kNoMoreDocs; cursor.next()) {
    list.docs.push_back(cursor.doc());
    list.freqs.push_back(cursor.freq());
  }
  return list;
}

TEST(Postings, RoundTripListsOfEverySizeAroundBlockBoundaries) {
  std::mt19937 rng(1);
  const Lengths lengths = random_lengths(rng, 5000);
  for (const std::size_t size :
       std::vector<std::size_t>{1, 2, 127, 128, 129, 255, 256, 257, 1000, 5000}) {
    const PostingList list = random_list(rng, size, lengths.size());
    const std::string bytes = encode(list, lengths);
    const EncodedPostings postings = parse(bytes, list, lengths.size());
    EXPECT_EQ(postings.doc_freq(), size);
    EXPECT_EQ(postings.num_blocks(), (size + 127) / 128);
    EXPECT_EQ(decode(postings), list) << size;
  }
}

TEST(Postings, HandleTheFirstAndLastPossibleDocIds) {
  const Lengths lengths(10, 1);
  const PostingList list{{0, 9}, {1, 1}};
  const std::string bytes = encode(list, lengths);
  EXPECT_EQ(decode(parse(bytes, list, 10)), list);
}

TEST(Postings, SmallGapsAndFrequenciesTakeOneByteEach) {
  // DocIds 0..999, each with frequency 1 in a document of length 5: every gap (the first is 0,
  // then 1s) and every frequency fits in one byte, and each block has one impact, (1, 5), of two
  // bytes. With the 12-byte table entry per 128-posting block, that is about 2.1 bytes per
  // posting, against 8 for two plain uint32_t.
  const Lengths lengths(1000, 5);
  PostingList list;
  for (DocId doc = 0; doc < 1000; ++doc) {
    list.docs.push_back(doc);
    list.freqs.push_back(1);
  }
  EXPECT_EQ(encode(list, lengths).size(), num_blocks(1000) * (kBlockInfoBytes + 2) + 2 * 1000);
}

// The impacts of `block`, sorted.
std::vector<Impact> impacts_of(const EncodedPostings& postings, std::size_t block) {
  std::vector<Impact> impacts;
  postings.for_each_impact(block, [&](Impact impact) { impacts.push_back(impact); });
  std::ranges::sort(impacts, {}, &Impact::freq);
  return impacts;
}

TEST(Postings, TheBlockTableSummarizesEachBlock) {
  std::mt19937 rng(2);
  // Few distinct lengths and frequencies, so that some pairs repeat and some beat others.
  Lengths lengths(2000);
  for (std::uint32_t& length : lengths)
    length = std::uniform_int_distribution<std::uint32_t>(1, 30)(rng);
  PostingList list = random_list(rng, 300, lengths.size());
  for (std::uint32_t& freq : list.freqs)
    freq = std::uniform_int_distribution<std::uint32_t>(1, 6)(rng);
  const std::string bytes = encode(list, lengths);
  const EncodedPostings postings = parse(bytes, list, lengths.size());
  ASSERT_EQ(postings.num_blocks(), 3u);  // 128 + 128 + 44

  std::uint32_t previous_end = 0;
  for (std::size_t block = 0; block < 3; ++block) {
    const std::size_t first = block * kBlockSize;
    const std::size_t last = std::min(first + kBlockSize, list.docs.size());
    // The impacts, by definition: the distinct pairs that no other pair beats on both counts.
    std::vector<Impact> pairs;
    for (std::size_t i = first; i < last; ++i)
      pairs.push_back({list.freqs[i], lengths[list.docs[i]]});
    std::vector<Impact> expected;
    for (const Impact& pair : pairs) {
      const bool beaten = std::ranges::any_of(pairs, [&](const Impact& other) {
        return other != pair && other.freq >= pair.freq && other.length <= pair.length;
      });
      if (!beaten && std::ranges::find(expected, pair) == expected.end()) expected.push_back(pair);
    }
    std::ranges::sort(expected, {}, &Impact::freq);

    const BlockInfo info = postings.block_info(block);
    EXPECT_EQ(info.last_doc, list.docs[last - 1]);
    EXPECT_GT(info.end, previous_end);
    EXPECT_EQ(impacts_of(postings, block), expected) << "block " << block;
    previous_end = info.end;
  }
  EXPECT_EQ(previous_end, postings.blocks().size());
}

TEST(PostingCursor, AdvanceMovesToTheFirstDocAtOrAfterTheTarget) {
  std::mt19937 rng(3);
  const Lengths lengths = random_lengths(rng, 100'000);
  const PostingList list = random_list(rng, 2000, lengths.size());
  const std::string bytes = encode(list, lengths);
  const EncodedPostings postings = parse(bytes, list, lengths.size());

  for (int round = 0; round < 200; ++round) {
    // Increasing targets, some close together (within a block), some far apart (many blocks).
    PostingCursor cursor(postings);
    DocId target = 0;
    while (true) {
      const bool far = std::uniform_int_distribution<int>(0, 3)(rng) == 0;
      target += std::uniform_int_distribution<DocId>(0, far ? 20'000u : 60u)(rng);
      cursor.advance(target);
      const auto expected = std::ranges::lower_bound(list.docs, target);
      if (expected == list.docs.end()) {
        EXPECT_EQ(cursor.doc(), kNoMoreDocs);
        break;
      }
      ASSERT_EQ(cursor.doc(), *expected) << "target " << target;
      ASSERT_EQ(cursor.freq(), list.freqs[static_cast<std::size_t>(expected - list.docs.begin())]);
    }
    cursor.advance(kNoMoreDocs);  // at the end, advancing changes nothing
    EXPECT_EQ(cursor.doc(), kNoMoreDocs);
  }
}

TEST(PostingCursor, AdvanceNeverMovesBackwards) {
  const Lengths lengths(1000, 1);
  PostingList list;
  for (DocId doc = 0; doc < 1000; doc += 3) {
    list.docs.push_back(doc);
    list.freqs.push_back(1);
  }
  const std::string bytes = encode(list, lengths);
  PostingCursor cursor(parse(bytes, list, lengths.size()));
  cursor.advance(500);
  EXPECT_EQ(cursor.doc(), 501u);
  cursor.advance(10);  // behind the cursor: it stays put
  EXPECT_EQ(cursor.doc(), 501u);
  cursor.advance(501);
  EXPECT_EQ(cursor.doc(), 501u);
  cursor.next();
  EXPECT_EQ(cursor.doc(), 504u);
}

TEST(PostingCursor, MixesNextAndAdvance) {
  std::mt19937 rng(4);
  const Lengths lengths = random_lengths(rng, 20'000);
  const PostingList list = random_list(rng, 3000, lengths.size());
  const std::string bytes = encode(list, lengths);
  const EncodedPostings postings = parse(bytes, list, lengths.size());

  for (int round = 0; round < 100; ++round) {
    PostingCursor cursor(postings);
    std::size_t expected = 0;  // index into list of the expected posting
    while (expected < list.docs.size()) {
      ASSERT_EQ(cursor.doc(), list.docs[expected]);
      if (std::uniform_int_distribution<int>(0, 1)(rng) == 0) {
        cursor.next();
        ++expected;
      } else {
        const DocId target =
            list.docs[expected] + std::uniform_int_distribution<DocId>(0, 2000)(rng);
        cursor.advance(target);
        expected = static_cast<std::size_t>(std::ranges::lower_bound(list.docs, target) -
                                            list.docs.begin());
      }
    }
    EXPECT_EQ(cursor.doc(), kNoMoreDocs);
  }
}

TEST(EncodedPostings, FindBlockAgreesWithALinearScan) {
  std::mt19937 rng(5);
  const Lengths lengths = random_lengths(rng, 10'000);
  const PostingList list = random_list(rng, 1500, lengths.size());  // 12 blocks
  const std::string bytes = encode(list, lengths);
  const EncodedPostings postings = parse(bytes, list, lengths.size());

  std::vector<DocId> targets{0, kNoMoreDocs};
  for (std::size_t block = 0; block < postings.num_blocks(); ++block) {
    const DocId last = postings.block_info(block).last_doc;
    targets.insert(targets.end(), {last - 1, last, last + 1});
  }
  for (std::size_t first = 0; first <= postings.num_blocks(); ++first) {
    for (const DocId target : targets) {
      std::size_t expected = first;
      while (expected < postings.num_blocks() && postings.block_info(expected).last_doc < target) {
        ++expected;
      }
      EXPECT_EQ(postings.find_block(first, target), expected) << first << ", " << target;
    }
  }
}

TEST(EncodePostings, RejectsInvalidLists) {
  const Lengths lengths(4, 1);
  std::string out;
  const auto expect_rejected = [&](const PostingList& list) {
    EXPECT_THROW(encode_postings(list.docs, list.freqs, lengths, out), std::invalid_argument);
  };
  expect_rejected({{}, {}});          // empty
  expect_rejected({{0, 1}, {1}});     // more ids than frequencies
  expect_rejected({{4}, {1}});        // no document 4
  expect_rejected({{1, 0}, {1, 1}});  // out of order
  expect_rejected({{1, 1}, {1, 1}});  // repeated document
  expect_rejected({{0, 2}, {1, 0}});  // zero frequency
  EXPECT_TRUE(out.empty());           // nothing written for a rejected list
}

TEST(EncodedPostings, ParseRejectsBadTables) {
  std::mt19937 rng(6);
  const Lengths lengths = random_lengths(rng, 1000);
  const PostingList list = random_list(rng, 300, lengths.size());
  const std::string bytes = encode(list, lengths);

  EXPECT_THROW(EncodedPostings::parse(bytes, 0, 1000), std::runtime_error);   // no postings
  EXPECT_THROW(EncodedPostings::parse(bytes, 300, 299), std::runtime_error);  // df > documents
  // A DocId in the table past the last document.
  EXPECT_THROW(parse(bytes, list, list.docs.back()), std::runtime_error);
  for (std::size_t size = 0; size < bytes.size(); ++size) {
    EXPECT_THROW(parse(bytes.substr(0, size), list, 1000), std::runtime_error) << size;
  }
  EXPECT_THROW(parse(bytes + '\0', list, 1000), std::runtime_error);  // unused bytes
}

TEST(PostingCursor, SurvivesAnySingleCorruptByte) {
  // Flipping any one byte must either fail parse() or decoding with std::runtime_error, or
  // decode to some valid list: never crash or read out of bounds (the ASan build checks; the
  // bytes are in a buffer of exactly their size).
  std::mt19937 rng(7);
  const Lengths lengths = random_lengths(rng, 600);
  const PostingList list = random_list(rng, 300, lengths.size());
  const std::string bytes = encode(list, lengths);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    std::vector<char> corrupt(bytes.begin(), bytes.end());
    corrupt[i] = static_cast<char>(corrupt[i] ^ 0x5A);
    try {
      const PostingList decoded =
          decode(parse(std::string_view(corrupt.data(), corrupt.size()), list, lengths.size()));
      EXPECT_EQ(std::ranges::adjacent_find(decoded.docs, std::ranges::greater_equal{}),
                decoded.docs.end());  // strictly increasing
      EXPECT_LT(decoded.docs.back(), lengths.size());
    } catch (const std::runtime_error&) {
      // rejected: fine
    }
  }
}

TEST(PostingCursor, RejectsBlocksThatDisagreeWithTheirTableEntries) {
  // Block 0 holds DocIds 0, 2, 4, ..., 254 (gaps 0, 2, 2, ...), block 1 holds 300 and 302 (gaps
  // 46 and 2), and every frequency is 1: one byte each. Each corruption below keeps the table
  // valid and every block its exact size, so only the check it names can catch it.
  const Lengths lengths(400, 1);
  PostingList list;
  for (DocId doc = 0; doc <= 254; doc += 2) list.docs.push_back(doc);
  list.docs.push_back(300);
  list.docs.push_back(302);
  list.freqs.assign(list.docs.size(), 1);
  const std::string bytes = encode(list, lengths);
  const EncodedPostings postings = parse(bytes, list, lengths.size());
  ASSERT_EQ(decode(postings), list);
  const auto block0 = static_cast<std::size_t>(postings.blocks().data() - bytes.data());
  const std::size_t block1 = block0 + postings.block_info(0).end;
  ASSERT_EQ(block1, block0 + 2 * kBlockSize);

  struct Change {
    std::size_t offset;
    char value;
  };
  const auto expect_rejected = [&](std::initializer_list<Change> changes, std::string_view what) {
    std::string corrupt = bytes;
    for (const Change& change : changes) corrupt[change.offset] = change.value;
    EXPECT_THROW(decode(parse(corrupt, list, lengths.size())), std::runtime_error) << what;
  };
  // DocIds 0, 1, 3, ..., 253: the gaps end before the table's last DocId.
  expect_rejected({{block0 + 1, 1}}, "last DocId");
  // 0, 0, 4, 6, ..., 254: a repeated DocId, though the gaps add up.
  expect_rejected({{block0 + 1, 0}, {block0 + 2, 4}}, "zero gap");
  // 254, 302: block 1 starts on block 0's last DocId.
  expect_rejected({{block1, 0}, {block1 + 1, 48}}, "zero gap after a block");
  expect_rejected({{block0 + kBlockSize, 0}}, "zero frequency");
}

}  // namespace
}  // namespace seekr::index
