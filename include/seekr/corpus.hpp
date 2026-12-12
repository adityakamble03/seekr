#pragma once

#include <string>
#include <string_view>

namespace seekr {

// One document of a corpus in BEIR's JSONL format: one JSON object per line, such as
//   {"_id": "4983", "title": "Microstructural development of ...", "text": "Alterations of ...",
//    "metadata": {}}
struct CorpusDocument {
  std::string id;
  std::string title;
  std::string text;
};

// Parses one line. "_id" (non-empty) and "text" must be strings; "title" may be a string, null or
// absent; other fields are ignored. Throws std::runtime_error otherwise, or if the JSON is invalid.
CorpusDocument parse_corpus_line(std::string_view line);

// The text to index for a document: its title and its text, separated by a space so the last
// word of one doesn't run into the first word of the other. Pyserini's BM25 baselines on BEIR
// index the same text.
std::string searchable_text(const CorpusDocument& document);

}  // namespace seekr
