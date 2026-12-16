#pragma once

#include <filesystem>
#include <functional>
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

// Calls `visit` with every document of a JSONL file, in order. Blank lines are skipped. Throws
// std::runtime_error, naming the file and the line, if the file can't be read, a line is invalid
// or `visit` throws. Queries can be read this way too: BEIR gives them the same format.
void for_each_document(const std::filesystem::path& path,
                       const std::function<void(CorpusDocument)>& visit);

// The text to index for a document: its title and its text, separated by a space so the last
// word of one doesn't run into the first word of the other. Pyserini's BM25 baselines on BEIR
// index the same text.
std::string searchable_text(const CorpusDocument& document);

}  // namespace seekr
