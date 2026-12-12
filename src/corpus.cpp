#include "seekr/corpus.hpp"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>

namespace seekr {
namespace {

using Json = nlohmann::json;

std::string string_field(const Json& object, const char* name) {
  const auto it = object.find(name);
  if (it == object.end()) throw std::runtime_error(std::string("missing \"") + name + "\"");
  if (!it->is_string()) throw std::runtime_error(std::string("\"") + name + "\" is not a string");
  return it->get<std::string>();
}

}  // namespace

CorpusDocument parse_corpus_line(std::string_view line) {
  Json json;
  try {
    json = Json::parse(line);
  } catch (const Json::parse_error& error) {
    throw std::runtime_error(std::string("invalid JSON: ") + error.what());
  }
  if (!json.is_object()) throw std::runtime_error("expected a JSON object");

  CorpusDocument document;
  document.id = string_field(json, "_id");
  if (document.id.empty()) throw std::runtime_error("\"_id\" is empty");
  document.text = string_field(json, "text");
  if (const auto title = json.find("title"); title != json.end() && !title->is_null()) {
    document.title = string_field(json, "title");
  }
  return document;
}

std::string searchable_text(const CorpusDocument& document) {
  if (document.title.empty()) return document.text;
  return document.title + ' ' + document.text;
}

}  // namespace seekr
