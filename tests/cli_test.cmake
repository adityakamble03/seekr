# End-to-end test of the command-line tools, run by CTest as a CMake script:
#   cmake -DSEEKR_INDEX=... -DSEEKR_SEARCH=... -DSEEKR_EMBED=... -DDATA_DIR=... -DWORK_DIR=...
#         -P cli_test.cmake
# It checks exit codes, the ranked ids printed and the error messages. Score values are only
# checked for format here; the unit tests check them.
#
# The corpus (tests/data/tiny_corpus.jsonl), after analysis:
#   0 coffee  coffe coffe brew from roast coffe bean             (7 terms)
#   1 tea     tea tea brew from leav tea plant                   (7 terms)
#   2 cafe    cafe cultur cafe serv coffe tea it guest           (8 terms)
#   3 beans   bean lentil legum                                  (3 terms)
#   4 press   print press chang histori                          (4 terms)
# (Line 4 of the file is blank and is skipped; "beans" has an empty title, "press" none.)

cmake_minimum_required(VERSION 3.25)

# run(<expected exit code> <command> [args...]): runs the command, fails the test if its exit
# code differs, and sets OUT and ERR to its stdout and stderr.
function(run expected_exit)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE exit OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT exit STREQUAL expected_exit)
    list(JOIN ARGN " " command)
    message(FATAL_ERROR "`${command}` exited with ${exit}, expected ${expected_exit}\n"
                        "stdout:\n${out}\nstderr:\n${err}")
  endif()
  set(OUT "${out}" PARENT_SCOPE)
  set(ERR "${err}" PARENT_SCOPE)
endfunction()

# expect_hits(<id;id;...> <search args...>): runs seekr-search on the test index and checks that
# it prints exactly these ids, in this order, each as "<rank>\t<id>\t<score with 4 decimals>".
function(expect_hits expected_ids)
  run(0 "${SEEKR_SEARCH}" "${WORK_DIR}/index" ${ARGN})
  set(expected "")
  set(rank 0)
  foreach(id IN LISTS expected_ids)
    math(EXPR rank "${rank} + 1")
    string(APPEND expected "${rank}\t${id}\tSCORE\n")
  endforeach()
  string(REGEX REPLACE "\t[0-9]+\\.[0-9][0-9][0-9][0-9]\n" "\tSCORE\n" actual "${OUT}")
  if(NOT actual STREQUAL expected)
    list(JOIN ARGN " " query)
    message(FATAL_ERROR "seekr-search ${query}\nexpected:\n${expected}\ngot:\n${OUT}")
  endif()
endfunction()

# expect_error(<expected exit code> <stderr regex> <command> [args...])
function(expect_error expected_exit pattern)
  run(${expected_exit} ${ARGN})
  if(NOT ERR MATCHES "${pattern}")
    list(JOIN ARGN " " command)
    message(FATAL_ERROR "`${command}`: stderr doesn't match '${pattern}':\n${ERR}")
  endif()
endfunction()

set(CORPUS "${DATA_DIR}/tiny_corpus.jsonl")
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

# --- Indexing -----------------------------------------------------------------
run(0 "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/index")
if(NOT ERR MATCHES "indexed 5 documents" OR NOT ERR MATCHES "1 segments, 24 postings")
  message(FATAL_ERROR "unexpected seekr-index output:\n${ERR}")
endif()

# The same corpus gives byte-identical files.
run(0 "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/index2")
foreach(file manifest.json seg-000001.seg)
  file(SHA256 "${WORK_DIR}/index/${file}" first)
  file(SHA256 "${WORK_DIR}/index2/${file}" second)
  if(NOT first STREQUAL second)
    message(FATAL_ERROR "indexing the same corpus twice gave different ${file} files")
  endif()
endforeach()

# --- Searching ----------------------------------------------------------------
expect_hits("coffee;cafe" "coffee")
expect_hits("coffee;cafe" "COFFEE!")  # queries are analyzed like documents
# OR: "cafe" has both words once; "coffee" and "tea" one word three times each. BM25 saturates in
# term frequency, so matching both words wins. "coffee" and "tea" tie exactly (same tf, length
# and idf), and the lower DocId goes first.
expect_hits("cafe;coffee;tea" "coffee tea")
expect_hits("cafe;coffee;tea" "coffee tea" --match or)
expect_hits("cafe" "coffee tea" --match and)
expect_hits("coffee;tea" "brewed")
expect_hits("coffee" "brewed" -k 1)  # a tie: the lower DocId is kept
expect_hits("" "brewed" -k 0)
expect_hits("press" "printing")
expect_hits("coffee;cafe" "coffee" --k1 1.2 --b 0.75)
expect_hits("" "zebra")  # no document has it
expect_hits("" "coffee zebra" --match and)
expect_hits("coffee;cafe" "coffee zebra" --match or)
expect_hits("" "the")  # only a stopword
foreach(algorithm exhaustive wand bmw)
  expect_hits("cafe;coffee;tea" "coffee tea" --algorithm ${algorithm})
  expect_hits("coffee" "coffee tea brewed" -k 1 --algorithm ${algorithm})
endforeach()

# --- Segments -------------------------------------------------------------------
# One segment per document, or per two: the output, scores included, is exactly the same as from
# one segment, because BM25's statistics are taken over the whole index.
foreach(segment_docs 1 2)
  run(0 "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/split${segment_docs}" --segment-docs ${segment_docs})
  foreach(query "coffee" "coffee tea" "brewed beans printing" "tea")
    run(0 "${SEEKR_SEARCH}" "${WORK_DIR}/index" "${query}" -k 10)
    set(expected "${OUT}")
    run(0 "${SEEKR_SEARCH}" "${WORK_DIR}/split${segment_docs}" "${query}" -k 10)
    if(NOT OUT STREQUAL expected)
      message(FATAL_ERROR "'${query}' on ${segment_docs}-document segments:\n${OUT}\n"
                          "on one segment:\n${expected}")
    endif()
  endforeach()
endforeach()
if(NOT EXISTS "${WORK_DIR}/split1/seg-000005.seg" OR EXISTS "${WORK_DIR}/split1/seg-000006.seg")
  message(FATAL_ERROR "--segment-docs 1 should write five segments")
endif()

# --- Vectors --------------------------------------------------------------------
# tiny_corpus.f32 holds the documents' real embeddings, and tiny_query.f32 that of "a hot beverage
# in the morning", which shares no word with any document.
run(0 "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/vectors" --embeddings "${DATA_DIR}/tiny_corpus.f32" --threads 2)
if(NOT ERR MATCHES "HNSW graph of 5 vectors")
  message(FATAL_ERROR "unexpected seekr-index output:\n${ERR}")
endif()
set(VECTOR_SEARCH "${SEEKR_SEARCH}" "${WORK_DIR}/vectors" "printing coffee" --query-vector "${DATA_DIR}/tiny_query.f32")

# expect_vector_hits(<id;id;...> <options...>): like expect_hits(), for VECTOR_SEARCH.
function(expect_vector_hits expected_ids)
  run(0 ${VECTOR_SEARCH} ${ARGN})
  string(REGEX REPLACE "[0-9]+\t([a-z]+)\t[0-9.]+\n" "\\1;" actual "${OUT}")
  if(NOT actual STREQUAL "${expected_ids};")
    message(FATAL_ERROR "${ARGN}\nexpected: ${expected_ids};\ngot:      ${actual}")
  endif()
endfunction()
expect_vector_hits("press;coffee;cafe" --mode lexical)
expect_vector_hits("cafe;coffee;tea;press;beans" --mode semantic)
expect_vector_hits("cafe;coffee;press;tea;beans" --mode hybrid)  # press is 1st and 4th
expect_vector_hits("cafe;coffee" --mode hybrid -k 2 --candidates 3 --ef 5)
# At its extremes, the weighted sum is one side's ranking.
expect_vector_hits("press;coffee" --mode hybrid -k 2 --fusion weighted --alpha 0)
expect_vector_hits("cafe;coffee;tea;press;beans" --mode hybrid --fusion weighted --alpha 1)

# --- Errors -------------------------------------------------------------------
expect_error(2 "usage: seekr-index" "${SEEKR_INDEX}")
expect_error(2 "--segment-docs must be at least 1" "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/x" --segment-docs 0)
expect_error(2 "unknown option --merge" "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/x" --merge)
expect_error(1 "cannot open" "${SEEKR_INDEX}" "${WORK_DIR}/missing.jsonl" "${WORK_DIR}/x")
expect_error(1 "already holds an index" "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/index")
file(WRITE "${WORK_DIR}/bad.jsonl" "{\"_id\": \"a\", \"text\": \"ok\"}\n{\"_id\": \"b\", \"text\": \n")
expect_error(1 "bad\\.jsonl:2: invalid JSON" "${SEEKR_INDEX}" "${WORK_DIR}/bad.jsonl" "${WORK_DIR}/bad")
file(WRITE "${WORK_DIR}/no_id.jsonl" "{\"text\": \"no id\"}\n")
expect_error(1 "no_id\\.jsonl:1: missing \"_id\"" "${SEEKR_INDEX}" "${WORK_DIR}/no_id.jsonl" "${WORK_DIR}/no_id")

expect_error(2 "expected an input and an output file" "${SEEKR_EMBED}" "${CORPUS}")
expect_error(2 "--model is required" "${SEEKR_EMBED}" "${CORPUS}" "${WORK_DIR}/x.f32")
expect_error(2 "--threads must be at least 1" "${SEEKR_EMBED}" "${CORPUS}" "${WORK_DIR}/x.f32" --model x --threads 0)
# Fails with or without ONNX Runtime in the build, for different reasons.
expect_error(1 "seekr-embed: " "${SEEKR_EMBED}" "${CORPUS}" "${WORK_DIR}/x.f32" --model "${WORK_DIR}/missing")

expect_error(1 "tiny_query\\.f32 was not made from" "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/wrong" --embeddings "${DATA_DIR}/tiny_query.f32")
if(EXISTS "${WORK_DIR}/wrong")
  message(FATAL_ERROR "a wrong vector file should leave no index behind")
endif()
expect_error(2 "--threads must be at least 1" "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/x" --threads 0)
expect_error(2 "needs either --model or --query-vector" "${SEEKR_SEARCH}" "${WORK_DIR}/vectors" "coffee" --mode hybrid)
expect_error(2 "needs either --model or --query-vector" ${VECTOR_SEARCH} --mode hybrid --model x)
expect_error(1 "expected one vector, found 5" "${SEEKR_SEARCH}" "${WORK_DIR}/vectors" "coffee" --mode hybrid --query-vector "${DATA_DIR}/tiny_corpus.f32")
expect_error(1 "has no vectors" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --mode semantic --query-vector "${DATA_DIR}/tiny_query.f32")
expect_error(1 "alpha must be in" ${VECTOR_SEARCH} --mode hybrid --fusion weighted --alpha 2)

expect_error(2 "usage: seekr-search" "${SEEKR_SEARCH}")
expect_error(2 "expected an index directory and a query" "${SEEKR_SEARCH}" "${WORK_DIR}/index")
expect_error(2 "-k needs a value" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" -k)
expect_error(2 "invalid value for -k: 'ten'" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" -k ten)
expect_error(2 "invalid value for -k: '-1'" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" -k -1)
expect_error(2 "invalid value for --match: 'xor' .expected or, and." "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --match xor)
expect_error(2 "invalid value for --mode: 'xor'" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --mode xor)
expect_error(2 "invalid value for --algorithm: 'fast'" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --algorithm fast)
expect_error(2 "unknown option --verbose" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --verbose)
expect_error(1 "b must be in \\[0, 1\\]" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --b 2)
expect_error(1 "no index in" "${SEEKR_SEARCH}" "${WORK_DIR}/missing" "coffee")
file(MAKE_DIRECTORY "${WORK_DIR}/corrupt")
file(WRITE "${WORK_DIR}/corrupt/manifest.json" "{\"format_version\": 2}")
expect_error(1 "manifest\\.json: \"next_file\" missing" "${SEEKR_SEARCH}" "${WORK_DIR}/corrupt" "coffee")
file(WRITE "${WORK_DIR}/corrupt/manifest.json" "{\"format_version\": 2, \"next_file\": 2, \"segments\": [1]}")
file(WRITE "${WORK_DIR}/corrupt/seg-000001.seg" "not a segment")
expect_error(1 "seg-000001\\.seg: not a Seekr segment" "${SEEKR_SEARCH}" "${WORK_DIR}/corrupt" "coffee")
