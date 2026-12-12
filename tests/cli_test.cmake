# End-to-end test of seekr-index and seekr-search, run by CTest as a CMake script:
#   cmake -DSEEKR_INDEX=... -DSEEKR_SEARCH=... -DCORPUS=... -DWORK_DIR=... -P cli_test.cmake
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

file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

# --- Indexing -----------------------------------------------------------------
run(0 "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/index")
if(NOT ERR MATCHES "indexed 5 documents")
  message(FATAL_ERROR "unexpected seekr-index output:\n${ERR}")
endif()

# The same corpus gives a byte-identical index.
run(0 "${SEEKR_INDEX}" "${CORPUS}" "${WORK_DIR}/index2")
file(SHA256 "${WORK_DIR}/index/index.bin" first)
file(SHA256 "${WORK_DIR}/index2/index.bin" second)
if(NOT first STREQUAL second)
  message(FATAL_ERROR "indexing the same corpus twice gave different files")
endif()

# --- Searching ----------------------------------------------------------------
expect_hits("coffee;cafe" "coffee")
expect_hits("coffee;cafe" "COFFEE!")  # queries are analyzed like documents
# OR: "cafe" has both words once; "coffee" and "tea" one word three times each. BM25 saturates in
# term frequency, so matching both words wins. "coffee" and "tea" tie exactly (same tf, length
# and idf), and the lower DocId goes first.
expect_hits("cafe;coffee;tea" "coffee tea")
expect_hits("cafe;coffee;tea" "coffee tea" --mode or)
expect_hits("cafe" "coffee tea" --mode and)
expect_hits("coffee;tea" "brewed")
expect_hits("coffee" "brewed" -k 1)  # a tie: the lower DocId is kept
expect_hits("" "brewed" -k 0)
expect_hits("press" "printing")
expect_hits("coffee;cafe" "coffee" --k1 1.2 --b 0.75)
expect_hits("" "zebra")  # no document has it
expect_hits("" "coffee zebra" --mode and)
expect_hits("coffee;cafe" "coffee zebra" --mode or)
expect_hits("" "the")  # only a stopword

# --- Errors -------------------------------------------------------------------
expect_error(2 "usage: seekr-index" "${SEEKR_INDEX}")
expect_error(1 "cannot open" "${SEEKR_INDEX}" "${WORK_DIR}/missing.jsonl" "${WORK_DIR}/x")
file(WRITE "${WORK_DIR}/bad.jsonl" "{\"_id\": \"a\", \"text\": \"ok\"}\n{\"_id\": \"b\", \"text\": \n")
expect_error(1 "bad\\.jsonl:2: invalid JSON" "${SEEKR_INDEX}" "${WORK_DIR}/bad.jsonl" "${WORK_DIR}/x")
file(WRITE "${WORK_DIR}/no_id.jsonl" "{\"text\": \"no id\"}\n")
expect_error(1 "no_id\\.jsonl:1: missing \"_id\"" "${SEEKR_INDEX}" "${WORK_DIR}/no_id.jsonl" "${WORK_DIR}/x")

expect_error(2 "usage: seekr-search" "${SEEKR_SEARCH}")
expect_error(2 "expected an index directory and a query" "${SEEKR_SEARCH}" "${WORK_DIR}/index")
expect_error(2 "-k needs a value" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" -k)
expect_error(2 "invalid value for -k: 'ten'" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" -k ten)
expect_error(2 "invalid value for -k: '-1'" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" -k -1)
expect_error(2 "invalid value for --mode: 'xor'" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --mode xor)
expect_error(2 "unknown option --verbose" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --verbose)
expect_error(1 "b must be in \\[0, 1\\]" "${SEEKR_SEARCH}" "${WORK_DIR}/index" "coffee" --b 2)
expect_error(1 "cannot open" "${SEEKR_SEARCH}" "${WORK_DIR}/missing" "coffee")
file(WRITE "${WORK_DIR}/corrupt/index.bin" "not an index")
expect_error(1 "not a Seekr index" "${SEEKR_SEARCH}" "${WORK_DIR}/corrupt" "coffee")
