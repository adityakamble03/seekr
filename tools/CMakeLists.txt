# Command-line tools: thin main()s over the library that add argument parsing, file I/O and timing.
add_executable(seekr-index seekr_index.cpp)
target_link_libraries(seekr-index PRIVATE seekr seekr_warnings)

add_executable(seekr-search seekr_search.cpp)
target_link_libraries(seekr-search PRIVATE seekr seekr_warnings)

add_executable(seekr-embed seekr_embed.cpp)
target_link_libraries(seekr-embed PRIVATE seekr seekr_warnings)
