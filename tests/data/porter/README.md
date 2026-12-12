# Porter stemmer test vocabulary

`voc.txt` holds 23,531 English words, and `output.txt` holds the stem of each one, line for line.
They are the official test files for Martin Porter's reference implementation of the Porter
stemmer. They were downloaded on 2026-12-12 from https://tartarus.org/martin/PorterStemmer/ and
are used by `tests/text/porter_stemmer_test.cpp`.

**Licence.** The source page says the material there is "completely free for any purpose", and
that its licensing terms are "never more restrictive than the BSD License".

| File | SHA-256 |
|---|---|
| voc.txt | `59c1112775c40d8285096a1e064afe083be3e49aa5a33aa025e9858b36881072` |
| output.txt | `f47f840165b852c525a3d2161cc72c1f56100967c0a6bad9359d44421c57dc2a` |

The Snowball project publishes a different, larger Porter vocabulary
(snowballstem/snowball-data). That one targets Snowball's implementation, not the reference C
version, so it is not used here.
