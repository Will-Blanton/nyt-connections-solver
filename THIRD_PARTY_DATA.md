# Third-party lexical data

Current graph ingestion uses Linguabase and Princeton WordNet. Source files,
generated pools, databases, evaluation outputs and local backups remain ignored.
Pinned input hashes and download URLs are in [graph/sources.json](graph/sources.json);
build reports record source, pipeline and schema hashes.

## Linguabase 1.1

Credit: **IDEA.org, Linguabase**.

- Dataset and provenance: <https://huggingface.co/datasets/linguabase/linguabase>
- Publisher: <https://linguabase.org/>
- Declared license: [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)

The builder selects core English forms, intersects category `members_core`
with that vocabulary, and derives phrase templates, anagrams and literal spelling
patterns. Memberships retain the dataset URL and extraction tags. Source quality
is accepted for this baseline. The publisher's construction includes LLM
assistance; this ingestion pipeline runs no model inference.

## Princeton WordNet 3.0

Credit: **Princeton University, WordNet**.

- Project: <https://wordnet.princeton.edu/>
- License and copyright notice: <https://wordnet.princeton.edu/license-and-commercial-use>
- NLTK corpus distribution: <https://github.com/nltk/nltk_data>

The corpus archive retains WordNet's license and copyright notice. The builder
selects English lemmas present in core vocabulary and groups them through explicit
synset and lemma pointers. Memberships retain versioned synset keys and the
WordNet URL. Distribution of derived data must retain the applicable notices.

## Historical and optional solver resources

Earlier graph experiments remain in an ignored local archive, including their
source notices. Their Wiktionary, wordfreq and model-generated outputs are not
inputs to the current graph. Downloaded historical data remains local.

## CMU Pronouncing Dictionary

The graph uses the NLTK-distributed CMU Pronouncing Dictionary 0.7a. Credit:
**Carnegie Mellon University and CMUdict contributors**. The corpus archive
contains the copyright notice, conditions, acknowledgements and disclaimer;
retain them if redistributing source or derived data as required by its license.
Source: <https://www.speech.cs.cmu.edu/cgi-bin/cmudict>.

The solver's separate optional Wiktionary features use English Wiktionary
contributors' content extracted by Tatu Ylönen and Wiktextract contributors:
<https://en.wiktionary.org/wiki/Wiktionary:Copyrights>,
<https://kaikki.org/dictionary/rawdata.html>,
<https://github.com/tatuylonen/wiktextract>. Wiktionary text is available under
CC BY-SA 4.0 with applicable exceptions; adapted content requires attribution,
license notices and identification of changes. Extractor software licensing is
separate from content licensing. This cleanup does not relicense old artifacts.
