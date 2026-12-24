# Third-party lexical data

Current graph ingestion uses Linguabase, Princeton WordNet, CMUdict, Berkeley
FrameNet, English Wiktionary (via Kaikki/Wiktextract) and YAGO 4.6. Source
files, generated pools, databases, evaluation outputs and local backups remain
ignored. Pinned input hashes and download URLs are in
[graph/sources.json](graph/sources.json); build reports record source, pipeline
and schema hashes.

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
source notices. Those archived Wiktionary, wordfreq and model-generated
experiment outputs are not inputs to the current graph; active Wiktionary
ingestion reads only the pinned raw Kaikki archive below. Downloaded historical
data remains local.

## CMU Pronouncing Dictionary

The graph uses the NLTK-distributed CMU Pronouncing Dictionary 0.7a. Credit:
**Carnegie Mellon University and CMUdict contributors**. The corpus archive
contains the copyright notice, conditions, acknowledgements and disclaimer;
retain them if redistributing source or derived data as required by its license.
Source: <https://www.speech.cs.cmu.edu/cgi-bin/cmudict>.

## Berkeley FrameNet 1.7

Credit: **International Computer Science Institute (ICSI), Berkeley FrameNet**.

- Project: <https://framenet.icsi.berkeley.edu/>
- Declared license: [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- NLTK corpus distribution: <https://github.com/nltk/nltk_data>

Changes made in this repository: [graph/framenet.py](graph/framenet.py)
reconstructs ordered `<lexeme>` forms from FrameNet 1.7 lexical units, restricts
them to the core vocabulary, and groups them into `semantic_frame` and overt
`Dep` complement `colligation` pools while retaining lexical-unit IDs and the
FrameNet URL. Retain attribution, the CC BY 3.0 license link and this summary of
modifications when redistributing derived data.

## English Wiktionary (Kaikki / Wiktextract)

Credit: **English Wiktionary contributors** (dictionary content) and **Tatu
Ylönen and Wiktextract/Kaikki contributors** (structured JSONL extraction).

- Content copyright and license policy: <https://en.wiktionary.org/wiki/Wiktionary:Copyrights>
- Declared content license: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (with dual GFDL licensing and entry-specific exceptions where noted upstream)
- Kaikki raw data distribution: <https://kaikki.org/dictionary/rawdata.html>
- Extractor software: <https://github.com/tatuylonen/wiktextract> (extractor software licensing is separate from dictionary content licensing)

Changes made in this repository: [graph/wiktionary.py](graph/wiktionary.py)
filters the `2026-10-30` Kaikki dump (pinned by SHA-256 in
[graph/sources.json](graph/sources.json) because Kaikki updates
`raw-wiktextract-data.jsonl.gz` in place upstream) to English core-vocabulary
forms and extracts sense-level `synonym` pools, `en:*` topical `category`
pools, multi-etymology `homonym` pools, governed-preposition `colligation`
pools, and surface-transparent `compound`/`affix` morphology pools. The optional solver feature builder separately extracts compact headword
phrase completions.

## YAGO 4.6 Knowledge Base

Credit: **YAGO Project (Télécom Paris and Max Planck Institute for
Informatics)**, derived from **Wikidata** (CC0 1.0) and **Schema.org**
(CC BY-SA).

- Project and release directory: <https://yago-knowledge.org/data/yago4.6/>
- Declared license: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (inheriting Schema.org's Creative Commons Attribution-ShareAlike requirement)
- Reference paper: Fabian M. Suchanek et al., *"YAGO 4.5: A Large and Clean Knowledge Base with a Rich Taxonomy"*, SIGIR 2024

Changes made in this repository: [graph/yago.py](graph/yago.py) streams
`yago-4.6-facts.zip` (`2026-08-03`) directly from disk, strips trailing
Wikipedia parenthetical disambiguators from English labels without removing
leading articles, matches entities case-insensitively to existing core
vocabulary vertices while excluding synthetic `*_generic_instance` and
disambiguation nodes, and extracts granular encyclopedic relation pools
(`entity_class`, `performed_by`, `directed_by`, `created_by`, `produced_by`,
`manufactured_by`, `appears_in`, `part_of`, `member_of`, `capital_city`)
retaining YAGO entity URIs in membership evidence tags.

## Combined graph and ShareAlike distribution notice

Generated artifacts and databases remain local and gitignored by default. If you
publicly distribute derived relation pools, database exports or generated puzzle
datasets that incorporate CC BY-SA source material (currently English Wiktionary
and YAGO 4.6), distribute the adapted dataset under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and include the
source credits, license links and modification summaries recorded in this file.
