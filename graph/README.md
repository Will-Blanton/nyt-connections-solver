# Lexical graph ingestion

The graph uses Linguabase 1.1's English core vocabulary and core category
memberships, explicit Princeton WordNet 3.0 relationships, CMUdict 0.7a
pronunciations, Berkeley FrameNet 1.7 frames and valences, English Wiktionary
(Kaikki/Wiktextract) lexical records, and YAGO 4.6 Wikipedia-backed
encyclopedic facts. It contains
reusable written forms and relation pools, independent of historical puzzles.
The reference inventory is [`notes/connections-categories.md`](../notes/connections-categories.md).

## Run

Start the [repository-local ArcadeDB server](../infra/dev/arcadedb/README.md) in
one terminal. From the repository root, use the default development environment:

```console
nix develop -c uv run python graph/fetch.py
nix develop -c uv run python graph/ingest.py build --artifact data/lexical-graph/core-filtered-v1.sqlite
nix develop -c uv run python graph/ingest.py load --artifact data/lexical-graph/core-filtered-v1.sqlite --database connections
nix develop -c uv run python graph/ingest.py verify --artifact data/lexical-graph/core-filtered-v1.sqlite --database connections
```

Fetching is explicit and verifies the hashes in `sources.json`. Existing files
are checked, never silently replaced. Building refuses an existing artifact
path. Loading requires an empty database; to rebuild the exact named database,
add `--replace`. That command validates the input artifact, creates an ArcadeDB
backup, then drops and recreates that database. Backups remain under ignored
`.local/arcadedb/backups/`. No other databases are changed by the loader.

The SQLite file is a local import artifact for bounded memory, not another
application database. JSON build/load reports sit alongside it. Graph writes
use sequential batches with WAL enabled and fail on partial batch counts.
An interrupted load requires rebuilding the target with `--replace`.

## Relation vocabulary

Members satisfy the predicate relative to the pivot in the relation key.
WordNet keys identify the corpus version and source sense; lemma pointers
additionally identify the target lemma. Source names belong in keys and
evidence; `relation_type` describes semantics.

| `relation_type` | Members of the pool |
| --- | --- |
| `synonym` | Explicit lemmas of one WordNet synset, or core synonyms of one Wiktionary lexical sense (including its headword). |
| `hyponym` | Lemmas of direct child synsets sharing a hypernym: co-hyponyms, allowing synonyms within each child sense. |
| `instance_hyponym` | Lemmas of direct named instances of one class. |
| `part_meronym` | Parts of a particular whole. |
| `member_meronym` | Members of a particular collection. |
| `substance_meronym` | Substances constituting a particular whole. |
| `part_holonym` | Wholes containing a particular part. |
| `member_holonym` | Collections containing a particular member. |
| `substance_holonym` | Wholes containing a particular substance. |
| `adjective_similarity` | One head adjective synset and its direct satellites. |
| `attribute` | Adjective senses linked to the same noun attribute. |
| `antonym` | Lemmas explicitly opposite the same particular lemma and sense. |
| `pertainym` | Lemmas with a direct pertains-to pointer to the same target lemma. |
| `derivational_relation` | Lemmas with a direct derivational pointer to the same target lemma. |
| `entailment` | Verb senses that directly entail the same target event. |
| `causation` | Verb senses that directly cause the same target event. |
| `topic_domain` | Senses assigned to the same WordNet subject domain. |
| `region_domain` | Senses assigned to the same WordNet regional domain. |
| `usage_domain` | Senses assigned to the same WordNet usage domain. |
| `polysemy` | Alternative lemmas across multiple senses of a written pivot, excluding the pivot. At least two senses must contribute indexed alternatives. |
| `homonym` | Core alternatives across at least two distinct numbered Wiktionary etymologies of a written pivot, excluding the pivot, where no single etymology covers all members. |
| `category` | Linguabase `members_core` or Wiktionary `en:*` topical category members, restricted to the core vocabulary and retaining the source category label. |
| `phrase_left_context` | Core forms completing an attested core phrase `context ___`. |
| `phrase_right_context` | Core forms completing an attested core phrase `___ context`. |
| `compound_left_context` | Free core stems completing a Wiktionary-attested, surface-transparent closed or hyphenated core compound `context___`. |
| `compound_right_context` | Free core stems completing a Wiktionary-attested, surface-transparent closed or hyphenated core compound `___context`. |
| `prefix_derivation` | Free core base stems combining with a bound Wiktionary prefix `prefix-___` to form a surface-transparent core word. |
| `suffix_derivation` | Free core base stems combining with a bound Wiktionary suffix `___-suffix` to form a surface-transparent core word. |
| `anagram` | Alphabetic single forms with the same case-insensitive letter multiset, requiring two spellings distinct beyond case. |
| `orthographic_pattern` | Literal palindromes of length >1, non-acronym semordnilaps of length >=4 (non-palindromic words whose reversal is another non-acronym core word), alphabetic forms beginning with a doubled letter, forms containing two consecutive doubled-letter pairs, non-acronym words of length >=5 with letters in alphabetical order (>=4 distinct letters), or non-acronym words of length >=4 whose only vowel letter is `y`. |
| `homophone` | Forms sharing a complete CMUdict pronunciation, ignoring stress. |
| `rhyme` | Forms sharing the phoneme suffix from the last primary-stressed vowel, or last secondary-stressed vowel when no primary exists; stress marks are ignored in the shared suffix. |
| `semantic_frame` | Core forms whose FrameNet 1.7 lexical units evoke the same semantic frame. |
| `colligation` | Core forms attested with the same overt grammatical complement frame (FrameNet `Dep` prepositional `PP[...]`/`PPing[...]`, verbal `VPto`/`VPing`/`VPbrst`/`VPed`, or clausal `Sfin`/`Sinterrog`/`Swhether`/`Sforto`/`Sto` valences; or Wiktionary governed closed-class prepositions from `+obj`/`+preposition` templates and strict `with "<prep>"` sense labels). |
| `entity_class` | Core forms matching Wikipedia-backed YAGO 4.6 entities of the same `rdf:type` class, excluding upper-ontology root superclasses and disambiguation classes. |
| `performed_by` | Core forms matching creative works performed/starred in by the same actor or musical artist (`yago:4.6:performer:...`), or fictional characters portrayed by the same actor (`yago:4.6:character_performer:...`), kept in separate pools. |
| `directed_by` | Core forms matching creative works directed by the same person (`schema:director`). |
| `created_by` | Core forms matching works linked to the same author, creator, composer, lyricist or illustrator (`yago:creator`, `schema:musicBy`, `schema:lyricist`, `schema:illustrator`), keyed per role. |
| `produced_by` | Core forms matching works produced or published by the same studio or publisher (`schema:productionCompany`, `schema:publisher`), keyed per role. |
| `manufactured_by` | Core forms matching products or models made by the same manufacturer (`schema:manufacturer`). |
| `appears_in` | Core forms matching characters or entities appearing in the same creative work (`yago:appearsIn`). |
| `part_of` | Core forms matching tracks, installments or components belonging to the same album, series or whole (`yago:partOf`). |
| `member_of` | Core forms matching people, teams or states belonging to the same band, club, league or organization (`schema:memberOf`, `yago:playsIn`), keyed per role. |
| `capital_city` | Core forms matching YAGO 4.6 capital cities (`yago:capital`), grouped by the parent polity's `rdf:type` class (such as national or U.S. state capitals) or by multi-capital polities. |
| `homophone_of_set` | Non-acronym single-word forms outside a concrete/named base pool (size 4..80) that are CMUdict homophones of at least four distinct members of that base pool. |
| `prefix_of_set` | Non-acronym single-word forms outside a concrete/named base pool (size 4..80) beginning with a >=3-letter member of that pool (plus >=2 trailing letters), excluding chained inflection/derivation suffixes, silent-`e` inflections, WordNet `morphy` lemmas, multi-hop Wiktionary compounds/derivations, productive prefixes, and hyper-frequent stems (>120 matches), across >=4 distinct base targets. |
| `suffix_of_set` | Non-acronym single-word forms outside a concrete/named base pool (size 4..80) ending with a >=3-letter member of that pool (plus >=2 leading letters), excluding chained productive prefixes, WordNet `morphy` lemmas, multi-hop Wiktionary compounds/derivations, inflection suffixes, and hyper-frequent endings (>120 matches), across >=4 distinct base targets. |
| `infix_of_set` | Non-acronym single-word forms outside a concrete/named base pool (size 4..80) strictly containing a >=4-letter member of that pool (>=1 letter on both sides), excluding inflectional tails (`-s`, `-es`, `-ed`, `-er`, `-ers`, `-ing`, `-d`, `-r`, `-st`), circumfixes, boundary-word affix inflections, morphologically related pairs, and targets exceeding 40 matches, across >=4 distinct base targets. |
| `letter_add_to_set` | Non-acronym single-word forms outside a concrete/named base pool (size 4..80) formed by inserting one letter into a >=4-letter member of that pool (excluding trivial trailing `-s`/`-d`/`-r`/`-y`/`-n` inflections and morphologically related pairs), across >=4 distinct base targets. |
| `letter_drop_to_set` | Non-acronym single-word forms (>=4 letters) outside a concrete/named base pool (size 4..80) formed by deleting one letter from a >=5-letter member of that pool (excluding trivial trailing `-s`/`-d`/`-r`/`-y`/`-n` drops and morphologically related pairs), across >=4 distinct base targets. |
| `initial_swap_to_set` | Non-acronym single-word forms (>=4 letters) outside a concrete/named base pool (size 4..80) formed by changing the initial letter of a member of that pool (excluding morphologically related pairs), across >=4 distinct base targets. |
| `anagram_of_set` | Non-acronym single-word forms (>=4 letters) outside a concrete/named base pool (size 4..80) that are exact letter-multiset anagrams of a member of that pool (excluding morphologically related pairs), across >=4 distinct base targets. |
| `reversal_of_set` | Non-acronym single-word forms (>=3 letters) outside a concrete/named base pool (size 4..80) formed by spelling a non-palindromic member of that pool backwards (excluding morphologically related pairs), across >=4 distinct base targets. |

This covers the recorded foundational synonym, taxonomy, part/whole, attribute,
polysemy, homonymy, category/named-set, phrase-completion, closed/hyphenated
compound, prefix/suffix derivation, anagram, spelling, pronunciation,
semantic-frame and syntactic/prepositional colligation mechanisms where these
sources supply them. Pop-culture and named-entity coverage comes from YAGO 4.6 Wikipedia-backed
encyclopedic facts (`entity_class` and the granular role families above),
Linguabase `category` (`members_core`), Wiktionary `en:*` topical categories,
and WordNet `instance_hyponym` / `member_meronym` (plus core phrases and
affixes). Category pools can combine roles: their labels are retained
rather than guessed to mean hyponymy or meronymy. Source assertions are
accepted without LLM filtering, quality scores or a familiarity cutoff.

These are not inferred from spelling or broad association. Derived compositional
layers (`homophone_of_set`, `prefix_of_set`, `suffix_of_set`, `infix_of_set`,
`letter_add_to_set`, `letter_drop_to_set`, `initial_swap_to_set`,
`anagram_of_set`, `reversal_of_set`) operate deterministically over bounded
concrete/named base pools (4..80 members), exclude base categories that are
themselves fill-in-the-blank templates (`___`), bound-affix/spelling patterns
(`-tion words`, `"OO" words`), phrase/idiom sets, or meta-linguistic/wordplay
categories (preventing stacked multi-step transformations), require at least
four distinct base targets per emitted pool, and record `target:<word>`
witnesses on `RelationMembership.tags`. Other Linguabase tables and model
inference are outside this population.

## Identity and verification

Identity uses NFC and trims surrounding whitespace, preserving case,
punctuation and interior spacing. Before ingestion, `TextualForm` admission
filters the Linguabase core list to Connections-playable tile strings: one or
two space-separated tokens containing Unicode alphanumerics and standard tile
punctuation (`-`, `'`, `’`, `.`, `&`, `/`), excluding commas (such as
`"Columbus, Ohio"`), parentheses, non-tile symbols (`!`, `?`, `*`, `+`, `%`,
`:`, `=`, `$`, `#`), and bound-affix headwords (`-able`, `-itis`). Dotted
initialisms (`D.C.`, `U.S.`) ensure their undotted counterparts (`DC`, `US`) are
also admitted. WordNet lemmas match exactly after underscores become spaces;
stemming and case folding do not assign additional senses. Phrase fixed contexts
need not themselves be graph vertices: full multiword core phrases still supply
`phrase_left_context`/`phrase_right_context` templates whenever the completing
variable member is an admitted `TextualForm`. All space boundaries in phrases
are considered.

Every pool has at least two distinct forms. Two- and three-member pools remain
available as distractors; four or more is eligibility, not a quality guarantee.
There is no maximum pool size or taxonomic closure. Polysemy pools deliberately
combine different readings of a pivot.

Category lists use the source's comma separators. Embedded commas are ambiguous
in the TSV; whole-field vocabulary matches are retained intact, while other
lists are split literally and unmatched tokens excluded. Empty core membership
does not fall back to the broad `members` field.

Pronunciations are matched case-insensitively against core single-token alphabetic
forms; different capitalizations remain separate vertices. Only dictionary
entries are used: no word or phrase pronunciation is guessed. Every qualifying
pronunciation can place a form in a pool; stress-marked ARPAbet variants supporting
each membership are stored in `pronunciation:cmudict:...` edge tags alongside
the source URL. Rhyme pools can include homophones.
Multiple pronunciations or senses can make an otherwise surprising match valid
only in a particular reading. No dialect-specific assertions are made.

FrameNet lexical units reconstruct written forms by joining ordered `<lexeme>`
elements rather than stripping POS suffixes from parenthesized headword labels
(so `count (on).v` matches `count`, while `get back (at).v` matches `get back`).
Null instantiations (`INI`, `DNI`, `CNI`) and generic open constituent slots
(`Ext:NP`, `Obj:NP`, `Dep:AVP`, `Dep:AJP`) are excluded from `colligation`.

Wiktionary `homonym` pools require core alternatives from at least two numbered
etymologies of a core pivot and exclude pools where a single etymology already
accounts for every member; `form_of`/`alt_of` redirects and `Thesaurus:` links
are ignored. Wiktionary `colligation` extracts closed-class English prepositions
from `+obj`/`+preposition` templates (excluding infinitival `:to(inf)` and
clausal `:that(clause)` markers) and strict `with "<prep>"` sense labels.
Wiktionary morphology pools require both explicit English etymology-template
attestation (`compound`, `affix`, `prefix`, `suffix`) and surface transparency
on the derived core form, excluding space-separated phrases (covered by
`phrase_left_context`/`phrase_right_context`) and opaque historical fossils
(such as `about` from `on` + `but`, or `but` from `be-` + `out`). Supporting
derived/compound forms are retained on `RelationMembership.tags`.

YAGO 4.6 pools stream `yago-4.6-facts.zip` directly from disk without unpacking
uncompressed `.ttl` files. To keep encyclopedic pools recognizable rather than
obscure Wikipedia stubs, entities and role pivots are filtered by
`yago:siteLinks` (`>= 50` for `entity_class`, `capital_city`, and role pivots
such as performers/directors/creators; `>= 10` for individual creative works or
role members under a `>= 50`-sitelink pivot). People with `schema:familyName`
match their single-word surname when it already exists in the core vocabulary
(without creating new `TextualForm` vertices), and trailing-dot abbreviations
(`Mr.`, `Dr.`) are excluded. Trailing Wikipedia parenthetical disambiguators (such
as ` (film)` or ` (2023 American film)`) are stripped from official English
labels while preserving leading articles (`The`, `A`), and comma-disambiguated
place titles (`"Lincoln, Nebraska"@en`) match their bare core name when attested
by an exact `@mul` label (`"Lincoln"@mul`). Cleaned titles are
matched case-insensitively to existing core vocabulary vertices without creating
new `TextualForm` nodes. Synthetic `*_generic_instance` nodes, disambiguation
pages/classes, and upper-ontology root superclasses (`schema:Thing`,
`schema:Person`, etc.) are excluded. Each pool requires at least two distinct
YAGO entities and two case-insensitively distinct core forms, with supporting
YAGO entity URIs and `sitelinks:<N>` counts recorded in `RelationMembership.tags`.

The physical [schema](../notes/synthetic-graph-schema.md) is unchanged. IDs are
deterministic UUIDs. Memberships retain source URLs, versioned sense keys where
available, and source/extraction tags. Build reports record input, pipeline and
schema hashes. Verification checks counts, identities, labels, every vertex's
traversal degree, and every outgoing edge's endpoints and evidence.

```console
nix develop -c uv run --with pytest python -m pytest -q --basetemp data/.pytest-lexical-graph tests/test_lexical_graph.py
```

Earlier graph scripts, tests and notes were archived locally on 2026-12-15 at
`data/archive/graph-experiments-20261215.tar.gz`. Downloaded sources and generated
results remain ignored. Solver/training code and its tracked reports are separate.

Future puzzle sampling requires four distinct `relation_type` values; sampling
and constraint solving are not implemented by this ingestion pipeline.
