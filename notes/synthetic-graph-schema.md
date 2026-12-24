# Synthetic graph schema

This document records schema decisions explicitly agreed for the synthetic
puzzle graph. It is intentionally limited to decisions that have been made;
future node and relationship types remain unspecified.

## `TextualForm` vertex

A `TextualForm` is a reusable written form independent of any puzzle, meaning,
or relationship context. Puzzle membership, senses, phrase composition, string
manipulation, and other contextual facts belong on relation instances rather
than on this vertex.

Examples include a single word, a multiword phrase, or the written form of a
proper noun. Those are not exclusive intrinsic types on the vertex.

### Properties

| Property | ArcadeDB type | Meaning |
| --- | --- | --- |
| `id` | `STRING` | Stable opaque identifier supplied by the writer. |
| `text` | `STRING` | Case-sensitive, minimally normalized written form. |
| `language` | `STRING` | Language code; defaults to `en` in the initial version. |
| `created_at` | `DATETIME` | Time the vertex was first inserted into this graph. |
| `updated_at` | `DATETIME` | Time the stored vertex properties were last materially changed. |

All properties are mandatory and non-null. The database enforces unique `id`
values and unique `(language, text)` pairs. Text identity preserves case,
punctuation, and meaningful spacing; writers are responsible for trimming
surrounding whitespace and applying a consistent Unicode normalization.

Merely encountering an existing form during a reindex does not change
`updated_at`.

### Deliberately excluded

- Puzzle or dataset membership.
- Sense, phrase/proper-noun classification, or other contextual types.
- Corpus frequency or occurrence counts. Filtering based on these — as well as
  tile-shape pre-filtering (restricting `TextualForm` vertices to 1–2 word
  strings without commas, non-tile symbols, or bound-affix hyphens) — happens
  before graph ingestion.
- A single source identifier. Provenance can be multi-source and remains a
  future relationship/evidence concern.

The timestamp fields are operational metadata for artifact inspection and
partial-reindex debugging, not semantic features.

## `Relation` vertex

A `Relation` is a reusable group-level predicate and candidate pool. It is not
limited to four members, does not represent a particular puzzle occurrence, and
does not preserve the complete derivation used to discover its members.

### Properties

| Property | ArcadeDB type | Meaning |
| --- | --- | --- |
| `id` | `STRING` | Stable opaque identifier supplied by the writer. |
| `relation_type` | `STRING` | Controlled family describing the relation mechanism. |
| `relation_key` | `STRING` | Canonical identity within the relation family. |
| `label` | `STRING` | Human-readable representation of the specific relation. |
| `created_at` | `DATETIME` | Time the vertex was first inserted into this graph. |
| `updated_at` | `DATETIME` | Time the stored vertex properties were last materially changed. |

All properties are mandatory and non-null. The database enforces unique `id`
values and unique `(relation_type, relation_key)` pairs. Relation cardinality is
unrestricted; selecting quartets is a constraint-solving concern outside the
graph schema.

## `RelationMembership` edge

`RelationMembership` is the direct, search-facing incidence from a `Relation`
vertex to a `TextualForm` vertex. It keeps group retrieval uniform even when the
membership was discovered through a multi-step transformation or semantic
process.

The optional membership attributes retain evidence for the current lexical
ingestion. They describe how this textual form participates in its relation:

| Property | ArcadeDB type | Meaning |
| --- | --- | --- |
| `sense_keys` | `LIST OF STRING` | Supporting source-sense keys; may contain several. Empty means the source does not identify a sense. |
| `source_urls` | `LIST OF STRING` | Source dataset or entry URLs, including attribution links. |
| `tags` | `LIST OF STRING` | Source usage and register tags retained as evidence for later filtering. |

These are optional. Writers supply sorted distinct lists. WordNet memberships
use versioned synset keys (`wordnet:3.0:...`), FrameNet memberships use lexical
unit keys (`framenet:1.7:lu.<ID>`), and Wiktionary memberships use numbered
etymology or sense identifiers (`wiktionary:<version>:<pivot>:etym.<N>` or
`wiktionary:<version>:senseid.<ID>`) when present; category, literal spelling,
pronunciation, morphology and YAGO encyclopedic memberships have empty
`sense_keys` and record supporting pronunciations, derived/compound witnesses or
YAGO entity URIs (`entity:yago:4.6:...`) in `tags`. Pinned source
files and the local build artifact resolve evidence without adding sense vertices.
Relation-wide limits and constraint parameters have not been specified.

## Current relation vocabulary

On 2026-12-15 the user authorized replacing earlier experiment-specific family
names with semantic terminology. The current families and their exact meanings
are documented in [`graph/README.md`](../graph/README.md). Source/version identity
is retained in relation keys and evidence rather than in family names. Physical
vertex types, edge direction, properties, indexes and constraints are unchanged.

Relations have at least two indexed members in the current builder, without a
maximum. This is an ingestion policy, not a schema constraint. WordNet sense
boundaries, direct pointer direction and case-sensitive textual identity are
preserved. Relation-wide puzzle constraints remain outside this schema.
