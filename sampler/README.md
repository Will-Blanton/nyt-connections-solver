# Connections Puzzle Sampler (OpenCypher v1)

Constructive 4-tier chain-walk sampler that generates 16-tile (4×4) Connections
boards directly from the ArcadeDB `connections` lexical graph using OpenCypher
queries.

## Usage

Start the repository-local ArcadeDB server (`nix run path:./infra/dev/arcadedb`)
in one terminal, then run:

```console
nix develop -c uv run python sampler/generate.py --count 5 --seed 42 --out data/samples/puzzles-v2.json
```

For multi-threaded stratified batch generation with zero-leakage `train`/`val`
relation and base-pool lockout:

```console
nix develop -c uv run python sampler/batch.py --count 300 --out-dir data/datasets/pilot-v1/val --workers 4 --max-relation-reuse 1 --shards 10
nix develop -c uv run python sampler/batch.py --count 1200 --out-dir data/datasets/pilot-v1/train --workers 4 --max-relation-reuse 4 --lockout-from data/datasets/pilot-v1/val/puzzles.json --shards 24
```

Run unit tests (no ArcadeDB required):

```console
nix develop -c uv run --with pytest python -m pytest -q --basetemp data/.pytest-sampler tests/test_sampler.py
```

## Layout

- `queries/` — Standalone OpenCypher queries anchored on indexed `(language, text)`
  `TextualForm` vertices (avoiding full `Relation` scans):
  - `relations_for_word.cypher`: incident relations of allowed `relation_type`s for a seed word.
  - `bridge_relations.cypher`: 1-hop bridge lookup from already-placed tiles to force organic 5-for-4 red herrings.
  - `members_of_relation.cypher`: fetch a relation's member tiles and edge witness tags.
  - `board_incidence.cypher`: 1-hop bipartite incidence check over placed tiles returning all relations touching `>= 2` tiles along with exact pool degree via `COUNT { (r)-[:RelationMembership]->() }`.
- `tiers.py` — Maps the 53 graph `relation_type` families into four Connections
  tiers (`yellow`, `green`, `blue`, `purple`), loads Linguabase `familiarity_score`
  and `core_rank` from `data/linguabase/v1_1/vocabulary.core.tsv.gz`, and enforces
  tile hygiene invariants.
- `generate.py` — Constructive chain-walk CSP with incremental forward checking,
  1-tile swap repair, and bipartite-incidence difficulty scoring.

## Enforced Invariants

1. **Four tiers & four distinct `relation_type` values:** Every puzzle selects one
   pool each from `yellow`, `green`, `blue`, and `purple` with four distinct
   `relation_type` values (stratified by `relation_type` so high-volume families
   do not drown out rarer ones; `usage_domain`, `topic_domain`, `member_of`, and
   `produced_by` are excluded after the 100-puzzle diagnostic audit). The chain walk
   starts with `blue` and `purple` and prioritizes unbridged tiers so 5-for-4
   bridges are distributed across Blue/Purple rather than piling onto
   Yellow/Green. Boards are displayed in ALL CAPS.
2. **Board-wide uniqueness & root/token hygiene:** Case-insensitive tile uniqueness
   plus board-wide stem/token collision blocking (`driving`/`drivers`,
   `sleepy`/`sleepiness`, `hairy`/`long-haired`, `slippery`/`slipping`,
   `potato salad`/`tuna salad`).
3. **Closed-class stopword & pronoun-clause blocking:** Prepositions and
   articles (such as FrameNet `in` evoking `Fields`) and multi-word tiles
   starting with subject pronouns (`I disagree`, `you know`) are excluded.
   `rhyme` groups additionally require `>= 3` distinct 3-letter spelling endings
   to avoid visually trivial rhymes (`CORRECTS/DETECTS/NEGLECTS/SUSPECTS`).
4. **Blue proper-noun capitalization, work sitelinks, & self-reference blocking:**
   When a Blue pool has `>= 4` capitalized `TextualForm` members (e.g. `Human
   Biblical Figure`), only capitalized forms are eligible so lowercase
   common-word homographs (`put`, `salmon`) do not hijack frequency ranking.
   YAGO Blue member edges carrying `sitelinks:<N>` tags must meet
   `sitelinks >= 15` to filter out minor credits/guest episodes under famous
   pivots. Blue also includes cultural/purple-lite families (`region_domain`,
   `polysemy`, `homonym`, `compound_left_context`, `compound_right_context`),
   while `used_types` guarantees all four groups on any board have distinct
   `relation_type` values. Tiles matching the relation's own label pivot (e.g.
   `athlete` inside `Works performed by — Athlete (band)`) are excluded.
5. **Compositional witness quality:** Every compositional Purple group (`*_of_set`,
   `*_to_set`) requires 4 distinct `target:<word>` witnesses, and both the outer
   tile and its hidden target must pass Linguabase familiarity cutoffs. Two
   compositional pools cannot share the same base pool key.
6. **Hard ambiguity ceiling & incidence difficulty scoring:** Any board where an
   unused relation touches `>= 4` tiles is repaired via 1-tile swap or rejected.
   Valid boards are scored directly from 1-hop bipartite incidence:
   - `bridges_5_for_4`: tiles from other groups that also fit one of the 4 true relations.
   - `traps_3_of_4`: unused tight relations (`degree <= 150`) covering 3 tiles across `>= 2` groups.
   - `cross_links_2`: unused tight relations (`degree <= 150`) bridging 2 tiles across 2 groups.
