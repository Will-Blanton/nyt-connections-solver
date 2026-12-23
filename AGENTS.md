# Repository working agreements

- Work only within this repository. Enter `nix develop` before running project
  code, and run Python through `uv` (for example, `nix develop -c uv run python`).
- Do not commit, push, or upload unless explicitly requested. Downloaded lexical
  data, generated pools, evaluation outputs, credentials and databases stay
  local/ignored.
- The user authorized cleanup of the frozen graph experiments on 2026-12-15.
  Their scripts, tests, notes and manifest are recoverable from the ignored
  `data/archive/graph-experiments-20261215.tar.gz`. Active ingestion lives in
  `graph/`; see `graph/README.md` and the pinned inputs in `graph/sources.json`.
- The graph uses Linguabase core vocabulary, core category memberships,
  explicit WordNet links, CMUdict pronunciation pools, FrameNet 1.7 frames and
  valences, Kaikki English Wiktionary lexical records, and YAGO 4.6
  Wikipedia-backed encyclopedic facts. Do not add LLM inference to ingestion.
- Build to a fresh local artifact path. Loading requires an empty graph;
  `--replace` backs up and replaces only the exact named database.
- Do not change the graph schema, relation-family identities or other agreed
  invariants without the user's input. The user wants to write future production
  Cypher; temporary diagnostic queries are allowed.
- Do not preserve legacy behavior without permission. A frozen experiment is a
  checkpoint, not a requirement to add compatibility behavior to new work.
- Focus on source-grounded pool coherence rather than optimizing historical
  puzzle recovery. Keep experiments separate and stop for review after a stage.
- For future puzzle sampling, the user means four distinct **`relation_type`
  values**, not merely distinct relation instances. This is not implemented yet.
- Raise security-boundary concerns immediately if website work resumes.
