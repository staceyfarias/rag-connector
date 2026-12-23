# Changelog

Notable changes to rag-connector. Dates are the day the work landed.

## 0.3.0a4 — 2026-12-22

- **Dataset comparison** (new, `rag_connector.compare`). `compare_datasets`
  compares an older Dataset with a newer one of the same documents (another
  environment, an index rebuild, a re-chunk), from disk, with no connector
  and no network. Chunks match by id, then by exact text when it is
  unambiguous; documents match by `doc_id`, by their matched chunks, by text
  containment, and by a caller-named `doc_key` only to break a tie. Each
  matched document is `same_text`, `rechunked` or `changed`; unmatched ones
  are `removed`, `added` or `ambiguous`. `record_comparison` stores the
  result in the newer Dataset under `.rag-connector/comparisons/`, and
  `list_comparisons` reads them back. Command line:
  `rag-connector dataset compare OLD NEW [--doc-key FIELD] [--no-record]
  [--documents]`. See dataset-spec.md, "Comparisons".

## 0.3.0a3 — 2026-12-02

- **Dataset sync status** (new, independently optional capability,
  `DatasetSyncChecker`). A connector stores a baseline with a Dataset during
  the pull it was written from (`record_dataset_baseline`), and later says
  whether the Dataset is still in sync with its backend
  (`dataset_sync_status` → `DatasetSyncStatus`: `in_sync` / `out_of_sync` /
  `unknown`, with the evidence compared, whether it is authoritative, change
  counts and a next step) and what changed (`dataset_sync_changes`). Distinct
  from `check_snapshot`, which answers from mutation history since a
  timestamp. `export_dataset_from_connector` and `sync_dataset` call the
  baseline hook when a pipeline implements it; a failure raises
  `DatasetBaselineError`, carrying the Dataset as written. See contract.md,
  "Dataset sync status".

## 0.3.0a2 — 2026-11-19

- **Fix: `SearchIndex.sql` on Python 3.10.** After one `sql()` call every
  later statement on the same index failed with `not authorized`: the
  statement guard was cleared with `set_authorizer(None)`, which Python
  supports only from 3.11. An allow-all authorizer is installed instead.
  Python 3.11 and later were not affected. More than one statement now
  raises `SearchIndexError` on 3.10 as well, where sqlite3 reports it as a
  `sqlite3.Warning`.

- **Docs: a chunk is what the system returns, not what it searches.** The
  contract, author guide, Dataset spec and README now say that corpus chunks
  are the units a system returns for a query; that they need not be the
  embedded or searched text; and that vector search is not assumed (every
  vector and embedding member is an optional capability). The same is said
  in the docstrings of `base.py`, the Reference RAG (a naive RAG, where the
  three happen to coincide) and the connector template. No behaviour or
  validator change.

- **Per-call filters narrow the open scope.** The reading methods of
  `SearchIndex` (search, chunk, neighbors, outline, copies, modules,
  scope_summary, sql, schema, lookup) take `filter=`, applied for that call
  only and ANDed with the scope the index was opened with: a call's filter
  never widens it (to read outside the scope, open the index without one).
  `SearchIndex.narrowed(filter)` is the same as a `with` block. Works after
  `sql()` left the connection `query_only`.
- **One error for a missing index, one build command.** Search, lookup and SQL
  on a Dataset without a search index raise `SearchIndexMissing` naming
  `rag-connector index prepare` (builds the book and search indexes; no model);
  a stale one raises `StaleSearchIndex` naming the same command. `index lookup`
  no longer falls back to `index.json`: rag-connector's lookups read the search
  index only, and `index.json` stays in the Dataset for other tools.
- **Index status.** `rag_connector.index_status.index_status(dataset_dir)`
  reports each index (search, book, signal) as missing, stale or current, the
  command that builds the search and book indexes when needed, and whether the
  optional, model-written signal index can be built here (the `llm` extra
  installed and `ANTHROPIC_API_KEY` set; the key is never read out).
  `index status` prints it (`--json` for hosts), so a pull step can ask the
  person whether to build the indexes and say what the signal index needs.
- **Scoped lookups.** `search_index.open_index(folder, filter=...)` /
  `SearchIndex(path, filter=...)` take the neutral `query(filter=...)` syntax
  over the chunk columns (`SCOPE_FIELDS`) and scope every method: search,
  lookup, neighbors, outline, copies, chunk, modules, id resolution and
  free-form `sql` (TEMP views shadow `chunks`, `chunks_plain`, `copy_groups`,
  `overlap_pairs` and the `index_*` tables; `main.<table>` is refused). An
  unknown field raises `UnsupportedFilterError`; an id outside the scope
  raises `OutOfScopeError`. `SearchResult.filter`, `SearchIndex.filter` and
  `scope_summary()` record the scope. CLI: `--filter JSON` on `index search`,
  `lookup`, `neighbors`, `outline`, `copies` and `sql`.
  `filters.to_sql_where(filter, columns)` is the translation.
- **The book index lives in the search index.** `search.sqlite` format
  version 2 adds `index_entries`, `index_locations`, `index_copies`,
  `index_sections`, `index_threads` and `index_thread_chunks`;
  `index lookup` (and `SearchIndex.lookup`, `corpus_index.lookup`) read them.
  A version 1 file is reported stale: rebuild with `index prepare`.
  `index.json` and the letter files are still written.

- **Read-only SQL over the search index.** `SearchIndex.sql(statement, limit=,
  seconds=)` and `rag-connector index sql --dataset DIR "SELECT ..."` run one
  statement on a connection opened read-only and set to `query_only`, with
  ATTACH refused, at most 500 rows (`truncated` says when more exist) and a
  20-second limit. `SearchIndex.schema()` / `index sql --schema` print the
  tables plus notes on querying them (join the FTS tables on `rowid = chunks.n`;
  search `chunks_plain`). Moved here from swi-rag-cases' `cases lookup --sql` so
  any tool, and an investigating agent, can query a Dataset without a case.

## 0.3.0a1 — 2026-11-11

Contract change (2026-10-08), compatible with existing connectors.

- **`top_k` is unset by default.** `RagPipeline.query(text, top_k=None)` and
  `generate(text, *, top_k=None, llm=None)`: `None` means "retrieve however
  this connector is configured". How deep a system retrieves is part of the
  system, so it belongs in the connection document, not a caller's argument.
  An evaluation host does not pass `top_k`; its metrics cutoff (the k of @k
  metrics) never reaches the connector. A caller may still pass a positive
  int. Connectors written with `top_k: int = 5` keep working: a host that
  omits the argument gets their default (never pass `top_k=None` to a
  connector you did not write). Retrieval modes: under `scored` and
  `ordered` the connector's configured depth bounds the list, a caller's
  `top_k` overriding it; `complete_set` is unchanged. See `docs/contract.md`,
  "top_k is unset by default".
- **Reference RAG: its own retrieval depth.** A new optional `top_k`
  connection parameter ("Results per query"); absent means the historical
  5, and it is stored in the connection only when set, so a default
  connection document and its fingerprint are unchanged.
- **Validator: `query(text)` with top_k unset.** A new check calls `query`
  exactly as an evaluation host does and FAILs a connector whose `query`
  requires `top_k`.

Additive.

- **A search index over a Dataset** (`rag_connector.search_index`;
  `rag-connector index search-db|search|neighbors|outline|copies`). One SQLite
  file, `analysis/rag-connector/search.sqlite` (or anywhere with `--out`),
  built with the standard library only, so tools stop re-parsing
  `data/chunks.jsonl` for every search. Word search (FTS5 `unicode61`,
  accents folded): AND, OR, NOT, phrase, prefix and NEAR, ranked by bm25.
  Substring search (FTS5 `trigram`) for what word search splits (`$18`,
  `41.5`, `BE-FAST`), and Python regular expressions. Filters by module
  (`task_id`, prefixes accepted, ambiguity refused), general information,
  document and type. Every hit is returned unless a limit is asked for, and
  the total is always reported. Copy groups are computed at build time:
  identical, near (case, punctuation, accents and encoding damage ignored)
  and overlap (the same passage chunked differently, by 8-word shingle
  containment >= 0.8). Each hit carries the heading it sits under, even when
  the heading is in an earlier chunk. The file records the core it was built
  from and a reader refuses a stale one. `index prepare` builds it too unless
  `--no-search-db`. Analysis envelopes accept the artifact format `sqlite`.

- **`query()` takes an optional metadata `filter`** (keyword-only). The
  syntax is a documented Mongo-style subset (`$eq $ne $in $nin $gt $gte $lt
  $lte $exists`, `$and`/`$or`, top-level keys ANDed) in the new
  `rag_connector.filters` (`validate_filter`, `filter_operators`,
  `filter_fields`, `and_filters`, `require_filter_operators`). A connector
  declares the operators it honours with `RagPipeline.query_filter_operators()`
  (default: none); hosts read `supported_filter_operators(pipeline)` and pass a
  filter only where it is declared. A connector that cannot honour a filter
  raises the new `UnsupportedFilterError` (an `UnsupportedCapability`); a
  malformed one raises `InvalidFilterError` (a `ValueError`). Connectors
  written before the keyword keep working unchanged. The Reference RAG accepts
  the keyword and refuses any filter; the validator checks the declaration and
  FAILs a connector that takes the keyword and ignores a filter.
  `answer_metadata` is still never used to filter.

- **A corpus index over a Dataset** (`rag_connector.corpus_index`,
  `rag_connector.signal_index`; `rag-connector index prepare|status|lookup|
  signal|signal-lookup`). Moved from testset-kit so every product reads one
  index. The book index maps names, document titles and section headings to
  the chunk ids that hold them, with neighbors and identical copies, and calls
  no model. The signal index has a model label each document with a few words
  and the chunk span that holds them; each document records the model, chunk
  ids come from the Dataset, never the model, and progress resumes. Both are
  written to the shared analysis area `analysis/rag-connector/`. Rebuilding
  the book index no longer deletes the signal index, as it did in testset-kit.
  The model call needs the new optional `llm` extra (`anthropic`); nothing in
  the core imports it.

- **The book index's extraction rules are corpus-neutral.** testset-kit's
  draft was tuned to one corpus: only `Post`, `District` and `Sec.` could
  lead a numbered name, and words such as `commander`, `chairman` and
  `accused` were stopwords. Now any capitalized word and a number is a
  numbered name (`Route 66`, `Building 4`), except dates, a postal code after
  an address comma, and a list number after a sentence; a line-initial or
  year-like one counts only when the corpus itself numbers things with that
  word. Corpus-specific stopwords are passed in (`stopwords=`,
  `--stopword`) and recorded in `index.json` (format version 2).

- **Analysis areas** (`write_analysis_envelope`, `list_analyses`,
  `AnalysisEnvelope`). The spec's `analysis/<tool>/analysis.json` envelope,
  until now documented only: it records the core it was built on and lists
  its artifacts, and an artifact it lists must be in the area.

- **Dataset spec 1.1, draft** (`docs/dataset-spec.md`). Documentation only;
  the core and the library are unchanged and still write `spec_version`
  `"1.0"`. The draft defines every top-level entry in a Dataset folder: the
  core; shared areas `sources/`, `testsets/`, `analysis/<tool>/` and `docs/`;
  tool-private areas `.<tool>/` (with `extensions/<tool>/` still valid
  throughout 1.x); and free entries owned by whoever keeps the folder. It adds
  the rule that only `data/chunks.jsonl` is corpus, and reserves
  `.rag-connector/` for connector attachments. Sections the library does not
  implement yet are marked as such.

- **`FINDINGS.md`, a convention for findings about a Dataset** (draft, in
  `docs/dataset-spec.md`; documentation only, no code). A top-level shared
  file where any tool or person records what is learned about the Dataset.
  Each finding is its own top-level entry starting with a `# ` heading;
  programs only append, people edit freely. Added to the layout, the shared
  areas, the rule on who writes where (rule 6 gains this one exception) and the
  rule on shared content (rule 8).

- **Dataset audits** (`rag_connector.audit`; `rag-connector dataset audit`
  and `dataset audits`). Compare a Dataset with one connector instance's
  corpus as it is now, and record what differs, chunk by chunk and document by
  document: unchanged, text changed, id changed (same text under a new id, as
  an index rebuild does), ambiguous, missing and added chunks; removed, added
  and changed documents; metadata keys added and removed; and an observed
  chunking profile of each side. An audit changes nothing. Any number are kept
  under `.rag-connector/audits/<audit-id>/`, each naming the instance it
  describes by `connection_sha256`, never by its configuration.

- **Sync into a copy** (`rag_connector.sync`; `rag-connector dataset sync`).
  Writes a **new** Dataset from a connector instance's corpus as it is now,
  never touching the Dataset it follows (whose Test Sets cite its chunk ids).
  Lineage between the two Datasets goes in the new core as the manifest key
  `derived_from` (`dataset_id`, `core_sha256`), written once and covered by
  `core_sha256`; the instance (`connection_sha256`) and the audit that
  motivated the copy go in `.rag-connector/syncs/<sync-id>/sync.json`, since
  they describe one backend. A cited audit must be of the source's core and of
  the same connector instance, or the sync is refused; a backend that moved on
  since the audit is recorded as `backend_matches_audit: false`.
  `write_dataset_folder` and `export_dataset_from_connector` gain
  `derived_from=`, and `Dataset` a `derived_from` property.

- **Dataset spec: rule 9, "a Dataset is static; the backend is not".**
  Anything that describes a backend (a connection, an id map, a "connected"
  status) is recorded per connector instance, never as one slot per Dataset,
  and is never shared between instances, even of one connector type over
  identical chunks.

- **A shared Datasets directory** (`rag_connector.datasets_dir`). One place
  every product looks for Datasets: an explicit path, else
  `RAG_CONNECTOR_DATASETS_DIR`, else `datasets_dir` in
  `~/.rag-connector/config.json`, else the default: `datasets/` in the repository
  when running from a source checkout (gitignored), else
  `~/rag-connector/datasets`. A checkout also ships the prechunked Pelorus Space
  v2.1 Dataset (`ds-900cf7746b744988`) in `examples/pelorus-space-v2.1/`, to be
  copied into the directory. API:
  `datasets_dir`, `resolve_datasets_dir` (also says which rule chose it),
  `set_datasets_dir`, `list_dataset_folders` (manifest only; does not verify),
  `default_datasets_dir`, `config_path`. CLI: `rag-connector datasets-dir
  [--set PATH | --unset] [--json]` and `rag-connector dataset list`;
  `dataset build` and `dataset export` now default `--out` to a folder inside
  the directory (an explicit `--out` behaves as before).

## 0.2.0a2 — 2026-09-28

Additive, except the bundled demo corpus, which changes.

- **Changed: the bundled Pelorus Space corpus is version 2** (2026-09-27):
  28 documents and 426 frozen chunks at 1000/200, replacing 92 documents and
  605 chunks. Every chunk id and the bundled Dataset id change, so anything
  that cited version-1 chunk ids must be rebuilt. Version 1 was two layers,
  20 guides plus the 72 short documents they were written from; version 2
  keeps one realistic set (formal terms, guides, brochures, an FAQ, a dated
  notice), fixes accidental contradictions, and adds deliberate test
  material (a dated conflicting notice; two scope-in-another-chunk cases).
  See `src/rag_connector/corpus/README.md`.

- **Dataset spec, `rag-connector-dataset` 1.0** (`docs/dataset-spec.md`,
  versioned separately from this package) and `rag_connector.dataset`. A
  Dataset folder has a write-once core (`dataset.json`, `data/chunks.jsonl`,
  `data/sources.json`), a reserved `testsets/` area defined by the Test Set
  spec, and one `extensions/<tool>/` area per tool behind an `extension.json`
  envelope. Readers verify `chunk_inventory_sha256` (testset-kit's
  `chunk-inventory-v1`, adopted exactly) and `core_sha256` and refuse a
  mismatch; the Dataset id is derived from the chunk inventory, so a re-chunk
  is a new Dataset. API: `write_dataset_folder`, `read_dataset_folder`,
  `chunk_inventory_sha256`, `source_manifest_from_chunks`, `list_extensions`,
  `write_extension_envelope`. RAGauge's pre-spec Dataset folders stay readable
  through `read_legacy_dataset_folder` (read-only, unverified, never migrated).
- `CHUNKER_METHOD` / `CHUNKER_VERSION` in the ingest kit name the splitting
  behaviour a Dataset records.
- **`rag-connector dataset build`** (chunk a documents folder, no vector store)
  and **`rag-connector dataset export`** (freeze a connector's corpus, without
  embeddings), with library forms `build_dataset_from_folder` and
  `export_dataset_from_connector`.
- **Derived results** in the contract: the four-field model (covered chunk ids,
  served text, kind `chunk`/`summary`/`gap` with `group` accepted as
  `summary`, optional curator notes) plus `item_index` / `item_label`, with the
  key constants and helpers in `rag_connector.derived`. The validator checks
  these declarations when a connector makes them.

## 0.2.0a1 — first public release

The first release published to PyPI, and the first from this public repository.
Development before it happened in a private repository whose history is not
carried here; its `v0.1.0a0` and `v0.2.0a0` tags were never published, and this
version is numbered after them so no version goes backwards.

What it contains:

- The black-box retrieval contract (`RagPipeline`, `ChunkRecord`,
  `RetrievedChunk`), retrieval-mode and score semantics, and stable chunk
  identity.
- Optional capabilities: corpus reading, query embedding, indexed chunk vectors,
  generation, dataset listing, run snapshots, publication and telemetry.
- The connector registry (`rag_connector.connectors` entry points) with
  reconstructable, secret-free connection documents.
- The conformance validator and reusable connector test kit
  (`rag-connector validate`).
- The Reference RAG, a local FastEmbed + Chroma implementation (`reference`
  extra).
- The ingest kit (`rag_connector.ingest`) and the bundled Pelorus Space demo
  corpus: 92 documents and the frozen 605-chunk split that RAGauge and Pelorus
  Query both cite.
