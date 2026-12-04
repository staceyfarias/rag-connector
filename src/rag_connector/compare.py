"""Compare two frozen Datasets: which documents and chunks are the same text.

An audit (``audit.py``) compares a Dataset with a connector's corpus as it is
now. A **comparison** compares two Datasets on disk: an older one and a newer
one taken from another copy of the same documents (another environment, an
index rebuild, a re-chunk). It needs no connector and no network, and it
changes nothing; it is evidence an application uses to decide whether work
keyed to the older Dataset's chunks (a Test Set's answer key, say) can be
carried to the newer one, and how.

**Chunks** match by the audit's rules, shared with it, never positional: the
same chunk id, then the exact text when exactly one unmatched chunk on each side
carries it. A text shared by several candidates is ``ambiguous``.

**Documents** match in this order, never guessed (an owner decision,
2026-12-04, design ``rag-eval/docs_pm/design-2026-12-04-testset-validity-and-
rebind.md`` D1):

1. the same ``doc_id``;
2. the document's matched chunks: every chunk of the older document that
   matched by id or text lies in one newer document;
3. **containment**: the share of the older document's text found in a newer
   document is at least :data:`CONTAINMENT_MATCH`, for exactly one candidate
   that no other older document also claims;
4. a ``doc_key`` the caller names (a metadata field, or ``source_file``), only
   to break a tie left by 2 or 3: never a match on its own.

Text is compared as **word shingles** (runs of :data:`SHINGLE_WORDS`
whitespace-separated words) taken *within* each chunk, looked up in the other
document's text: so chunk boundaries and overlaps on either side do not count
as differences, and a document whose words are all still there in the same
order is the same text however it is now cut. Case and punctuation count;
whitespace does not.

Per matched document: ``same_text`` (every chunk's text found again, one for
one; ids may differ), ``rechunked`` (the same text, cut into other chunks), or
``changed`` (the text itself differs; both shares are recorded). Unmatched:
``removed``, ``added``, ``ambiguous`` (with its candidates).

See ``docs/dataset-spec.md`` ("Comparisons").
"""

from __future__ import annotations

import json
import os
import secrets
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .audit import (
    PRIVATE_AREA,
    _chunking_profile,
    _ensure_private_area,
    _match,
    _sha,
    _utc_now,
    _write_json,
)
from .base import ChunkRecord
from .dataset import Dataset, read_dataset_folder

__all__ = [
    "COMPARISONS_DIR",
    "COMPARISON_FORMAT_VERSION",
    "COMPARISON_VERDICTS",
    "CONTAINMENT_MATCH",
    "DOCUMENT_STATUSES",
    "SHINGLE_WORDS",
    "DatasetComparison",
    "compare_datasets",
    "list_comparisons",
    "read_comparison",
    "record_comparison",
]

COMPARISON_FORMAT_VERSION = "1"
COMPARISONS_DIR = f"{PRIVATE_AREA}/comparisons"

#: Words per shingle. Eight words almost never repeat by chance across a
#: corpus of prose, and a chunk shorter than that is compared whole.
SHINGLE_WORDS = 8

#: The share of an older document's text a newer document must hold to be
#: matched to it by containment (step 3). Recorded in every comparison.
CONTAINMENT_MATCH = 0.9

#: Below this share of matched documents the two Datasets are not two copies
#: of one corpus.
_SAME_CORPUS_SHARE = 0.5

DOCUMENT_STATUSES = (
    "same_text",   # every chunk's text found again, one for one (ids may differ)
    "rechunked",   # the same text, cut into other chunks
    "changed",     # matched, but the text itself differs (shares recorded)
    "ambiguous",   # several candidates; not assigned
    "removed",     # no newer document holds it
    "added",       # a newer document no older document matched
)

COMPARISON_VERDICTS = (
    "identical",         # the same chunk inventory: same ids, same texts
    "ids_changed_only",  # every document same_text, nothing added or lost
    "same_documents",    # every document same_text or rechunked, nothing added
    "content_changed",   # some documents changed, removed, added or ambiguous
    "different_corpus",  # fewer than half the older documents matched at all
)

_MATCHED = ("same_text", "rechunked", "changed")


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

def _words(text: str) -> list[str]:
    return text.split()


class _DocText:
    """One document's text as the comparison reads it.

    ``own``: the shingles taken within each chunk (a chunk shorter than
    :data:`SHINGLE_WORDS` words contributes its whole text as one *short
    piece*). ``joined``: the chunks' text joined in ``doc_chunk_index`` order,
    as words, and its shingles: what another document's pieces are looked up
    in.
    """

    def __init__(self, chunks: Sequence[ChunkRecord]):
        ordered = sorted(chunks, key=lambda c: (c.doc_chunk_index, c.chunk_id))
        self.own: set[int] = set()
        self.short: set[str] = set()
        joined: list[str] = []
        for c in ordered:
            w = _words(c.text)
            joined.extend(w)
            if len(w) >= SHINGLE_WORDS:
                self.own.update(_shingles(w))
            elif w:
                self.short.add(" ".join(w))
        self.joined_text = " " + " ".join(joined) + " "
        self.joined: set[int] = _shingles(joined)

    @property
    def size(self) -> int:
        return len(self.own) + len(self.short)


def _shingles(words: Sequence[str]) -> set[int]:
    n = SHINGLE_WORDS
    if len(words) < n:
        return set()
    return {hash(" ".join(words[i:i + n])) for i in range(len(words) - n + 1)}


def _share(piece_of: _DocText, found_in: _DocText) -> float:
    """The share of ``piece_of``'s own text found in ``found_in``'s joined text."""
    if piece_of.size == 0:
        return 1.0 if found_in.size == 0 else 0.0
    found = len(piece_of.own & found_in.joined)
    found += sum(1 for p in piece_of.short if f" {p} " in found_in.joined_text)
    return found / piece_of.size


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetComparison:
    """One comparison of an older Dataset with a newer one.

    ``summary`` is written to ``comparison.json`` and holds the verdict, the
    counts and one entry per document; ``chunks`` is one row per older chunk
    plus one per ``added`` newer chunk, written to ``chunks.jsonl``.
    """

    comparison_id: str
    summary: Mapping[str, Any]
    chunks: list[dict[str, Any]] = field(repr=False)
    path: Path | None = None

    @property
    def verdict(self) -> str:
        return str(self.summary["verdict"])

    def document_map(self) -> dict[str, str]:
        """Older ``doc_id`` -> newer ``doc_id``, for every matched document."""
        return {d["old_doc_id"]: d["new_doc_id"]
                for d in self.summary["documents"]
                if d["status"] in _MATCHED}

    def chunk_map(self) -> dict[str, str]:
        """Older ``chunk_id`` -> newer ``chunk_id``, for every chunk whose
        exact text was found again (``unchanged`` or ``id_changed``)."""
        return {r["chunk_id"]: r["new_chunk_id"] for r in self.chunks
                if r.get("chunk_id") and r["status"] in ("unchanged", "id_changed")}


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------

def _key_value(chunks: Sequence[ChunkRecord], doc_key: str) -> Any:
    first = chunks[0]
    if doc_key in ("source_file", "doc_id", "content_module_id"):
        return getattr(first, doc_key)
    return (first.metadata or {}).get(doc_key)


def _chunk_rows(rows: list[dict[str, Any]],
                new_doc_of: Mapping[str, str]) -> list[dict[str, Any]]:
    """The audit's rows, in this module's words: ``new_`` for the newer side."""
    out = []
    for row in rows:
        r = dict(row)
        if "backend_chunk_id" in r:
            r["new_chunk_id"] = r.pop("backend_chunk_id")
            r["new_doc_id"] = new_doc_of.get(r["new_chunk_id"])
        if "candidate_backend_chunk_ids" in r:
            r["candidate_new_chunk_ids"] = r.pop("candidate_backend_chunk_ids")
        if "backend_text_sha256" in r:
            r["new_text_sha256"] = r.pop("backend_text_sha256")
        if r["status"] == "added":
            r["new_doc_id"] = r.pop("doc_id")
        out.append(r)
    return out


def compare_datasets(
    old: Dataset,
    new: Dataset,
    *,
    doc_key: str | None = None,
    created_at: str | None = None,
) -> DatasetComparison:
    """Compare the older Dataset ``old`` with the newer ``new``. Writes nothing.

    ``doc_key`` names a field that identifies a document on both sides
    (``source_file`` or a metadata key); it only breaks a tie between
    candidates the text left, never matches documents on its own.
    """
    old_docs: dict[str, list[ChunkRecord]] = defaultdict(list)
    new_docs: dict[str, list[ChunkRecord]] = defaultdict(list)
    for c in old.chunks:
        old_docs[c.doc_id].append(c)
    for c in new.chunks:
        new_docs[c.doc_id].append(c)
    new_doc_of = {c.chunk_id: c.doc_id for c in new.chunks}

    rows, _ = _match(old.chunks, new.chunks)
    chunk_rows = _chunk_rows(rows, new_doc_of)
    rows_by_old_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in chunk_rows:
        if r.get("chunk_id"):
            rows_by_old_doc[r["doc_id"]].append(r)

    texts_old = {d: _DocText(cs) for d, cs in old_docs.items()}
    texts_new = {d: _DocText(cs) for d, cs in new_docs.items()}

    match: dict[str, tuple[str, str]] = {}      # old doc -> (new doc, how)
    taken: set[str] = set()                     # new docs matched
    candidates: dict[str, list[str]] = {}       # old doc -> tied candidates

    # 1. Same doc_id.
    for d in sorted(old_docs):
        if d in new_docs:
            match[d] = (d, "id")
            taken.add(d)

    # 2. The document's matched chunks all lie in one newer document.
    votes: dict[str, set[str]] = {}
    for d in sorted(old_docs):
        if d in match:
            continue
        homes = {r["new_doc_id"] for r in rows_by_old_doc[d]
                 if r["status"] in ("unchanged", "id_changed")}
        if len(homes) == 1:
            votes[d] = homes
    claimed_by = Counter(next(iter(h)) for h in votes.values())
    for d, homes in votes.items():
        n = next(iter(homes))
        if n not in taken and claimed_by[n] == 1:
            match[d] = (n, "chunks")
            taken.add(n)

    # 3. Containment, against newer documents still free.
    index: dict[int, set[str]] = defaultdict(set)
    for n, t in texts_new.items():
        if n not in taken:
            for s in t.joined:
                index[s].add(n)
    proposals: dict[str, list[tuple[str, float]]] = {}
    for d in sorted(old_docs):
        if d in match:
            continue
        t = texts_old[d]
        hits: Counter = Counter()
        for s in t.own:
            for n in index.get(s, ()):
                hits[n] += 1
        pool = [n for n, _ in hits.most_common(5)]
        if t.short and not t.own:  # a document of short chunks only
            pool = [n for n in texts_new if n not in taken]
        shares = [(n, _share(t, texts_new[n])) for n in pool]
        proposals[d] = sorted(((n, s) for n, s in shares if s >= CONTAINMENT_MATCH),
                              key=lambda x: (-x[1], x[0]))
    wanted = Counter(n for ps in proposals.values() for n, _ in ps)
    for d, ps in proposals.items():
        if len(ps) == 1 and wanted[ps[0][0]] == 1:
            match[d] = (ps[0][0], "containment")
            taken.add(ps[0][0])
        elif ps:
            candidates[d] = [n for n, _ in ps]

    # 4. A named key breaks a tie the text left; never matches on its own.
    if doc_key:
        for d in sorted(candidates):
            want = _key_value(old_docs[d], doc_key)
            if want in (None, ""):
                continue
            pick = [n for n in candidates[d] if n not in taken
                    and _key_value(new_docs[n], doc_key) == want]
            if len(pick) == 1:
                match[d] = (pick[0], "key")
                taken.add(pick[0])
                del candidates[d]

    # A text several chunks share corpus-wide (a duplicated document, a
    # repeated boilerplate chunk) is ambiguous between documents; once the
    # documents are matched, assign it inside the pair. A text the pair holds
    # k times on each side is paired in document order: the texts are
    # identical, so only their places differ, and those are the document's.
    old_by_id = {c.chunk_id: c for c in old.chunks}
    new_by_id = {c.chunk_id: c for c in new.chunks}
    assigned = {r["new_chunk_id"] for r in chunk_rows
                if r.get("chunk_id") and r.get("new_chunk_id")}
    for d, (n, _) in match.items():
        pending: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows_by_old_doc[d]:
            if r["status"] == "ambiguous":
                pending[_sha(old_by_id[r["chunk_id"]].text)].append(r)
        for text_sha, rs in pending.items():
            free = sorted(
                (new_by_id[cid] for cid in
                 {cid for r in rs for cid in r["candidate_new_chunk_ids"]}
                 if new_doc_of.get(cid) == n and cid not in assigned),
                key=lambda c: (c.doc_chunk_index, c.chunk_id))
            if len(free) != len(rs):
                continue
            rs.sort(key=lambda r: (old_by_id[r["chunk_id"]].doc_chunk_index,
                                   r["chunk_id"]))
            for r, c in zip(rs, free):
                r.update({"status": "id_changed" if c.chunk_id != r["chunk_id"]
                          else "unchanged", "new_chunk_id": c.chunk_id,
                          "new_doc_id": n, "match": "text_in_document"})
                r.pop("candidate_new_chunk_ids", None)
                assigned.add(c.chunk_id)

    # Per document.
    documents: list[dict[str, Any]] = []
    for d in sorted(old_docs):
        entry: dict[str, Any] = {"old_doc_id": d, "old_chunks": len(old_docs[d])}
        if d in match:
            n, how = match[d]
            own_rows = rows_by_old_doc[d]
            one_for_one = (
                all(r["status"] in ("unchanged", "id_changed")
                    and r.get("new_doc_id") == n for r in own_rows)
                and len(new_docs[n]) == len(own_rows)
            )
            old_in_new = _share(texts_old[d], texts_new[n])
            new_in_old = _share(texts_new[n], texts_old[d])
            if one_for_one:
                status = "same_text"
            elif old_in_new == 1.0 and new_in_old == 1.0:
                status = "rechunked"
            else:
                status = "changed"
            entry.update({
                "status": status, "new_doc_id": n, "match": how,
                "new_chunks": len(new_docs[n]),
                "old_in_new": round(old_in_new, 4),
                "new_in_old": round(new_in_old, 4),
            })
        elif d in candidates:
            mine = sorted(_sha(c.text) for c in old_docs[d])
            entry.update({
                "status": "ambiguous", "new_doc_id": None,
                "candidate_new_doc_ids": candidates[d],
                # Every candidate holds this document's whole text and nothing
                # else (both shares 1.0): its text is all there, only which
                # copy is which is unknown. ``..._same_chunks``: also cut the
                # same way, chunk text for chunk text.
                "identical_candidates": all(
                    _share(texts_old[d], texts_new[n]) == 1.0
                    and _share(texts_new[n], texts_old[d]) == 1.0
                    for n in candidates[d]),
                "identical_candidates_same_chunks": all(
                    sorted(_sha(c.text) for c in new_docs[n]) == mine
                    for n in candidates[d]),
            })
        else:
            entry.update({"status": "removed", "new_doc_id": None})
        documents.append(entry)
    in_doubt = {n for c in candidates.values() for n in c}
    for n in sorted(new_docs):
        if n not in taken and n not in in_doubt:
            documents.append({"old_doc_id": None, "status": "added",
                              "new_doc_id": n, "new_chunks": len(new_docs[n])})

    doc_counts = Counter(e["status"] for e in documents)
    chunk_counts = Counter(r["status"] for r in chunk_rows)
    copies = sum(1 for e in documents
                 if e["status"] == "ambiguous" and e["identical_candidates"])
    copies_same_chunks = sum(
        1 for e in documents if e["status"] == "ambiguous"
        and e["identical_candidates_same_chunks"])
    matched = sum(doc_counts[s] for s in _MATCHED) + copies
    if old.chunk_inventory_sha256 == new.chunk_inventory_sha256:
        verdict = "identical"
    elif old_docs and matched / len(old_docs) < _SAME_CORPUS_SHARE:
        verdict = "different_corpus"
    elif (doc_counts["same_text"] + copies_same_chunks == len(old_docs)
          and not doc_counts["added"] and not chunk_counts["added"]):
        verdict = "ids_changed_only"
    elif (doc_counts["same_text"] + doc_counts["rechunked"] + copies
          == len(old_docs) and not doc_counts["added"]):
        verdict = "same_documents"
    else:
        verdict = "content_changed"

    when = created_at or _utc_now()
    comparison_id = ("compare-" + when.replace("-", "").replace(":", "")
                     + "-" + secrets.token_hex(4))

    def side(ds: Dataset, docs: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "dataset_id": ds.dataset_id, "name": ds.name,
            "core_sha256": ds.core_sha256,
            "chunk_inventory_sha256": ds.chunk_inventory_sha256,
            "chunk_count": ds.chunk_count, "document_count": len(docs),
            "verified": ds.verified,
        }

    summary: dict[str, Any] = {
        "comparison_id": comparison_id,
        "format_version": COMPARISON_FORMAT_VERSION,
        "created_at": when,
        "old": side(old, old_docs),
        "new": side(new, new_docs),
        "verdict": verdict,
        "parameters": {"shingle_words": SHINGLE_WORDS,
                       "containment_match": CONTAINMENT_MATCH,
                       "doc_key": doc_key},
        "document_counts": {s: doc_counts.get(s, 0) for s in DOCUMENT_STATUSES},
        # Ambiguous documents whose candidates are all exact copies of them
        # (byte-identical duplicates): counted as present by the verdict.
        "identical_copies_unpaired": copies,
        "chunk_counts": dict(sorted(chunk_counts.items())),
        "chunking_profiles": {"old": _chunking_profile(old.chunks),
                              "new": _chunking_profile(new.chunks)},
        "documents": documents,
    }
    return DatasetComparison(comparison_id=comparison_id, summary=summary,
                             chunks=chunk_rows)


# ---------------------------------------------------------------------------
# Recording and reading
# ---------------------------------------------------------------------------

def record_comparison(folder: str | os.PathLike[str],
                      comparison: DatasetComparison) -> DatasetComparison:
    """Store ``comparison`` in the **newer** Dataset at ``folder``.

    Writes ``.rag-connector/comparisons/<comparison_id>/comparison.json`` and
    ``chunks.jsonl``, nothing else. The folder is re-read and verified and
    must be the newer Dataset compared; an existing directory is never
    overwritten.
    """
    target = Path(folder)
    dataset = read_dataset_folder(target)
    recorded = comparison.summary["new"]
    if dataset.core_sha256 != recorded.get("core_sha256"):
        raise ValueError(
            f"{target} holds core {dataset.core_sha256}, but the comparison's "
            f"newer Dataset is {recorded.get('core_sha256')}; refusing to "
            "record it here.")
    _ensure_private_area(target, dataset)
    area = target / COMPARISONS_DIR / comparison.comparison_id
    area.mkdir(parents=True, exist_ok=False)
    _write_json(area / "comparison.json", comparison.summary)
    (area / "chunks.jsonl").write_bytes("".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in comparison.chunks).encode("utf-8"))
    return DatasetComparison(comparison_id=comparison.comparison_id,
                             summary=comparison.summary,
                             chunks=comparison.chunks, path=area)


def read_comparison(path: str | os.PathLike[str]) -> DatasetComparison:
    """Read one recorded comparison directory."""
    area = Path(path)
    summary = json.loads((area / "comparison.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (area / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    return DatasetComparison(comparison_id=summary["comparison_id"],
                             summary=summary, chunks=rows, path=area)


def list_comparisons(folder: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Every recorded comparison's ``comparison.json`` without its document
    list, oldest first; each gains ``path``. An unreadable one is listed with
    a ``problem``."""
    root = Path(folder) / COMPARISONS_DIR
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(root.glob("*/comparison.json")):
        try:
            summary = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(summary, dict):
                raise ValueError("comparison.json must hold a JSON object")
        except ValueError as exc:
            out.append({"comparison_id": p.parent.name, "path": str(p.parent),
                        "problem": str(exc)})
            continue
        summary.pop("documents", None)
        summary["path"] = str(p.parent)
        out.append(summary)
    out.sort(key=lambda s: (str(s.get("created_at") or ""), s["comparison_id"]))
    return out
