"""Dataset comparisons (docs/dataset-spec.md, "Comparisons"), on hand-made Datasets.

Every expected value is derived by hand from the fixture text in the comments,
never from the code's output. Shingles are runs of 8 words taken within a
chunk (``SHINGLE_WORDS``); a chunk of n >= 8 words has n - 7 of them.
"""

from __future__ import annotations

import pytest

from rag_connector.base import ChunkRecord
from rag_connector.compare import (
    COMPARISONS_DIR,
    CONTAINMENT_MATCH,
    SHINGLE_WORDS,
    compare_datasets,
    list_comparisons,
    read_comparison,
    record_comparison,
)
from rag_connector.dataset import chunker_chunking, write_dataset_folder

# a.md, chunk 0: 10 words; chunk 1: 11 words.
A0 = "the quick brown fox jumps over the lazy dog today"
A1 = "and then the fox ran far away into the dark forest"
# b.md: 10 words.
B0 = "beta document holds one single chunk of plain text here"


def _c(cid, text, doc, idx=0, meta=None):
    return ChunkRecord(chunk_id=cid, doc_id=doc, source_file=doc,
                       doc_chunk_index=idx, global_index=None, text=text,
                       metadata=dict(meta or {}))


def _ds(tmp_path, name, chunks):
    return write_dataset_folder(
        tmp_path / name, chunks, name=name,
        chunking=chunker_chunking(chunk_size=100, chunk_overlap=0))


OLD = [_c("a-0", A0, "a.md", 0), _c("a-1", A1, "a.md", 1), _c("b-0", B0, "b.md")]


def _doc(cmp, old_doc_id):
    return next(d for d in cmp.summary["documents"] if d["old_doc_id"] == old_doc_id)


def test_constants_are_the_ones_the_design_names():
    assert SHINGLE_WORDS == 8
    assert CONTAINMENT_MATCH == 0.9


def test_identical(tmp_path):
    old = _ds(tmp_path, "old", OLD)
    new = _ds(tmp_path, "new", OLD)
    cmp = compare_datasets(old, new)
    assert cmp.verdict == "identical"
    assert _doc(cmp, "a.md")["status"] == "same_text"
    assert _doc(cmp, "a.md")["match"] == "id"
    assert cmp.chunk_map() == {"a-0": "a-0", "a-1": "a-1", "b-0": "b-0"}


def test_a_copy_with_new_ids_is_ids_changed_only(tmp_path):
    # Another environment: same texts, every chunk and document id new.
    new_chunks = [_c("x-0", A0, "x.md", 0), _c("x-1", A1, "x.md", 1),
                  _c("y-0", B0, "y.md")]
    cmp = compare_datasets(_ds(tmp_path, "old", OLD), _ds(tmp_path, "new", new_chunks))
    assert cmp.verdict == "ids_changed_only"
    a = _doc(cmp, "a.md")
    assert (a["status"], a["new_doc_id"], a["match"]) == ("same_text", "x.md", "chunks")
    assert cmp.document_map() == {"a.md": "x.md", "b.md": "y.md"}
    assert cmp.chunk_map() == {"a-0": "x-0", "a-1": "x-1", "b-0": "y-0"}
    assert cmp.summary["document_counts"]["added"] == 0


def test_rechunked_into_one_chunk_is_same_documents(tmp_path):
    # a.md's two chunks become one; its words are unchanged and in order, so
    # every shingle of each side is in the other's text: both shares 1.0.
    new_chunks = [_c("x-0", A0 + " " + A1, "x.md"), _c("y-0", B0, "y.md")]
    cmp = compare_datasets(_ds(tmp_path, "old", OLD), _ds(tmp_path, "new", new_chunks))
    a = _doc(cmp, "a.md")
    assert (a["status"], a["new_doc_id"], a["match"]) == ("rechunked", "x.md", "containment")
    assert (a["old_in_new"], a["new_in_old"]) == (1.0, 1.0)
    assert cmp.verdict == "same_documents"
    # Neither old chunk's exact text survives: no chunk mapping for a.md.
    assert cmp.chunk_map() == {"b-0": "y-0"}


def test_an_overlap_in_the_new_chunking_is_not_a_difference(tmp_path):
    # x-0 repeats the first three words of A1 ("and then the"), as an
    # overlapping chunker does. Shingles are taken within chunks, so the
    # repeated words still read as the same text in the same order.
    new_chunks = [_c("x-0", A0 + " and then the", "x.md", 0),
                  _c("x-1", A1, "x.md", 1), _c("y-0", B0, "y.md")]
    cmp = compare_datasets(_ds(tmp_path, "old", OLD), _ds(tmp_path, "new", new_chunks))
    a = _doc(cmp, "a.md")
    # a-1's exact text survives as x-1, so step 2 (matched chunks) finds x.md.
    assert (a["status"], a["match"]) == ("rechunked", "chunks")
    assert (a["old_in_new"], a["new_in_old"]) == (1.0, 1.0)
    assert cmp.verdict == "same_documents"
    assert cmp.chunk_map() == {"a-1": "x-1", "b-0": "y-0"}


def test_an_edited_word_is_changed_with_its_shares(tmp_path):
    # One chunk of 40 distinct words w0..w39: 33 shingles. Editing the last
    # word touches only the shingle starting at w32: 32 of 33 survive each
    # way, 0.9697 >= 0.9, so the documents still match, as changed.
    words = [f"w{i}" for i in range(40)]
    edited = words[:-1] + ["CHANGED"]
    old = _ds(tmp_path, "old", [_c("p-0", " ".join(words), "p.md")])
    new = _ds(tmp_path, "new", [_c("q-0", " ".join(edited), "q.md")])
    cmp = compare_datasets(old, new)
    p = _doc(cmp, "p.md")
    assert (p["status"], p["new_doc_id"], p["match"]) == ("changed", "q.md", "containment")
    assert p["old_in_new"] == p["new_in_old"] == round(32 / 33, 4) == 0.9697
    assert cmp.verdict == "content_changed"


def test_below_the_containment_share_is_removed_and_added(tmp_path):
    # Editing w20 touches the shingles starting at w13..w20: 8 of 33 lost,
    # 25/33 = 0.758 < 0.9: no match.
    words = [f"w{i}" for i in range(40)]
    edited = words[:20] + ["CHANGED"] + words[21:]
    old = _ds(tmp_path, "old", [_c("p-0", " ".join(words), "p.md")])
    new = _ds(tmp_path, "new", [_c("q-0", " ".join(edited), "q.md")])
    cmp = compare_datasets(old, new)
    assert _doc(cmp, "p.md")["status"] == "removed"
    added = [d for d in cmp.summary["documents"] if d["status"] == "added"]
    assert [d["new_doc_id"] for d in added] == ["q.md"]
    assert cmp.verdict == "different_corpus"  # 0 of 1 documents matched


def test_a_document_lost_and_one_gained(tmp_path):
    other = "an unrelated page about something else entirely with many words"
    new_chunks = [_c("x-0", A0, "x.md", 0), _c("x-1", A1, "x.md", 1),
                  _c("z-0", other, "z.md")]
    cmp = compare_datasets(_ds(tmp_path, "old", OLD), _ds(tmp_path, "new", new_chunks))
    assert _doc(cmp, "b.md")["status"] == "removed"
    assert cmp.summary["document_counts"] == {
        "same_text": 1, "rechunked": 0, "changed": 0, "ambiguous": 0,
        "removed": 1, "added": 1}
    # 1 of 2 documents matched: 0.5 is not below the same-corpus share.
    assert cmp.verdict == "content_changed"


def test_an_unrelated_corpus(tmp_path):
    new_chunks = [_c("z-0", "nothing in common with the older corpus at all here", "z.md")]
    cmp = compare_datasets(_ds(tmp_path, "old", OLD), _ds(tmp_path, "new", new_chunks))
    assert cmp.verdict == "different_corpus"


DUP = "a page copied twice into the channel word for word with care"


def _dups(prefix, titles):
    return [_c(f"{prefix}{i}-0", DUP, f"{prefix}{i}.md", meta={"title": t})
            for i, t in enumerate(titles)]


def test_byte_identical_documents_are_ambiguous_without_a_key(tmp_path):
    old = _ds(tmp_path, "old", _dups("d", ["T1", "T2"]))
    new = _ds(tmp_path, "new", _dups("e", ["T1", "T2"]))
    cmp = compare_datasets(old, new)
    d0 = _doc(cmp, "d0.md")
    assert d0["status"] == "ambiguous"
    assert d0["candidate_new_doc_ids"] == ["e0.md", "e1.md"]
    assert cmp.summary["document_counts"]["added"] == 0  # held in doubt, not added
    assert cmp.chunk_map() == {}


def test_a_named_key_breaks_the_tie_and_pairs_the_chunks(tmp_path):
    old = _ds(tmp_path, "old", _dups("d", ["T1", "T2"]))
    new = _ds(tmp_path, "new", _dups("e", ["T2", "T1"]))  # titles swapped
    cmp = compare_datasets(old, new, doc_key="title")
    assert cmp.document_map() == {"d0.md": "e1.md", "d1.md": "e0.md"}
    assert _doc(cmp, "d0.md")["match"] == "key"
    # Inside the matched pair the shared text is unique: same_text, mapped.
    assert _doc(cmp, "d0.md")["status"] == "same_text"
    assert cmp.chunk_map() == {"d0-0": "e1-0", "d1-0": "e0-0"}
    assert cmp.verdict == "ids_changed_only"


def test_a_key_alone_never_matches(tmp_path):
    # Same title, unrelated text: the key is only a tiebreak.
    old = _ds(tmp_path, "old", [_c("p-0", A0, "p.md", meta={"title": "T"})])
    new = _ds(tmp_path, "new", [_c("q-0", B0, "q.md", meta={"title": "T"})])
    cmp = compare_datasets(old, new, doc_key="title")
    assert _doc(cmp, "p.md")["status"] == "removed"


def test_short_chunks_are_compared_whole(tmp_path):
    # Both chunks are shorter than 8 words; each is looked up whole, as words,
    # in the other side's text.
    old = _ds(tmp_path, "old", [_c("s-0", "Yes.", "s.md", 0),
                                _c("s-1", "No way.", "s.md", 1)])
    new = _ds(tmp_path, "new", [_c("t-0", "Yes.  No way.", "t.md")])
    cmp = compare_datasets(old, new)
    s = _doc(cmp, "s.md")
    assert (s["status"], s["new_doc_id"]) == ("rechunked", "t.md")
    assert (s["old_in_new"], s["new_in_old"]) == (1.0, 1.0)


def test_record_read_and_list(tmp_path):
    old = _ds(tmp_path, "old", OLD)
    new = _ds(tmp_path, "new", [_c("x-0", A0, "x.md", 0), _c("x-1", A1, "x.md", 1),
                                _c("y-0", B0, "y.md")])
    cmp = record_comparison(tmp_path / "new", compare_datasets(old, new))
    assert cmp.path is not None
    assert cmp.path == tmp_path / "new" / COMPARISONS_DIR / cmp.comparison_id
    again = read_comparison(cmp.path)
    assert again.verdict == "ids_changed_only"
    assert again.chunk_map() == cmp.chunk_map()
    listed = list_comparisons(tmp_path / "new")
    assert [s["comparison_id"] for s in listed] == [cmp.comparison_id]
    assert "documents" not in listed[0]


def test_recording_refuses_the_older_folder(tmp_path):
    old = _ds(tmp_path, "old", OLD)
    new = _ds(tmp_path, "new", [_c("x-0", A0, "x.md")])
    with pytest.raises(ValueError, match="refusing"):
        record_comparison(tmp_path / "old", compare_datasets(old, new))


def test_identical_copies_count_as_present_but_stay_unpaired(tmp_path):
    # Two byte-identical documents on each side, same titles: the text is all
    # there, so the verdict is a plain copy, but which copy is which is not
    # known, and nothing pairs them (a copy's module may differ).
    old = _ds(tmp_path, "old", _dups("d", ["T", "T"]))
    new = _ds(tmp_path, "new", _dups("e", ["T", "T"]))
    cmp = compare_datasets(old, new, doc_key="title")
    d0 = _doc(cmp, "d0.md")
    assert (d0["status"], d0["identical_candidates"],
            d0["identical_candidates_same_chunks"]) == ("ambiguous", True, True)
    assert cmp.summary["identical_copies_unpaired"] == 2
    assert cmp.verdict == "ids_changed_only"
    assert cmp.chunk_map() == {}


R = "this sentence is repeated twice inside one long document"
Q = "while this one appears only once in the whole corpus"


def test_a_text_repeated_inside_a_document_is_paired_in_order(tmp_path):
    # R is held twice on each side: ambiguous corpus-wide. Q is unique and
    # places r.md in s.md (step 2); inside the pair, R's two copies are paired
    # in document order: r-0 -> s-0, r-2 -> s-2.
    old = _ds(tmp_path, "old", [_c("r-0", R, "r.md", 0), _c("r-1", Q, "r.md", 1),
                                _c("r-2", R, "r.md", 2)])
    new = _ds(tmp_path, "new", [_c("s-0", R, "s.md", 0), _c("s-1", Q, "s.md", 1),
                                _c("s-2", R, "s.md", 2)])
    cmp = compare_datasets(old, new)
    assert _doc(cmp, "r.md")["status"] == "same_text"
    assert cmp.chunk_map() == {"r-0": "s-0", "r-1": "s-1", "r-2": "s-2"}
    assert cmp.verdict == "ids_changed_only"


def test_identical_copies_recut_are_same_documents(tmp_path):
    # Each copy is one chunk of DUP + A0 on the older side and two chunks
    # (DUP | A0) on the newer: the same text, cut differently. Present, not a
    # plain id change.
    old = _ds(tmp_path, "old", [
        _c(f"d{i}-0", DUP + " " + A0, f"d{i}.md") for i in range(2)])
    new = _ds(tmp_path, "new", [
        c for i in range(2) for c in (_c(f"e{i}-0", DUP, f"e{i}.md", 0),
                                      _c(f"e{i}-1", A0, f"e{i}.md", 1))])
    cmp = compare_datasets(old, new)
    d0 = _doc(cmp, "d0.md")
    assert (d0["identical_candidates"],
            d0["identical_candidates_same_chunks"]) == (True, False)
    assert cmp.verdict == "same_documents"


def test_the_command_records_in_the_newer_dataset(tmp_path, capsys):
    import json

    from rag_connector.cli import main

    _ds(tmp_path, "old", OLD)
    _ds(tmp_path, "new", [_c("x-0", A0, "x.md", 0), _c("x-1", A1, "x.md", 1),
                          _c("y-0", B0, "y.md")])
    assert main(["dataset", "compare", str(tmp_path / "old"),
                 str(tmp_path / "new")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["verdict"] == "ids_changed_only"
    assert [s["comparison_id"] for s in list_comparisons(tmp_path / "new")] \
        == [printed["comparison_id"]]
    assert list_comparisons(tmp_path / "old") == []
