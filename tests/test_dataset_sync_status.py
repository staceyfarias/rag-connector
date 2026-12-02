"""Dataset sync status: a baseline stored with a Dataset at pull time, a later
check against the backend, and the hooks export and sync call."""

from __future__ import annotations

import json

import pytest

from rag_connector import DatasetSyncChecker, DatasetSyncStatus
from rag_connector.base import ChunkRecord, RagPipeline
from rag_connector.capabilities import supports
from rag_connector.dataset import (
    DatasetBaselineError,
    export_dataset_from_connector,
    read_dataset_folder,
    record_dataset_baseline,
)
from rag_connector.errors import UnsupportedCapability
from rag_connector.sync import sync_dataset


def _chunk(chunk_id, text):
    return ChunkRecord(chunk_id=chunk_id, doc_id="a.md", source_file="a.md",
                       doc_chunk_index=0, global_index=None, text=text, metadata={})


class _Plain(RagPipeline):
    def query(self, text, top_k=5, *, answer_metadata=None):
        return []

    def pull_all_chunks(self):
        return [_chunk("c1", "Alpha.")]


class _Versioned(_Plain):
    """A backend with a version number: the baseline is the version at pull."""

    def __init__(self, version=1, fail=None):
        self.version, self.fail, self._at_pull = version, fail, None

    def pull_all_chunks(self):
        self._at_pull = self.version
        return super().pull_all_chunks()

    def _area(self, dataset_dir):
        from pathlib import Path
        area = Path(dataset_dir) / "extensions" / "fake"
        area.mkdir(parents=True, exist_ok=True)
        return area

    def record_dataset_baseline(self, dataset_dir):
        if self.fail:
            raise self.fail
        (self._area(dataset_dir) / "baseline.json").write_text(json.dumps(self._at_pull))
        return {"version": self._at_pull}

    def dataset_sync_status(self, dataset_dir, *, check=True):
        area = self._area(dataset_dir)
        if not (area / "baseline.json").is_file():
            return DatasetSyncStatus("unknown", next_step="refresh the Dataset")
        base = json.loads((area / "baseline.json").read_text())
        same = base == self.version
        return DatasetSyncStatus("in_sync" if same else "out_of_sync",
                                 evidence="backend version", checked_at="now",
                                 changes={} if same else {"versions": self.version - base})

    def dataset_sync_changes(self, dataset_dir):
        return {"versions_since": []}


def test_the_status_type_checks_its_fields():
    status = DatasetSyncStatus("out_of_sync", changes={"modules_changed": 2})
    assert status.to_dict()["changes"] == {"modules_changed": 2}
    assert status.to_dict()["authoritative"] is False
    for bad in ({"status": "valid"}, {"status": "unknown", "changes": {"x": "2"}},
                {"status": "unknown", "changes": {"x": True}},
                {"status": "unknown", "authoritative": "yes"}):
        with pytest.raises(ValueError):
            DatasetSyncStatus(**bad)


def test_base_defaults_are_unsupported_and_supports_says_so(tmp_path):
    plain = _Plain()
    for call in (lambda: plain.record_dataset_baseline(str(tmp_path)),
                 lambda: plain.dataset_sync_status(str(tmp_path)),
                 lambda: plain.dataset_sync_changes(str(tmp_path))):
        with pytest.raises(UnsupportedCapability):
            call()
    assert not supports(plain, "dataset_sync_status")
    assert supports(_Versioned(), "dataset_sync_status")
    assert isinstance(_Versioned(), DatasetSyncChecker)


def test_export_stores_the_baseline_taken_at_pull(tmp_path):
    pipe = _Versioned(version=1)
    export_dataset_from_connector(pipe, tmp_path / "ds", connector_type="fake", name="d")
    assert json.loads((tmp_path / "ds/extensions/fake/baseline.json").read_text()) == 1
    assert pipe.dataset_sync_status(str(tmp_path / "ds")).status == "in_sync"
    pipe.version = 3
    status = pipe.dataset_sync_status(str(tmp_path / "ds"))
    assert (status.status, dict(status.changes)) == ("out_of_sync", {"versions": 2})


def test_export_without_the_capability_is_unchanged(tmp_path):
    dataset = export_dataset_from_connector(_Plain(), tmp_path / "ds",
                                            connector_type="fake", name="d")
    assert dataset.chunk_count == 1 and not (tmp_path / "ds/extensions").exists()


def test_a_baseline_failure_keeps_the_dataset_and_says_so(tmp_path):
    pipe = _Versioned(fail=RuntimeError("endpoint down"))
    with pytest.raises(DatasetBaselineError, match="endpoint down") as err:
        export_dataset_from_connector(pipe, tmp_path / "ds", connector_type="fake", name="d")
    assert err.value.dataset.chunk_count == 1
    assert read_dataset_folder(tmp_path / "ds").dataset_id == err.value.dataset.dataset_id


def test_export_can_leave_the_baseline_to_the_caller(tmp_path):
    pipe = _Versioned()
    dataset = export_dataset_from_connector(pipe, tmp_path / "ds", connector_type="fake",
                                            name="d", record_baseline=False)
    assert not (tmp_path / "ds/extensions/fake/baseline.json").exists()
    assert record_dataset_baseline(pipe, tmp_path / "ds", dataset) == {"version": 1}
    assert record_dataset_baseline(_Plain(), tmp_path / "ds", dataset) is None


def test_sync_records_the_new_datasets_baseline_after_the_move(tmp_path):
    pipe = _Versioned(version=1)
    export_dataset_from_connector(pipe, tmp_path / "src", connector_type="fake", name="d")
    pipe.version = 2
    sync_dataset(tmp_path / "src", pipe, tmp_path / "copy", connector_type="fake")
    assert json.loads((tmp_path / "copy/extensions/fake/baseline.json").read_text()) == 2
    assert json.loads((tmp_path / "src/extensions/fake/baseline.json").read_text()) == 1


def test_a_sync_baseline_failure_keeps_the_new_dataset(tmp_path):
    pipe = _Versioned()
    export_dataset_from_connector(pipe, tmp_path / "src", connector_type="fake", name="d")
    pipe.fail = RuntimeError("endpoint down")
    with pytest.raises(DatasetBaselineError) as err:
        sync_dataset(tmp_path / "src", pipe, tmp_path / "copy", connector_type="fake")
    assert err.value.sync is not None and (tmp_path / "copy/dataset.json").is_file()
