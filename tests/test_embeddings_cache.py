import json
import os
import tempfile
from unittest.mock import patch, MagicMock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from expertise.embeddings_cache import GlobalEmbeddingsCache


def _make_pq_table(rows):
    """Build a pyarrow Table from dict rows for local testing."""
    paper_ids = [r["paper_id"] for r in rows]
    embeddings = [r["embedding"] for r in rows]
    models = [r["model"] for r in rows]
    year_months = [r["year_month"] for r in rows]
    embedding_dates = [r["embedding_date"] for r in rows]
    job_ids = [r.get("job_id", "test-job") for r in rows]
    return pa.table({
        "paper_id": pa.array(paper_ids, pa.string()),
        "embedding": pa.array(embeddings, pa.list_(pa.float32())),
        "model": pa.array(models, pa.string()),
        "year_month": pa.array(year_months, pa.string()),
        "embedding_date": pa.array(embedding_dates, pa.timestamp('ms')),
        "job_id": pa.array(job_ids, pa.string()),
    })


def _write_local_dataset(tmp_path, table):
    """Write a Hive-partitioned dataset locally so ds.dataset works."""
    df = table.to_pandas()
    for (model, ym, jid), grp in df.groupby(["model", "year_month", "job_id"]):
        part_dir = tmp_path / f"model={model}" / f"year_month={ym}" / f"job_id={jid}"
        part_dir.mkdir(parents=True, exist_ok=True)
        sub = grp.drop(columns=["model", "year_month", "job_id"])
        pq.write_table(pa.Table.from_pandas(sub, preserve_index=False), part_dir / "part-00000.parquet")
    return str(tmp_path)


class TestGlobalEmbeddingsCache:

    def test_get_embeddings_returns_embeddings(self, tmp_path):
        rows = [
            {"paper_id": "p1", "embedding": [0.1, 0.2], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000},
            {"paper_id": "p2", "embedding": [0.3, 0.4], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000},
        ]
        dataset_path = _write_local_dataset(tmp_path, _make_pq_table(rows))
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

        result = cache.get_embeddings(["p1", "p2"], "specter")
        assert result["p1"] == pytest.approx([0.1, 0.2])
        assert result["p2"] == pytest.approx([0.3, 0.4])

    def test_get_embeddings_filters_by_model(self, tmp_path):
        rows = [
            {"paper_id": "p1", "embedding": [0.1], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000},
            {"paper_id": "p1", "embedding": [0.9], "model": "scincl", "year_month": "2024-01", "embedding_date": 1705276800000},
        ]
        dataset_path = _write_local_dataset(tmp_path, _make_pq_table(rows))
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

        result = cache.get_embeddings(["p1"], "specter")
        assert result["p1"] == pytest.approx([0.1])

    def test_get_embeddings_for_models_multi_model(self, tmp_path):
        rows = [
            {"paper_id": "p1", "embedding": [0.1], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000},
            {"paper_id": "p1", "embedding": [0.9], "model": "scincl", "year_month": "2024-01", "embedding_date": 1705276800000},
        ]
        dataset_path = _write_local_dataset(tmp_path, _make_pq_table(rows))
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

        result = cache.get_embeddings_for_models(["p1"], ["specter", "scincl"])
        assert result["specter"]["p1"] == pytest.approx([0.1])
        assert result["scincl"]["p1"] == pytest.approx([0.9])

    def test_get_embeddings_missing_paper_returns_empty(self, tmp_path):
        rows = [
            {"paper_id": "p1", "embedding": [0.1], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000},
        ]
        dataset_path = _write_local_dataset(tmp_path, _make_pq_table(rows))
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

        result = cache.get_embeddings(["p99"], "specter")
        assert result == {}

    def test_get_embeddings_excludes_stale_embedding_when_mdate_newer(self, tmp_path):
        """If the paper's mdate is newer than the cached embedding_date, skip it."""
        rows = [
            {"paper_id": "p1", "embedding": [0.1], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000},
        ]
        dataset_path = _write_local_dataset(tmp_path, _make_pq_table(rows))
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

        # mdate is AFTER embedding_date -> stale cache entry, should be excluded
        result = cache.get_embeddings(["p1"], "specter", paper_mdates={"p1": 1717200000000})
        assert "p1" not in result

    def test_get_embeddings_includes_fresh_embedding_when_mdate_older(self, tmp_path):
        """If the paper's mdate is older than the cached embedding_date, keep it."""
        rows = [
            {"paper_id": "p1", "embedding": [0.1], "model": "specter", "year_month": "2024-01", "embedding_date": 1718409600000},
        ]
        dataset_path = _write_local_dataset(tmp_path, _make_pq_table(rows))
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

        # mdate is BEFORE embedding_date -> fresh cache entry, should be included
        result = cache.get_embeddings(["p1"], "specter", paper_mdates={"p1": 1704067200000})
        assert result["p1"] == pytest.approx([0.1])

    def test_get_embeddings_includes_when_no_mdate_provided(self, tmp_path):
        """If no mdate is provided, the embedding should be returned regardless."""
        rows = [
            {"paper_id": "p1", "embedding": [0.1], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000},
        ]
        dataset_path = _write_local_dataset(tmp_path, _make_pq_table(rows))
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

        result = cache.get_embeddings(["p1"], "specter")
        assert result["p1"] == pytest.approx([0.1])

    def test_get_embeddings_handles_null_embedding_date(self, tmp_path):
        """If embedding_date is null, do not skip (cannot determine staleness)."""
        table = pa.table({
            "paper_id": pa.array(["p1"], pa.string()),
            "embedding": pa.array([[0.1]], pa.list_(pa.float32())),
            "model": pa.array(["specter"], pa.string()),
            "year_month": pa.array(["2024-01"], pa.string()),
            "embedding_date": pa.array([None], pa.timestamp('ms')),
            "job_id": pa.array(["test-job"], pa.string()),
        })
        dataset_path = _write_local_dataset(tmp_path, table)
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

        result = cache.get_embeddings(["p1"], "specter", paper_mdates={"p1": 1717200000000})
        assert result["p1"] == pytest.approx([0.1])

    def test_get_embeddings_dataset_failure_returns_empty(self):
        """If reading the dataset fails, return empty dicts gracefully."""
        cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
        # _dataset is None, so _get_dataset will try GCS and fail
        result = cache.get_embeddings(["p1"], "specter")
        assert result == {}


def test_get_embeddings_returns_float32_arrays_from_double_lists(tmp_path):
    """Cache files written by the pipeline store list<double> (pyarrow's type
    for lists of Python floats). The reader must return compact float32 numpy
    arrays with the same values, and None for a null embedding (which embed()
    treats as a cache miss and recomputes)."""
    rng = np.random.default_rng(seed=0)
    e1 = rng.standard_normal(768).astype(np.float32)
    e2 = rng.standard_normal(768).astype(np.float32)
    table = pa.table({
        "paper_id": pa.array(["p1", "p2", "p3"], pa.string()),
        "embedding": pa.array([e1.tolist(), e2.tolist(), None], pa.list_(pa.float64())),
        "model": pa.array(["specter"] * 3, pa.string()),
        "year_month": pa.array(["2024-01"] * 3, pa.string()),
        "embedding_date": pa.array([1705276800000] * 3, pa.timestamp('ms')),
        "job_id": pa.array(["test-job"] * 3, pa.string()),
    })
    dataset_path = _write_local_dataset(tmp_path, table)
    cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
    cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

    result = cache.get_embeddings(["p1", "p2", "p3"], "specter")

    for pid, expected in (("p1", e1), ("p2", e2)):
        assert isinstance(result[pid], np.ndarray)
        assert result[pid].dtype == np.float32 and result[pid].shape == (768,)
        # Owns its memory, so the scanned batch buffer it came from can be freed.
        assert result[pid].base is None
        np.testing.assert_array_equal(result[pid], expected)
    assert result["p3"] is None


def test_embeddings_to_arrays_handles_chunks_slices_and_nulls():
    from expertise.embeddings_cache import _embeddings_to_arrays
    sliced = pa.array([[9.0], [1.0, 2.0]], pa.list_(pa.float64())).slice(1)
    with_nulls = pa.array([None, [], [3.0, 4.0]], pa.list_(pa.float64()))

    arrays = _embeddings_to_arrays(pa.chunked_array([sliced, with_nulls]))

    assert [None if a is None else a.tolist() for a in arrays] == [[1.0, 2.0], None, [], [3.0, 4.0]]
    assert all(a.dtype == np.float32 for a in arrays if a is not None)


def test_embeddings_to_arrays_rejects_non_list_columns():
    from expertise.embeddings_cache import _embeddings_to_arrays
    fixed = pa.array([[1.0, 2.0]], pa.list_(pa.float64(), 2))

    with pytest.raises(TypeError, match="fixed_size_list"):
        _embeddings_to_arrays(pa.chunked_array([fixed]))


def test_append_writes_double_lists_that_read_back_exactly(tmp_path):
    """New embeddings are float32 numpy arrays (or lists). The cache writer
    must store them as list<double>, the type existing cache files have, so
    the dataset keeps a single schema, and the values must read back exactly."""
    from expertise.execute_pipeline import _append_embeddings_to_global_cache
    rng = np.random.default_rng(seed=1)
    specter_p1 = rng.standard_normal(768).astype(np.float32)
    specter_p2 = rng.standard_normal(768).astype(np.float32)
    scincl_p1 = rng.standard_normal(768).astype(np.float32)
    new_embeddings = {
        "pub2vec_specter.jsonl": {"p1": specter_p1, "p2": specter_p2.tolist()},
        "pub2vec_scincl.jsonl": {"p1": scincl_p1},
    }
    written = {}
    bucket = MagicMock()
    bucket.name = "fake-bucket"
    cache_dir = tmp_path / "cache"
    real_write_dataset = pa.dataset.write_dataset

    def write_locally(table, path, **kwargs):
        written["table"] = table
        real_write_dataset(table, str(cache_dir), **kwargs)

    # One row per group, so the test can see that row groups are bounded.
    with patch("expertise.embeddings_cache.CACHE_ROWS_PER_GROUP", 1), \
         patch("pyarrow.dataset.dataset", side_effect=FileNotFoundError("no cache yet")), \
         patch("pyarrow.dataset.write_dataset", side_effect=write_locally):
        _append_embeddings_to_global_cache(new_embeddings, "jobs/job-1", "job-1", bucket)

    assert written["table"].schema.field("embedding").type == pa.list_(pa.float64())
    files = sorted(cache_dir.rglob("*.parquet"))
    assert files
    for f in files:
        metadata = pq.ParquetFile(f).metadata
        assert metadata.num_row_groups == metadata.num_rows  # one row per group

    cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
    cache._dataset = pa.dataset.dataset(str(cache_dir), partitioning="hive")
    result = cache.get_embeddings_for_models(["p1", "p2"], ["specter", "scincl"])
    np.testing.assert_array_equal(result["specter"]["p1"], specter_p1)
    np.testing.assert_array_equal(result["specter"]["p2"], specter_p2)
    np.testing.assert_array_equal(result["scincl"]["p1"], scincl_p1)


def test_streamed_scan_keeps_latest_embedding_across_batches(tmp_path):
    """The cache is scanned in record batches. A paper cached more than once
    (by different jobs) must still resolve to its latest embedding when the
    copies land in different batches, and stale copies must still be dropped."""
    rows = [
        {"paper_id": "p1", "embedding": [0.1], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000, "job_id": "old"},
        {"paper_id": "p2", "embedding": [0.2], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000, "job_id": "old"},
        {"paper_id": "p1", "embedding": [0.9], "model": "specter", "year_month": "2024-06", "embedding_date": 1718409600000, "job_id": "new"},
        {"paper_id": "p3", "embedding": [0.3], "model": "specter", "year_month": "2024-01", "embedding_date": 1705276800000, "job_id": "old"},
    ]
    dataset_path = _write_local_dataset(tmp_path, _make_pq_table(rows))
    cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
    cache.scan_batch_rows = 1  # every row in its own batch
    cache._dataset = pa.dataset.dataset(dataset_path, partitioning="hive")

    # p3 was modified after it was cached, so its cached copy is stale.
    result = cache.get_embeddings(["p1", "p2", "p3"], "specter", paper_mdates={"p3": 1717200000000})

    assert result["p1"] == pytest.approx([0.9])
    assert result["p2"] == pytest.approx([0.2])
    assert "p3" not in result


def test_scan_failure_midway_returns_empty():
    """A read error part-way through the scan is treated like an unreadable
    cache (no cached embeddings), as it was when the scan was one to_table()."""

    def failing_batches(**kwargs):
        yield pa.record_batch({
            "paper_id": ["p1"], "embedding": pa.array([[0.1]], pa.list_(pa.float64())),
            "model": ["specter"], "embedding_date": pa.array([1705276800000], pa.timestamp('ms')),
        })
        raise OSError("connection reset")

    cache = GlobalEmbeddingsCache(bucket_name="fake", cache_prefix="fake")
    cache._dataset = MagicMock()
    cache._dataset.to_batches.side_effect = failing_batches
    assert cache.get_embeddings_for_models(["p1"], ["specter"]) == {"specter": {}}
