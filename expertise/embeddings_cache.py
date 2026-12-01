from typing import List, Dict

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

# Parquet decodes a whole row group at a time, and the cache stores list<double>
# (6KB per 768-dim embedding), so the row-group size bounds the memory each
# file read needs. Writers use this many rows per group (~100MB decoded) and
# readers scan in batches of the same size.
CACHE_ROWS_PER_GROUP = 16384


def _embeddings_to_arrays(column):
    """Convert an Arrow list column of embeddings to one float32 numpy array per row.

    Avoids to_pydict()/to_pylist(), which box every value as a Python float
    (~25KB per 768-dim embedding instead of ~3KB). The rows are views into a
    single float32 buffer (callers copy the ones they keep); null rows come
    back as None.
    """
    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if not (pa.types.is_list(array.type) or pa.types.is_large_list(array.type)):
        return [None if emb is None else np.asarray(emb, dtype=np.float32) for emb in array.to_pylist()]
    # flatten() and list_value_length() both respect slicing and skip null
    # rows, so cumulative lengths index straight into the flattened values.
    lengths = pc.list_value_length(array).fill_null(0).to_numpy()
    ends = np.cumsum(lengths)
    starts = ends - lengths
    values = array.flatten().to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    valid = array.is_valid().to_numpy(zero_copy_only=False)
    return [values[s:e] if ok else None for s, e, ok in zip(starts, ends, valid)]


class GlobalEmbeddingsCache:
    """
    Reads embeddings from a Hive-partitioned Parquet store on GCS.

    Expected layout:
        gs://<bucket>/<prefix>/model=<model>/year_month=<YYYY-MM>/job_id=<job_id>/*.parquet

    Schema columns: paper_id (string), embedding (list<float>), embedding_date (timestamp[ms]), model, year_month, job_id
    """

    # Scan settings. Lower read-ahead than pyarrow's default (4 files, 16
    # batches per file) caps how many row groups are decoded at once: files
    # written before CACHE_ROWS_PER_GROUP was used hold a job's embeddings in a
    # single row group of up to ~1M rows (GBs once decoded). This trades some
    # read concurrency on GCS for a much lower memory peak.
    scan_batch_rows = CACHE_ROWS_PER_GROUP
    scan_fragment_readahead = 2
    scan_batch_readahead = 2

    def __init__(self, bucket_name: str, cache_prefix: str = "embeddings-cache"):
        self.bucket_name = bucket_name
        self.cache_prefix = cache_prefix
        self._dataset = None

    def _get_dataset(self):
        if self._dataset is not None:
            return self._dataset
        gcs_path = f"gs://{self.bucket_name}/{self.cache_prefix}"
        self._dataset = ds.dataset(gcs_path, partitioning="hive")
        return self._dataset

    def get_embeddings_for_models(self, paper_ids: List[str], model_names: List[str],
                                    paper_mdates: Dict[str, str] = None) -> Dict[str, Dict[str, List[float]]]:
        """
        Retrieve embeddings for the given paper_ids across multiple models in a
        single dataset scan. If paper_mdates is provided, only return embeddings
        whose cached embedding_date is greater than or equal to the paper's mdate.

        Returns a dict mapping model_name -> {paper_id -> embedding}, where
        each embedding is a float32 numpy array.
        """
        result = {model_name: {} for model_name in model_names}
        if not paper_ids or not model_names:
            return result

        unique_pids = list(set(paper_ids))

        # Stream the scan instead of materializing every matching row at once:
        # the cache stores list<double>, so a whole-table read held all matched
        # embeddings in float64 plus filtered copies. Each batch is reduced to
        # float32 arrays and dropped as soon as it is processed. Batches arrive
        # in dataset order, so the latest-wins dedupe below behaves as before.
        try:
            dataset = self._get_dataset()
            batches = iter(dataset.to_batches(
                columns=["paper_id", "embedding", "model", "embedding_date"],
                filter=(
                    pc.field("model").isin(model_names)
                    & pc.field("paper_id").isin(unique_pids)
                ),
                batch_size=self.scan_batch_rows,
                fragment_readahead=self.scan_fragment_readahead,
                batch_readahead=self.scan_batch_readahead,
            ))
        except Exception:
            return result

        best = {model_name: {} for model_name in model_names}
        while True:
            # A failed read anywhere in the scan means no cache, as before;
            # errors while processing a batch are not swallowed.
            try:
                batch = next(batches)
            except StopIteration:
                break
            except Exception:
                return result
            self._keep_latest(pa.Table.from_batches([batch]), best, paper_mdates)

        for model in model_names:
            result[model] = {pid: emb for pid, (emb, _) in best[model].items()}
        return result

    @staticmethod
    def _keep_latest(table, best, paper_mdates):
        """Fold one scanned batch into `best` (model -> {paper_id -> (embedding, embedding_date)})."""
        if paper_mdates and len(table) > 0:
            mdate_list = [paper_mdates.get(pid.as_py(), None) for pid in table["paper_id"]]
            requested = pa.array(mdate_list, pa.int64())
            ts_col = pc.cast(requested, pa.timestamp('ms'))
            table = table.append_column("requested_mdate", ts_col)
            keep = pc.or_(
                pc.is_null(table["requested_mdate"]),
                pc.or_(
                    pc.is_null(table["embedding_date"]),
                    pc.greater_equal(table["embedding_date"], table["requested_mdate"])
                )
            )
            keep = pc.if_else(pc.is_null(keep), True, keep)
            table = table.filter(keep)

        for model, model_best in best.items():
            model_table = table.filter(pc.equal(table["model"], model))
            if len(model_table) > 0:
                paper_ids = model_table["paper_id"].to_pylist()
                embedding_dates = model_table["embedding_date"].to_pylist()
                embeddings = _embeddings_to_arrays(model_table["embedding"])
                for pid, emb, edate in zip(paper_ids, embeddings, embedding_dates):
                    if pid not in model_best or edate > model_best[pid][1]:
                        # `emb` is a view into this batch's buffer. Keep a copy
                        # (~3KB) so the batch buffer can be freed even when
                        # some of its rows are later replaced by newer
                        # duplicates from other jobs.
                        model_best[pid] = (None if emb is None else emb.copy(), edate)

    def get_embeddings(self, paper_ids: List[str], model_name: str,
                       paper_mdates: Dict[str, str] = None) -> Dict[str, List[float]]:
        """
        Retrieve embeddings for the given paper_ids from the global cache.

        Returns a dict mapping paper_id -> embedding (float32 numpy array).
        """
        result = self.get_embeddings_for_models(paper_ids, [model_name], paper_mdates=paper_mdates)
        return result.get(model_name, {})
