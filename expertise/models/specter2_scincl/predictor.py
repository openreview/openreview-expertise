from tqdm import tqdm
import json
import os

import numpy as np
import torch

EMBEDDING_DIM = 768

# Upper bound, in bytes, on the block of paper-to-paper similarity rows built
# at once while scoring. The full submissions x publications matrix of a large
# job (35k x 500k float32 = 70GB) does not fit in the pipeline machine's RAM,
# so scoring walks the submissions in row chunks that stay under this size.
SCORE_CHUNK_BYTES = 2 * 1024 ** 3


def embedding_to_list(embedding):
    """Return a JSON-serializable form of an embedding.

    Embeddings are held in memory as float32 numpy arrays (~3KB for 768 dims,
    versus ~25KB as a list of Python floats) and only become lists when they
    are written out.
    """
    if isinstance(embedding, np.ndarray):
        return embedding.tolist()
    return embedding


def chunk_rows(row_bytes, budget_bytes):
    """Number of rows of `row_bytes` bytes that fit in `budget_bytes` (at least 1)."""
    return max(1, budget_bytes // max(1, row_bytes))


def chunk_bounds(num_rows, rows):
    """(start, end) of consecutive chunks of at most `rows` rows covering `num_rows`.

    A leftover single row joins the previous chunk instead of becoming its own:
    a one-row matmul takes a different BLAS path (matrix-vector) and rounds
    differently from the full product, which can flip a 4-decimal score.
    """
    bounds = [(start, min(start + rows, num_rows)) for start in range(0, num_rows, rows)]
    if rows > 1 and len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] == 1:
        bounds[-2:] = [(bounds[-2][0], num_rows)]
    return bounds


class Predictor:
    # Subclasses set these: the prefix of their work_dir metadata files and
    # the model name used in log lines.
    metadata_prefix = None
    display_name = None
    # Per-chunk memory budget for scoring.
    score_chunk_bytes = SCORE_CHUNK_BYTES

    def _build_embedding_jsonl(self, paper, embedding):
        data = {
            'paper_id': paper['paper_id'],
            'embedding': embedding.detach().cpu().numpy().tolist()
        }
        return json.dumps(data) + '\n'

    def embed(self, metadata_file, output_path=None):
        with open(metadata_file, 'r') as f:
            paper_data = json.load(f)

        cached = getattr(self, 'cached_embeddings', {})
        embeddings = {}
        remaining = {}
        for paper_id, paper in paper_data.items():
            emb = cached.get(paper_id)
            if emb is not None:
                embeddings[paper_id] = emb
            else:
                remaining[paper_id] = paper
        if cached:
            print(f"Reusing {len(embeddings)} cached embeddings; computing {len(remaining)}.")

        for batch_data in tqdm(self._fetch_batches(remaining, self.batch_size), desc='Embedding', total=int(len(remaining.keys()) / self.batch_size), unit="batches"):
            for item in self._batch_predict(batch_data):
                embeddings[item['paper_id']] = item['embedding']

        # Return the embeddings in metadata order whether they came from the
        # cache or the model. The rows and columns of the score matrices follow
        # this order, and EnsembleModel merges the SPECTER2 and SciNCL matrices
        # position by position, so both models need the same order even when
        # the cache holds a paper for one model but not the other.
        embeddings = {pid: embeddings[pid] for pid in paper_data if pid in embeddings}

        if output_path:
            with open(output_path, 'w') as f:
                for pid, emb in embeddings.items():
                    f.write(json.dumps({'paper_id': pid, 'embedding': embedding_to_list(emb)}) + '\n')
        return embeddings

    def _load_cached_publication_embeddings(self, publications_path=None, cached_publications=None):
        """Load cached embeddings and return (lookup_dict, jsonl_lines).

        Args:
            publications_path: path to the embeddings file whose sidecar
                cached_<basename> will be read from disk (legacy path mode).
            cached_publications: optional dict mapping paper_id -> embedding
                (list of floats) supplied directly in memory.

        Returns:
            lookup: dict mapping paper_id -> embedding (list of floats)
            jsonl_lines: dict mapping paper_id -> original JSON line (str), or
                None when embeddings were supplied in memory.
        """
        if cached_publications is not None:
            return cached_publications, None
        if not publications_path:
            return {}, {}
        publications_path = str(publications_path)
        cache_path = os.path.join(
            os.path.dirname(publications_path),
            f"cached_{os.path.basename(publications_path)}",
        )
        if not os.path.exists(cache_path):
            return {}, {}
        lookup = {}
        jsonl_lines = {}
        with open(cache_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pid = entry.get('paper_id')
                emb = entry.get('embedding')
                if pid and emb is not None:
                    lookup[pid] = emb
                    jsonl_lines[pid] = line + '\n'
        return lookup, jsonl_lines

    def _load_emb_file(self, emb_file, paper_id_to_weight=None):
        items = ((paper['paper_id'], paper['embedding']) for paper in map(json.loads, emb_file))
        return self._stack_embeddings(items, paper_id_to_weight=paper_id_to_weight)

    def _load_emb_dict(self, emb_dict, paper_id_to_weight=None):
        return self._stack_embeddings(emb_dict.items(), paper_id_to_weight=paper_id_to_weight)

    def _stack_embeddings(self, items, paper_id_to_weight=None):
        """Build the L2-normalized [num_papers, 768] float32 embedding matrix.

        `items` yields (paper_id, embedding) pairs; an embedding may be a list
        or a numpy array. Each one is converted to float32 on its own and the
        rows are stacked once, so the whole set never exists as nested Python
        lists. Zero-length embeddings are scored as zero vectors and reported
        in bad_id_set.
        """
        id_list = []
        rows = []
        weight_list = []
        bad_id_set = set()
        zero_row = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for paper_id, paper_emb in items:
            paper_emb_size = len(paper_emb)
            assert paper_emb_size == 0 or paper_emb_size == EMBEDDING_DIM
            if paper_emb_size == 0:
                rows.append(zero_row)
                bad_id_set.add(paper_id)
            else:
                rows.append(np.asarray(paper_emb, dtype=np.float32))
            id_list.append(paper_id)
            if paper_id_to_weight is not None:
                weight_list.append(paper_id_to_weight.get(paper_id, 1.0))
        if rows:
            emb_tensor = torch.from_numpy(np.stack(rows))
        else:
            emb_tensor = torch.empty((0, EMBEDDING_DIM), dtype=torch.float32)
        del rows
        # In place, so the normalized matrix does not need a second full copy.
        emb_tensor.div_(emb_tensor.norm(dim=1, keepdim=True) + 0.000000000001)
        weight_tensor = torch.tensor(weight_list, dtype=torch.float32)
        return emb_tensor, id_list, bad_id_set, weight_tensor

    def all_scores(self, publications_path=None, submissions_path=None, matrix_path=None, p2p_path=None):
        train_paper_id_to_weight = None
        if self.venue_specific_weights:
            metadata_file = os.path.join(self.work_dir, f"{self.metadata_prefix}_reviewer_paper_data.json")
            with open(metadata_file) as f:
                train_paper_id_to_weight = {
                    pid: paper.get('weight', 1.0)
                    for pid, paper in json.load(f).items()
                }

        if self.publication_embeddings:
            paper_emb_train, train_id_list, train_bad_id_set, train_weight_tensor = self._load_emb_dict(self.publication_embeddings, paper_id_to_weight=train_paper_id_to_weight)
        else:
            with open(publications_path) as f_in:
                paper_emb_train, train_id_list, train_bad_id_set, train_weight_tensor = self._load_emb_file(f_in, paper_id_to_weight=train_paper_id_to_weight)

        if self.submission_embeddings:
            paper_emb_test, test_id_list, test_bad_id_set, _ = self._load_emb_dict(self.submission_embeddings)
        else:
            with open(submissions_path) as f_in:
                paper_emb_test, test_id_list, test_bad_id_set, _ = self._load_emb_file(f_in)

        print('Computing all scores...')
        if self.compute_paper_paper:
            self._paper_paper_scores(paper_emb_test, paper_emb_train, test_id_list, train_id_list, p2p_path)
        else:
            self._reviewer_scores(paper_emb_test, paper_emb_train, test_id_list, train_id_list,
                                  train_bad_id_set, train_weight_tensor, p2p_path)

        self.scores_matrix.mul_(10000).round_().div_(10000)
        print(f"Computed preliminary scores for {self.display_name}.", flush=True)

        if matrix_path:
            print(f"Saving {self.display_name} scores matrix to {matrix_path}...", flush=True)
            torch.save({
                'scores': self.scores_matrix,
                'test_ids': self.test_id_list,
                'reviewer_ids': self.reviewer_ids,
            }, matrix_path)

        print(f"Done computing {self.metadata_prefix} scores.", flush=True)
        return self.scores_matrix

    def _paper_paper_scores(self, paper_emb_test, paper_emb_train, test_id_list, train_id_list, p2p_path):
        # Paper-paper similarity: the result *is* the full submissions x
        # publications matrix, so it is built in one piece. Column ids are
        # train paper ids (not reviewer ids).
        # TODO: at very large scale (e.g. 35k x 500k = ~70GB) this tensor
        # won't fit in memory for torch.save; needs chunked save.
        p2p_aff = paper_emb_test @ paper_emb_train.T
        if self.dump_p2p:
            p2p_dict = {}
            self._add_p2p_rows(p2p_dict, p2p_aff, test_id_list, train_id_list)
            self._write_p2p(p2p_dict, p2p_path)
        if self.normalize_scores:
            print("Normalizing scores...")
            self._normalize_(p2p_aff, *torch.aminmax(p2p_aff))
        else:
            print("Skipping normalization of scores...")
        self.scores_matrix = p2p_aff
        self.test_id_list = test_id_list
        self.reviewer_ids = train_id_list

    def _reviewer_scores(self, paper_emb_test, paper_emb_train, test_id_list, train_id_list,
                         train_bad_id_set, train_weight_tensor, p2p_path):
        """Fill self.scores_matrix [num_test, num_reviewers] one chunk of submissions at a time.

        Only a [chunk_rows, num_train] block of paper-to-paper scores exists at
        any moment, instead of the full [num_test, num_train] matrix. Every
        step after the matrix product works row by row (normalization with a
        global min/max, the venue-weight transform, and each reviewer's
        max/mean/quantile over their papers), so the result matches computing
        the whole matrix at once.
        """
        columns = self._reviewer_columns(train_id_list, train_bad_id_set, train_weight_tensor)
        num_test = paper_emb_test.shape[0]
        num_train = paper_emb_train.shape[0]
        rows = chunk_rows(num_train * paper_emb_train.element_size(), self.score_chunk_bytes)
        bounds = chunk_bounds(num_test, rows)
        print(f"Scoring {num_test} submissions x {num_train} publications in {len(bounds)} chunk(s) of up to {max((end - start for start, end in bounds), default=0)} submissions", flush=True)

        def p2p_chunk(start, end):
            return self._p2p_chunk(paper_emb_test, paper_emb_train, start, end - start)

        min_val = max_val = None
        reuse = None
        if self.normalize_scores:
            # Min-max normalization uses the extremes of the whole matrix, so
            # find them in a first pass over the same chunks.
            print("Normalizing scores...")
            for start, end in bounds:
                chunk = p2p_chunk(start, end)
                if chunk.numel():
                    chunk_min, chunk_max = torch.aminmax(chunk)
                    min_val = chunk_min if min_val is None else torch.minimum(min_val, chunk_min)
                    max_val = chunk_max if max_val is None else torch.maximum(max_val, chunk_max)
                if len(bounds) == 1:
                    reuse = chunk  # single chunk: no need to compute it twice
                # Free each block before the next one is allocated, so only one
                # similarity block exists at a time.
                del chunk
        else:
            print("Skipping normalization of scores...")

        print(f"Computing {self.metadata_prefix} per-reviewer scores...", flush=True)
        groups = self._group_by_paper_count(columns)
        scores = torch.empty((num_test, len(columns)), dtype=paper_emb_train.dtype)
        p2p_dict = {} if self.dump_p2p else None
        for start, end in bounds:
            if reuse is not None:
                chunk, reuse = reuse, None
            else:
                chunk = p2p_chunk(start, end)
            if p2p_dict is not None:
                self._add_p2p_rows(p2p_dict, chunk, test_id_list[start:end], train_id_list)
            if min_val is not None:
                self._normalize_(chunk, min_val, max_val)
            for cols, paper_idx, log_weights in groups:
                # Score a whole group of reviewers at once: gather their papers
                # into a [rows, reviewers, papers] block and reduce over papers.
                # Sub-batch the reviewers so the block stays within a quarter
                # of the chunk budget; it is reduced right away, so smaller
                # blocks cost little time and keep it well below the chunk.
                per_reviewer = chunk.shape[0] * paper_idx.shape[1] * chunk.element_size()
                step = chunk_rows(per_reviewer, self.score_chunk_bytes // 4)
                for g in range(0, len(cols), step):
                    paper_aff = chunk[:, paper_idx[g:g + step]]  # advanced indexing: a copy
                    if log_weights is not None:
                        # Logit-space transformation preserves bounds and probability mass.
                        # In place on the gathered copy, so no extra blocks are allocated.
                        paper_aff.logit_(eps=1e-8).add_(log_weights[g:g + step]).sigmoid_()
                    scores[start:end, cols[g:g + step]] = self._reduce(paper_aff)
                    del paper_aff
            del chunk
        if p2p_dict is not None:
            self._write_p2p(p2p_dict, p2p_path)

        self.scores_matrix = scores
        self.test_id_list = test_id_list
        self.reviewer_ids = [reviewer_id for reviewer_id, _, _ in columns]

    @staticmethod
    def _p2p_chunk(paper_emb_test, paper_emb_train, start, rows):
        """Similarity block of submissions [start, start + rows) against every publication."""
        return paper_emb_test[start:start + rows] @ paper_emb_train.T

    def _reviewer_columns(self, train_id_list, train_bad_id_set, train_weight_tensor):
        """List of (reviewer_id, publication column indices, log-weights or None) per scored reviewer."""
        paper_id2train_idx = {paper_id: idx for idx, paper_id in enumerate(train_id_list)}
        epsilon = 1e-8  # Numerical stability
        columns = []
        for reviewer_id, train_note_id_list in self.pub_author_ids_to_note_id.items():
            train_paper_idx = [
                paper_id2train_idx[paper_id]
                for paper_id in train_note_id_list
                if paper_id not in train_bad_id_set
            ]
            if not train_paper_idx:
                # No publications, or every publication had a bad embedding
                # (length 0, added to train_bad_id_set when loading). An empty
                # column index gives a [num_test, 0] slice, which would crash
                # max / torch.quantile and produce NaNs from mean. Skip the
                # reviewer: they won't appear in self.reviewer_ids.
                continue
            paper_idx = torch.tensor(train_paper_idx, dtype=torch.long)
            log_weights = None
            if self.venue_specific_weights:
                train_weight_j = train_weight_tensor[paper_idx]
                log_weights = torch.log(torch.clamp(train_weight_j, min=epsilon))
            columns.append((reviewer_id, paper_idx, log_weights))
        return columns

    @staticmethod
    def _group_by_paper_count(columns):
        """Group reviewer columns by number of publications.

        Returns (output column indices [n], paper indices [n, k], log-weights
        [n, k] or None) per group, so each group is scored with one batched
        gather and reduction instead of one small operation per reviewer.
        """
        by_count = {}
        for col, (_, paper_idx, _) in enumerate(columns):
            by_count.setdefault(len(paper_idx), []).append(col)
        groups = []
        for cols in by_count.values():
            paper_idx = torch.stack([columns[c][1] for c in cols])
            log_weights = None
            if columns[cols[0]][2] is not None:
                log_weights = torch.stack([columns[c][2] for c in cols])
            groups.append((torch.tensor(cols, dtype=torch.long), paper_idx, log_weights))
        return groups

    def _reduce(self, paper_aff):
        """Collapse scores over a reviewer's papers (the last dim) to one score each."""
        if self.percentile_select is not None:
            # q=1.0 (percentile_select=100) -> max score
            # q=0.5 (percentile_select=50) -> median score
            # q=0.0 (percentile_select=0) -> min score
            q = max(0.0, min(1.0, self.percentile_select / 100.0))
            return torch.quantile(paper_aff, q, dim=-1, interpolation='linear')
        if self.average_score:
            return paper_aff.mean(dim=-1)
        return paper_aff.amax(dim=-1)

    @staticmethod
    def _normalize_(p2p, min_val, max_val):
        """Min-max normalize in place, so no second full-size tensor is allocated."""
        if max_val - min_val == 0:
            p2p.clamp_(0.0, 1.0)
        else:
            p2p.sub_(min_val).div_(max_val - min_val)

    @staticmethod
    def _add_p2p_rows(p2p_dict, p2p_rows, test_ids, train_id_list):
        for test_id, row in zip(test_ids, p2p_rows.tolist()):
            p2p_dict[test_id] = dict(zip(train_id_list, row))

    @staticmethod
    def _write_p2p(p2p_dict, p2p_path):
        print('Dumping paper-to-paper scores...', flush=True)
        with open(p2p_path, 'w') as f:
            json.dump(p2p_dict, f, indent=4)
