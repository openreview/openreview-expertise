from unittest.mock import patch, MagicMock
from pathlib import Path
from types import SimpleNamespace

import numpy
import openreview
import json
import pytest
import numpy as np
import torch
import math
import os
from expertise.dataset import ArchivesDataset, SubmissionsDataset
from expertise.models import specter2_scincl
from expertise.models.specter2_scincl.predictor import SCORE_CHUNK_BYTES
import redisai
from expertise.utils.utils import generate_sparse_scores_from_matrix


def _matrix_to_rows_and_csv(model, csv_path=None):
    """Test adapter: flatten the new matrix-based model output into the
    legacy [(test_id, reviewer_id, score), ...] tuple list, and optionally
    write the equivalent CSV file. Used by tests that previously consumed
    the per-row CSV/preliminary_scores produced by all_scores().
    Scores are rounded to 4 decimals at the row boundary — fp32 storage in
    the matrix preserves at most ~7 significant digits, so the per-cell
    Python round matches what the legacy code emitted in the CSV.
    """
    rows = []
    if model.scores_matrix is None:
        return rows
    scores = model.scores_matrix.tolist()
    for i, test_id in enumerate(model.test_id_list):
        for j, reviewer_id in enumerate(model.reviewer_ids):
            rows.append((test_id, reviewer_id, round(scores[i][j], 4)))
    if csv_path is not None:
        with open(csv_path, 'w') as f:
            for test_id, reviewer_id, score in rows:
                f.write(f'{test_id},{reviewer_id},{score}\n')
    return rows


def compute_score_statistics(scores, label=""):
    """Compute histogram-like statistics for affinity scores."""
    score_values = [float(row[2]) for row in scores]
    stats = {
        'count': len(score_values),
        'mean': np.mean(score_values),
        'std': np.std(score_values),
        'min': np.min(score_values),
        'max': np.max(score_values),
        'median': np.median(score_values),
        'q25': np.percentile(score_values, 25),
        'q75': np.percentile(score_values, 75),
    }
    
    # Histogram bins
    hist, bin_edges = np.histogram(score_values, bins=10)
    
    print(f"\n=== Score Statistics {label} ===")
    print(f"Count: {stats['count']}")
    print(f"Mean: {stats['mean']:.4f}")
    print(f"Std: {stats['std']:.4f}")
    print(f"Min: {stats['min']:.4f}")
    print(f"Max: {stats['max']:.4f}")
    print(f"Median: {stats['median']:.4f}")
    print(f"Q25: {stats['q25']:.4f}")
    print(f"Q75: {stats['q75']:.4f}")
    print("\nHistogram:")
    for i in range(len(hist)):
        print(f"  [{bin_edges[i]:.3f}, {bin_edges[i+1]:.3f}): {hist[i]} ({hist[i]/len(score_values)*100:.1f}%)")
    
    return stats

def assert_scores_have_max_4_decimals(csv_path):
    """Scores rounded to 4 decimals is a contract — CSVs exposed to the API
    should never expose more precision than the model actually provides."""
    violations = []
    with open(csv_path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) < 3:
                continue
            score_str = parts[-1]
            try:
                float(score_str)
            except ValueError:
                continue
            if '.' in score_str:
                decimals = len(score_str.split('.')[1])
                if decimals > 4:
                    violations.append(f"{csv_path}:{line_num}: score={score_str} has {decimals} decimals")
    assert not violations, "Scores with more than 4 decimal places found:\n" + "\n".join(violations)


@pytest.fixture
def create_specncl():
    def simple_specncl(config):
        archives_dataset = ArchivesDataset(archives_path=Path('tests/data/archives'))
        submissions_dataset = SubmissionsDataset(submissions_path=Path('tests/data/submissions'))

        ens_predictor = specter2_scincl.EnsembleModel(
            specter_dir=config['model_params'].get('specter_dir', "../expertise-utils/specter/"),
            work_dir=config['model_params'].get('work_dir', "./"),
            average_score=config['model_params'].get('average_score', False),
            max_score=config['model_params'].get('max_score', True),
            specter_batch_size=config['model_params'].get('specter_batch_size', 16),
            use_cuda=config['model_params'].get('use_cuda', False),
            sparse_value=config['model_params'].get('sparse_value'),
            use_redis=config['model_params'].get('use_redis', False),
            normalize_scores=config['model_params'].get('normalize_scores', True),
        )

        ens_predictor.set_archives_dataset(archives_dataset)
        ens_predictor.set_submissions_dataset(submissions_dataset)
        return ens_predictor
    return simple_specncl


def test_specncl_scores(tmp_path, create_specncl):
    config = {
        'name': 'test_specncl',
        'model_params': {
            'use_title': True,
            'use_abstract': True,
            'use_cuda': False,
            'batch_size': 1,
            'average_score': True,
            'max_score': False,
            'work_dir': tmp_path
        }
    }

    specnclModel = create_specncl(config)

    publications_path = tmp_path / 'publications'
    publications_path.mkdir()
    submissions_path = tmp_path / 'submissions'
    submissions_path.mkdir()
    specnclModel.specter_predictor.publication_embeddings = specnclModel.specter_predictor.embed(
        os.path.join(specnclModel.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec_specter.jsonl')
    )
    specnclModel.scincl_predictor.publication_embeddings = specnclModel.scincl_predictor.embed(
        os.path.join(specnclModel.scincl_predictor.work_dir, "scincl_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec_scincl.jsonl')
    )
    specnclModel.specter_predictor.submission_embeddings = specnclModel.specter_predictor.embed(
        os.path.join(specnclModel.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec_specter.jsonl')
    )
    specnclModel.scincl_predictor.submission_embeddings = specnclModel.scincl_predictor.embed(
        os.path.join(specnclModel.scincl_predictor.work_dir, "scincl_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec_scincl.jsonl')
    )

    scores_path = tmp_path / 'scores'
    scores_path.mkdir()
    specnclModel.all_scores(
        specter_publications_path=publications_path.joinpath('pub2vec_specter.jsonl'),
        scincl_publications_path=publications_path.joinpath('pub2vec_scincl.jsonl'),
        specter_submissions_path=submissions_path.joinpath('sub2vec_specter.jsonl'),
        scincl_submissions_path=submissions_path.joinpath('sub2vec_scincl.jsonl'),
        matrix_path=scores_path.joinpath(config['name'] + '.pt')
    )

    csv_path = scores_path.joinpath(config['name'] + '.csv')
    _matrix_to_rows_and_csv(specnclModel, csv_path=csv_path)
    assert_scores_have_max_4_decimals(csv_path)


def test_sparse_scores(tmp_path, create_specncl):
    config = {
        'name': 'test_specncl',
        'model_params': {
            'use_title': True,
            'use_abstract': True,
            'use_cuda': False,
            'batch_size': 1,
            'average_score': True,
            'max_score': False,
            'sparse_value': 1,
            'work_dir': tmp_path
        }
    }

    specnclModel = create_specncl(config)

    publications_path = tmp_path / 'publications'
    publications_path.mkdir()
    submissions_path = tmp_path / 'submissions'
    submissions_path.mkdir()
    specnclModel.specter_predictor.publication_embeddings = specnclModel.specter_predictor.embed(
        os.path.join(specnclModel.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec_specter.jsonl')
    )
    specnclModel.scincl_predictor.publication_embeddings = specnclModel.scincl_predictor.embed(
        os.path.join(specnclModel.scincl_predictor.work_dir, "scincl_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec_scincl.jsonl')
    )
    specnclModel.specter_predictor.submission_embeddings = specnclModel.specter_predictor.embed(
        os.path.join(specnclModel.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec_specter.jsonl')
    )
    specnclModel.scincl_predictor.submission_embeddings = specnclModel.scincl_predictor.embed(
        os.path.join(specnclModel.scincl_predictor.work_dir, "scincl_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec_scincl.jsonl')
    )

    scores_path = tmp_path / 'scores'
    scores_path.mkdir()
    specnclModel.all_scores(
        specter_publications_path=publications_path.joinpath('pub2vec_specter.jsonl'),
        scincl_publications_path=publications_path.joinpath('pub2vec_scincl.jsonl'),
        specter_submissions_path=submissions_path.joinpath('sub2vec_specter.jsonl'),
        scincl_submissions_path=submissions_path.joinpath('sub2vec_scincl.jsonl'),
        matrix_path=scores_path.joinpath(config['name'] + '.pt')
    )

    full_csv = scores_path.joinpath(config['name'] + '.csv')
    full_scores_snapshot = _matrix_to_rows_and_csv(specnclModel, csv_path=full_csv)

    sparse_csv = scores_path.joinpath(config['name'] + '_sparse.csv')

    if config['model_params'].get('sparse_value'):
        generate_sparse_scores_from_matrix(
            specnclModel.scores_matrix,
            specnclModel.test_id_list,
            specnclModel.reviewer_ids,
            config['model_params']['sparse_value'],
            sparse_csv,
        )

    assert_scores_have_max_4_decimals(full_csv)
    assert_scores_have_max_4_decimals(sparse_csv)

    # Read sparse CSV back into rows for assertions.
    sparse_rows = []
    with open(sparse_csv) as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                sparse_rows.append((parts[0], parts[1], float(parts[2])))

    assert len(sparse_rows) == 8
    for submission_id, profile_id, score in sparse_rows:
        assert len(submission_id) >= 1
        assert len(profile_id) >= 1
        assert profile_id.startswith('~')
        assert score >= 0 and score <= 1

    # End-to-end ordering check on the sparse CSV: for each reviewer, the
    # papers selected for that reviewer (sorted by score desc) must match
    # the top-`sparse_value` papers for that reviewer from the full scores;
    # for each submission, vice versa. Runs whichever sparsifier the
    # pipeline calls (current generate_sparse_scores or a future
    # matrix/topk-based replacement), so it catches regressions
    # independently of the implementation.
    from collections import defaultdict
    sparse_value = config['model_params']['sparse_value']

    full_papers_by_reviewer = defaultdict(list)
    full_reviewers_by_paper = defaultdict(list)
    for sub, rev, score in full_scores_snapshot:
        full_papers_by_reviewer[rev].append((float(score), sub))
        full_reviewers_by_paper[sub].append((float(score), rev))

    sparse_papers_by_reviewer = defaultdict(list)
    sparse_reviewers_by_paper = defaultdict(list)
    with open(scores_path.joinpath(config['name'] + '_sparse.csv')) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s, r, sc = line.split(',')
            sparse_papers_by_reviewer[r].append((float(sc), s))
            sparse_reviewers_by_paper[s].append((float(sc), r))

    for rev, scored_subs in full_papers_by_reviewer.items():
        expected_top = [sub for _, sub in sorted(scored_subs, reverse=True)[:sparse_value]]
        actual_for_rev = sorted(sparse_papers_by_reviewer[rev], reverse=True)
        actual_top = [sub for _, sub in actual_for_rev[:sparse_value]]
        assert actual_top == expected_top, (
            f"Reviewer {rev}: top-{sparse_value} papers in sparse CSV "
            f"(by score desc) don't match top-{sparse_value} from full scores.\n"
            f"  expected: {expected_top}\n"
            f"  actual:   {actual_top}"
        )

    for sub, scored_revs in full_reviewers_by_paper.items():
        expected_top = [rev for _, rev in sorted(scored_revs, reverse=True)[:sparse_value]]
        actual_for_sub = sorted(sparse_reviewers_by_paper[sub], reverse=True)
        actual_top = [rev for _, rev in actual_for_sub[:sparse_value]]
        assert actual_top == expected_top, (
            f"Submission {sub}: top-{sparse_value} reviewers in sparse CSV "
            f"(by score desc) don't match top-{sparse_value} from full scores.\n"
            f"  expected: {expected_top}\n"
            f"  actual:   {actual_top}"
        )

def test_normalization(tmp_path, create_specncl):
    # Test unnormalized scores
    unnorm_path = tmp_path / '-unnorm'
    config = {
        'name': 'test_specncl_unnormalized',
        'model_params': {
            'use_title': True,
            'use_abstract': True,
            'use_cuda': False,
            'batch_size': 1,
            'average_score': True,
            'max_score': False,
            'sparse_value': 1,
            'work_dir': unnorm_path,
            'normalize_scores': False
        }
    }

    specnclModel = create_specncl(config)

    publications_path = unnorm_path / 'publications'
    publications_path.mkdir()
    submissions_path = unnorm_path / 'submissions'
    submissions_path.mkdir()
    specnclModel.specter_predictor.publication_embeddings = specnclModel.specter_predictor.embed(
        os.path.join(specnclModel.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec_specter.jsonl')
    )
    specnclModel.scincl_predictor.publication_embeddings = specnclModel.scincl_predictor.embed(
        os.path.join(specnclModel.scincl_predictor.work_dir, "scincl_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec_scincl.jsonl')
    )
    specnclModel.specter_predictor.submission_embeddings = specnclModel.specter_predictor.embed(
        os.path.join(specnclModel.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec_specter.jsonl')
    )
    specnclModel.scincl_predictor.submission_embeddings = specnclModel.scincl_predictor.embed(
        os.path.join(specnclModel.scincl_predictor.work_dir, "scincl_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec_scincl.jsonl')
    )

    scores_path = unnorm_path / 'scores'
    scores_path.mkdir()
    specnclModel.all_scores(
        specter_publications_path=publications_path.joinpath('pub2vec_specter.jsonl'),
        scincl_publications_path=publications_path.joinpath('pub2vec_scincl.jsonl'),
        specter_submissions_path=submissions_path.joinpath('sub2vec_specter.jsonl'),
        scincl_submissions_path=submissions_path.joinpath('sub2vec_scincl.jsonl'),
        matrix_path=scores_path.joinpath(config['name'] + '.pt')
    )
    all_scores = _matrix_to_rows_and_csv(specnclModel)

    for row in all_scores:
        submission_id, profile_id, score = row[0], row[1], float(row[2])
        assert len(submission_id) >= 1
        assert len(profile_id) >= 1
        assert profile_id.startswith('~')
        assert score >= 0 and score <= 1

    # Compute statistics for unnormalized scores
    unnorm_stats = compute_score_statistics(all_scores, "(Unnormalized)")
    
    # Test normalization
    norm_path = tmp_path / '-norm'
    config = {
        'name': 'test_specncl_normalized',
        'model_params': {
            'use_title': True,
            'use_abstract': True,
            'use_cuda': False,
            'batch_size': 1,
            'average_score': True,
            'max_score': False,
            'sparse_value': 1,
            'work_dir': norm_path
        }
    }

    specnclModel = create_specncl(config)

    publications_path = norm_path / 'publications'
    publications_path.mkdir()
    submissions_path = norm_path / 'submissions'
    submissions_path.mkdir()
    specnclModel.specter_predictor.publication_embeddings = specnclModel.specter_predictor.embed(
        os.path.join(specnclModel.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec_specter.jsonl')
    )
    specnclModel.scincl_predictor.publication_embeddings = specnclModel.scincl_predictor.embed(
        os.path.join(specnclModel.scincl_predictor.work_dir, "scincl_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec_scincl.jsonl')
    )
    specnclModel.specter_predictor.submission_embeddings = specnclModel.specter_predictor.embed(
        os.path.join(specnclModel.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec_specter.jsonl')
    )
    specnclModel.scincl_predictor.submission_embeddings = specnclModel.scincl_predictor.embed(
        os.path.join(specnclModel.scincl_predictor.work_dir, "scincl_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec_scincl.jsonl')
    )

    scores_path = norm_path / 'scores'
    scores_path.mkdir()
    specnclModel.all_scores(
        specter_publications_path=publications_path.joinpath('pub2vec_specter.jsonl'),
        scincl_publications_path=publications_path.joinpath('pub2vec_scincl.jsonl'),
        specter_submissions_path=submissions_path.joinpath('sub2vec_specter.jsonl'),
        scincl_submissions_path=submissions_path.joinpath('sub2vec_scincl.jsonl'),
        matrix_path=scores_path.joinpath(config['name'] + '.pt')
    )
    all_scores = _matrix_to_rows_and_csv(specnclModel)

    for row in all_scores:
        submission_id, profile_id, score = row[0], row[1], float(row[2])
        assert len(submission_id) >= 1
        assert len(profile_id) >= 1
        assert profile_id.startswith('~')
        assert score >= 0 and score <= 1
    # Compute statistics for normalized scores
    norm_stats = compute_score_statistics(all_scores, "(Normalized)")

    # Unnormalized mean tends to be around 0.8
    # Normalization by definition should be closer to 0.5
    assert norm_stats['mean'] < unnorm_stats['mean']

    ## Perform epsilon neighborhood check
    epsilon = 0.05  # Define a small epsilon value for neighborhood check
    assert abs(norm_stats['mean'] - 0.5) < epsilon, f"Normalized mean {norm_stats['mean']} is not within epsilon neighborhood of 0.5"
    assert abs(unnorm_stats['mean'] - 0.8) < epsilon, f"Unnormalized mean {unnorm_stats['mean']} is not within epsilon neighborhood of 0.8"

    # Unnormalized std should be smaller than normalized std
    ## Unnormalized scores tend to be more concentrated and higher
    assert unnorm_stats['std'] < norm_stats['std'], f"Unnormalized std {unnorm_stats['std']} should be less than normalized std {norm_stats['std']}"


def _find_embedding_with_self_dot_above_1(dim=768, seed=0):
    """
    Find a raw float32 embedding whose self-dot-product exceeds 1.0 after the
    normalization used inside load_emb_file:
        normed = emb / (emb.norm(dim=1, keepdim=True) + 1e-12)
        score  = dot(normed, normed)   # can be > 1.0 in float32
    Returns the raw (pre-normalization) embedding as a Python list and the
    expected self-dot value.
    """
    torch.manual_seed(seed)
    for _ in range(100_000):
        emb = torch.randn(1, dim)
        normed = emb / (emb.norm(dim=1, keepdim=True) + 1e-12)
        dot = torch.sum(normed[0] * normed[0]).item()
        if dot > 1.0:
            return emb[0].tolist(), dot
    raise RuntimeError(
        "Could not find an embedding that produces a self-dot > 1.0. "
        "This is unexpected given ~23% empirical hit rate."
    )


def test_self_similarity_score_within_bounds(tmp_path):
    """
    Reproduce issue #296: scoring a paper against itself produces a value
    slightly above 1.0 (e.g. 1.000000298023224) when normalize_scores=False.

    Root cause: load_emb_file in specter.py normalizes embeddings as
        normed = emb / (emb.norm(dim=1, keepdim=True) + 1e-12)
    Due to float32 accumulation errors, the dot product of a near-unit vector
    with itself can marginally exceed 1.0. This violates the [0, 1] range
    expected for all affinity scores.

    A crafted raw embedding is injected directly into the jsonl files so the
    self-dot > 1.0 condition is triggered deterministically without running
    the neural model. normalize_scores=False is used so the raw dot product
    is returned unchanged, directly exposing the bug.
    """
    raw_embedding, expected_raw_dot = _find_embedding_with_self_dot_above_1()
    assert expected_raw_dot > 1.0, (
        f"Precondition: expected raw self-dot > 1.0, got {expected_raw_dot}"
    )

    paper_id = "SelfSim01"

    # Only one reviewer/one submission so every score is a self-similarity
    # score, avoiding legitimate negative cosine values between unrelated
    # embeddings from confusing the assertion.
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    archive_entry = {
        "id": paper_id,
        "content": {"title": "Self-Similarity Paper", "abstract": "Abstract A."}
    }
    (archive_dir / "~Self_Author1.jsonl").write_text(json.dumps(archive_entry) + "\n")

    submissions_dir = tmp_path / "submissions"
    submissions_dir.mkdir()
    submission_entry = {
        "id": paper_id,
        "content": {"title": "Self-Similarity Paper", "abstract": "Abstract A."}
    }
    (submissions_dir / f"{paper_id}.jsonl").write_text(json.dumps(submission_entry) + "\n")

    archives_dataset = ArchivesDataset(archives_path=archive_dir)
    submissions_dataset = SubmissionsDataset(submissions_path=submissions_dir)

    # normalize_scores=False so the raw dot product is returned directly,
    # making the > 1.0 bug visible without any min-max mapping.
    model = specter2_scincl.EnsembleModel(
        specter_dir="../expertise-utils/specter/",
        work_dir=str(tmp_path),
        average_score=True,
        max_score=False,
        use_cuda=False,
        normalize_scores=False,
        use_redis=False,
    )
    model.set_archives_dataset(archives_dataset)
    model.set_submissions_dataset(submissions_dataset)

    pub_dir = tmp_path / "publications"
    pub_dir.mkdir()
    sub_dir = tmp_path / "sub_embeddings"
    sub_dir.mkdir()

    specter_pub_path = pub_dir / "pub2vec_specter.jsonl"
    scincl_pub_path  = pub_dir / "pub2vec_scincl.jsonl"
    specter_sub_path = sub_dir / "sub2vec_specter.jsonl"
    scincl_sub_path  = sub_dir / "sub2vec_scincl.jsonl"

    # Inject the same crafted embedding on both the reviewer (pub) and
    # submission (sub) side so the model scores the paper against itself.
    emb_line = json.dumps({"paper_id": paper_id, "embedding": raw_embedding}) + "\n"
    for path in (specter_pub_path, scincl_pub_path, specter_sub_path, scincl_sub_path):
        path.write_text(emb_line)

    scores_dir = tmp_path / "scores"
    scores_dir.mkdir()

    model.all_scores(
        specter_publications_path=specter_pub_path,
        scincl_publications_path=scincl_pub_path,
        specter_submissions_path=specter_sub_path,
        scincl_submissions_path=scincl_sub_path,
        matrix_path=scores_dir / "test_self_similarity.pt",
    )
    all_scores = _matrix_to_rows_and_csv(model)

    assert len(all_scores) > 0, "No scores were produced — check dataset setup."

    self_scores = [
        (sid, rid, score)
        for sid, rid, score in all_scores
        if sid == paper_id and rid == "~Self_Author1"
    ]
    assert len(self_scores) == 1, (
        f"Expected exactly one self-similarity score entry, got: {self_scores}"
    )

    _, _, self_score = self_scores[0]

    print(f"\nExpected raw self-dot (post load_emb_file normalization): {expected_raw_dot!r}")
    print(f"Final self-similarity score:                                {self_score!r}")

    # Core assertion for issue #296.
    # With normalize_scores=False the raw dot product of a paper with itself
    # must be clamped to [0, 1]. Due to float32 imprecision in
    # 'emb / (norm + epsilon)', the self-dot can marginally exceed 1.0
    # (e.g. 1.0000001192092896). The fix is to clamp scores before returning.
    assert 0.0 <= self_score <= 1.0, (
        f"Self-similarity score {self_score} is outside [0, 1]. "
        f"This reproduces issue #296: float32 imprecision in "
        f"'emb / (norm + epsilon)' normalization causes the self-dot "
        f"product to marginally exceed 1.0 (observed = {expected_raw_dot}). "
        f"Fix: clamp scores to [0, 1] before returning from all_scores()."
    )


def test_cached_embeddings_produce_identical_results(tmp_path):
    """
    Verify that embeddings loaded from cache produce byte-for-byte identical
    output compared to fresh embeddings. This prevents precision loss from
    JSON round-tripping (see PR #367 discussion).
    """
    # Setup test data
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    archive_entries = [
        {"id": "Paper1", "content": {"title": "Test Paper One", "abstract": "Abstract one."}},
        {"id": "Paper2", "content": {"title": "Test Paper Two", "abstract": "Abstract two."}},
    ]
    (archive_dir / "~Author1.jsonl").write_text(
        "\n".join(json.dumps(e) for e in archive_entries) + "\n"
    )

    submissions_dir = tmp_path / "submissions"
    submissions_dir.mkdir()
    submission_entries = [
        {"id": "Sub1", "content": {"title": "Submission One", "abstract": "Submission abstract one."}},
    ]
    (submissions_dir / "Sub1.jsonl").write_text(json.dumps(submission_entries[0]) + "\n")

    archives_dataset = ArchivesDataset(archives_path=archive_dir)
    submissions_dataset = SubmissionsDataset(submissions_path=submissions_dir)

    work_dir_fresh = tmp_path / "fresh"
    work_dir_cached = tmp_path / "cached"
    work_dir_fresh.mkdir()
    work_dir_cached.mkdir()

    # First run: generate fresh embeddings
    model_fresh = specter2_scincl.EnsembleModel(
        specter_dir="../expertise-utils/specter/",
        work_dir=str(work_dir_fresh),
        average_score=True,
        max_score=False,
        use_cuda=False,
        normalize_scores=False,  # Disable normalization to avoid min-max effects
        use_redis=False,
    )
    model_fresh.set_archives_dataset(archives_dataset)
    model_fresh.set_submissions_dataset(submissions_dataset)

    fresh_pub_path = work_dir_fresh / "pub2vec_specter.jsonl"
    fresh_sub_path = work_dir_fresh / "sub2vec_specter.jsonl"
    fresh_pub_path.parent.mkdir(exist_ok=True)
    fresh_sub_path.parent.mkdir(exist_ok=True)

    model_fresh.specter_predictor.publication_embeddings = model_fresh.specter_predictor.embed(
        os.path.join(model_fresh.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        fresh_pub_path
    )
    model_fresh.specter_predictor.submission_embeddings = model_fresh.specter_predictor.embed(
        os.path.join(model_fresh.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        fresh_sub_path
    )

    # Copy fresh embeddings to create "cached" version
    cached_pub_path = work_dir_cached / "cached_pub2vec_specter.jsonl"
    cached_pub_path.parent.mkdir(exist_ok=True)
    cached_pub_path.write_text(fresh_pub_path.read_text())

    # Second run: use cached embeddings
    model_cached = specter2_scincl.EnsembleModel(
        specter_dir="../expertise-utils/specter/",
        work_dir=str(work_dir_cached),
        average_score=True,
        max_score=False,
        use_cuda=False,
        normalize_scores=False,
        use_redis=False,
    )
    model_cached.set_archives_dataset(archives_dataset)
    model_cached.set_submissions_dataset(submissions_dataset)

    # Create the cached file in the right location for the predictor to find it
    # The cached file should be at: <dir>/cached_<basename> next to <dir>/<basename>
    output_pub_path = work_dir_cached / "pub2vec_specter.jsonl"
    output_sub_path = work_dir_cached / "sub2vec_specter.jsonl"

    # Run embed_publications - it should use the cached embeddings
    model_cached.specter_predictor.publication_embeddings = model_cached.specter_predictor.embed(
        os.path.join(model_cached.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        output_pub_path
    )
    model_cached.specter_predictor.submission_embeddings = model_cached.specter_predictor.embed(
        os.path.join(model_cached.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        output_sub_path
    )

    # Compare the output files byte-for-byte
    fresh_content = fresh_pub_path.read_text()
    cached_content = output_pub_path.read_text()

    assert fresh_content == cached_content, (
        f"Cached embeddings produced different output than fresh embeddings.\n"
        f"Fresh ({len(fresh_content)} chars): {fresh_content[:200]}...\n"
        f"Cached ({len(cached_content)} chars): {cached_content[:200]}..."
    )


def test_venue_specific_weights_with_weightless_cache(tmp_path):
    """Regression test: when venue_specific_weights is on and the publications
    file (e.g. reused from a prior cached job) has no 'weight' field per line,
    all_scores must still succeed by reading weights from the metadata file
    rather than the embedding line. Previously this raised KeyError: 'weight'."""
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    archive_entries = [
        {"id": "Paper1", "content": {"title": "Test Paper One", "abstract": "Abstract one.", "weight": 1.4}},
        {"id": "Paper2", "content": {"title": "Test Paper Two", "abstract": "Abstract two.", "weight": 1.0}},
    ]
    (archive_dir / "~Author1.jsonl").write_text(
        "\n".join(json.dumps(e) for e in archive_entries) + "\n"
    )

    submissions_dir = tmp_path / "submissions"
    submissions_dir.mkdir()
    submission_entry = {"id": "Sub1", "content": {"title": "Submission One", "abstract": "Submission abstract one."}}
    (submissions_dir / "Sub1.jsonl").write_text(json.dumps(submission_entry) + "\n")

    archives_dataset = ArchivesDataset(archives_path=archive_dir)
    submissions_dataset = SubmissionsDataset(submissions_path=submissions_dir)

    work_dir = tmp_path / "work"
    work_dir.mkdir()

    model = specter2_scincl.EnsembleModel(
        specter_dir="../expertise-utils/specter/",
        work_dir=str(work_dir),
        average_score=True,
        max_score=False,
        use_cuda=False,
        normalize_scores=False,
        use_redis=False,
        venue_specific_weights=True,
    )
    model.set_archives_dataset(archives_dataset)
    model.set_submissions_dataset(submissions_dataset)

    specter_pub_path = work_dir / "pub2vec_specter.jsonl"
    scincl_pub_path = work_dir / "pub2vec_scincl.jsonl"
    specter_sub_path = work_dir / "sub2vec_specter.jsonl"
    scincl_sub_path = work_dir / "sub2vec_scincl.jsonl"

    # Embed once to get real embeddings, then strip the embedding lines into
    # weightless cached_pub2vec_*.jsonl files to simulate cache from a prior
    # job that ran without venue_specific_weights.
    model.specter_predictor.publication_embeddings = model.specter_predictor.embed(
        os.path.join(model.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        specter_pub_path
    )
    model.scincl_predictor.publication_embeddings = model.scincl_predictor.embed(
        os.path.join(model.scincl_predictor.work_dir, "scincl_reviewer_paper_data.json"),
        scincl_pub_path
    )

    def strip_weight_into_cache(src, dst):
        with open(src) as f_in, open(dst, "w") as f_out:
            for line in f_in:
                entry = json.loads(line)
                entry.pop("weight", None)
                f_out.write(json.dumps(entry) + "\n")

    specter_cache = work_dir / "cached_pub2vec_specter.jsonl"
    scincl_cache = work_dir / "cached_pub2vec_scincl.jsonl"
    strip_weight_into_cache(specter_pub_path, specter_cache)
    strip_weight_into_cache(scincl_pub_path, scincl_cache)
    specter_pub_path.unlink()
    scincl_pub_path.unlink()

    def _load_jsonl_cache(path):
        lookup = {}
        with open(path) as f:
            for line in f:
                entry = json.loads(line)
                lookup[entry["paper_id"]] = entry["embedding"]
        return lookup

    model.specter_predictor.cached_embeddings = _load_jsonl_cache(specter_cache)
    model.scincl_predictor.cached_embeddings = _load_jsonl_cache(scincl_cache)

    # Re-run with weightless cache present. all_scores must not raise KeyError.
    # Spy on _batch_predict so we can prove the cache was the source of truth
    # rather than the model. If the cache wasn't consumed, embed_publications
    # would re-run inference and call _batch_predict at least once per predictor.
    with patch.object(model.specter_predictor, '_batch_predict', wraps=model.specter_predictor._batch_predict) as specter_spy, \
         patch.object(model.scincl_predictor, '_batch_predict', wraps=model.scincl_predictor._batch_predict) as scincl_spy:
        model.specter_predictor.publication_embeddings = model.specter_predictor.embed(
            os.path.join(model.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
            specter_pub_path
        )
        model.scincl_predictor.publication_embeddings = model.scincl_predictor.embed(
            os.path.join(model.scincl_predictor.work_dir, "scincl_reviewer_paper_data.json"),
            scincl_pub_path
        )
        assert specter_spy.call_count == 0, (
            f"Expected cache hit for all papers, but specter._batch_predict ran {specter_spy.call_count} times"
        )
        assert scincl_spy.call_count == 0, (
            f"Expected cache hit for all papers, but scincl._batch_predict ran {scincl_spy.call_count} times"
        )

    model.specter_predictor.submission_embeddings = model.specter_predictor.embed(
        os.path.join(model.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        specter_sub_path
    )
    model.scincl_predictor.submission_embeddings = model.scincl_predictor.embed(
        os.path.join(model.scincl_predictor.work_dir, "scincl_submission_paper_data.json"),
        scincl_sub_path
    )

    # Cache lines should pass through verbatim (byte-equal to what we wrote).
    assert specter_pub_path.read_text() == specter_cache.read_text()
    assert scincl_pub_path.read_text() == scincl_cache.read_text()

    matrix_path = work_dir / "scores.pt"
    model.all_scores(
        specter_publications_path=specter_pub_path,
        scincl_publications_path=scincl_pub_path,
        specter_submissions_path=specter_sub_path,
        scincl_submissions_path=scincl_sub_path,
        matrix_path=matrix_path,
    )

    assert model.scores_matrix is not None and model.scores_matrix.numel() > 0, "Expected at least one score row"
    assert matrix_path.exists()


def test_all_scores_skips_reviewer_with_only_bad_embeddings(tmp_path):
    """Regression: when every publication for a reviewer has a zero-length
    embedding (added to train_bad_id_set by load_emb_file), train_paper_idx
    becomes empty. The previous code would slice p2p_aff_norm[:, []] and crash
    on .max(dim=1)[0] / torch.quantile, or produce NaNs from .mean(dim=1).
    Expected: the reviewer is skipped and the run completes successfully
    with that reviewer omitted from scores_matrix's columns.

    Setup: two reviewers — one with a good paper, one whose only paper has
    a zero-length embedding. The bad-embedding reviewer must not appear in
    the resulting reviewer_ids; the good-embedding reviewer must.
    """
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    (archive_dir / "~GoodReviewer1.jsonl").write_text(
        json.dumps({"id": "good_paper", "content": {"title": "Good Paper", "abstract": "Abstract."}}) + "\n"
    )
    (archive_dir / "~BadReviewer1.jsonl").write_text(
        json.dumps({"id": "bad_paper", "content": {"title": "Bad Paper", "abstract": "Abstract."}}) + "\n"
    )

    submissions_dir = tmp_path / "submissions"
    submissions_dir.mkdir()
    (submissions_dir / "Sub1.jsonl").write_text(
        json.dumps({"id": "Sub1", "content": {"title": "Submission", "abstract": "Submission abstract."}}) + "\n"
    )

    archives_dataset = ArchivesDataset(archives_path=archive_dir)
    submissions_dataset = SubmissionsDataset(submissions_path=submissions_dir)

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    model = specter2_scincl.EnsembleModel(
        specter_dir="../expertise-utils/specter/",
        work_dir=str(work_dir),
        average_score=True,
        max_score=False,
        use_cuda=False,
        use_redis=False,
    )
    model.set_archives_dataset(archives_dataset)
    model.set_submissions_dataset(submissions_dataset)

    pub_dir = tmp_path / "publications"
    pub_dir.mkdir()
    sub_dir = tmp_path / "sub_embeddings"
    sub_dir.mkdir()
    specter_pub_path = pub_dir / "pub2vec_specter.jsonl"
    scincl_pub_path  = pub_dir / "pub2vec_scincl.jsonl"
    specter_sub_path = sub_dir / "sub2vec_specter.jsonl"
    scincl_sub_path  = sub_dir / "sub2vec_scincl.jsonl"

    # Write hand-crafted embeddings. The "bad_paper" gets an empty embedding
    # ([]), which load_emb_file detects (paper_emb_size == 0) and adds to
    # train_bad_id_set. ~BadReviewer1's only paper is bad — so their
    # train_paper_idx will be empty after filtering.
    good_embedding = [0.1] * 768
    pub_lines = (
        json.dumps({"paper_id": "good_paper", "embedding": good_embedding}) + "\n"
        + json.dumps({"paper_id": "bad_paper", "embedding": []}) + "\n"
    )
    specter_pub_path.write_text(pub_lines)
    scincl_pub_path.write_text(pub_lines)

    sub_emb = [0.2] * 768
    sub_line = json.dumps({"paper_id": "Sub1", "embedding": sub_emb}) + "\n"
    specter_sub_path.write_text(sub_line)
    scincl_sub_path.write_text(sub_line)

    scores_dir = tmp_path / "scores"
    scores_dir.mkdir()
    # Must not raise.
    model.all_scores(
        specter_publications_path=specter_pub_path,
        scincl_publications_path=scincl_pub_path,
        specter_submissions_path=specter_sub_path,
        scincl_submissions_path=scincl_sub_path,
        matrix_path=scores_dir / "scores.pt",
    )

    # The good reviewer is present; the bad-only reviewer is dropped.
    assert "~GoodReviewer1" in model.reviewer_ids
    assert "~BadReviewer1" not in model.reviewer_ids
    # Matrix shape: [num_test=1, num_reviewers=1].
    assert tuple(model.scores_matrix.shape) == (1, 1)
    # Score is finite (no NaN from a degenerate reduction).
    score = model.scores_matrix[0, 0].item()
    assert score == score, "Score must not be NaN"


def _pad_to_768(emb):
    """Pad a short embedding list to 768 dimensions with zeros."""
    return emb + [0.0] * (768 - len(emb))


def _make_predictor(tmp_path, **kwargs):
    """Construct a Specter2Predictor with HF model loading mocked out.

    These aggregation tests only exercise all_scores() with precomputed
    embeddings, so the tokenizer/model load is unnecessary and would slow
    down or flake CI.
    """
    with patch("expertise.models.specter2_scincl.specter.AutoTokenizer.from_pretrained") as mock_tok, \
         patch("expertise.models.specter2_scincl.specter.AutoAdapterModel.from_pretrained") as mock_model:
        mock_tok.return_value = MagicMock()
        mock_model.return_value = MagicMock()
        mock_model.return_value.load_adapter = MagicMock()
        mock_model.return_value.to = MagicMock(return_value=mock_model.return_value)
        mock_model.return_value.eval = MagicMock(return_value=mock_model.return_value)
        return specter2_scincl.Specter2Predictor(
            specter_dir="../expertise-utils/specter/",
            work_dir=str(tmp_path),
            use_cuda=False,
            normalize_scores=False,
            **kwargs
        )


def test_reviewer_aggregation_max_matches_manual_loop(tmp_path):
    """The vectorized max-score aggregation must match a plain Python loop.

    Setup: one submission, two reviewers with no shared papers.
      Rev1 has papers [A, B] with p2p scores [0.3, 0.7]
      Rev2 has papers [C, D] with p2p scores [0.5, 0.2]
    Expected: Rev1=0.7, Rev2=0.5
    """
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    (archive_dir / "~Rev1.jsonl").write_text(
        json.dumps({"id": "A", "content": {"title": "A", "abstract": "a"}}) + "\n"
        + json.dumps({"id": "B", "content": {"title": "B", "abstract": "b"}}) + "\n"
    )
    (archive_dir / "~Rev2.jsonl").write_text(
        json.dumps({"id": "C", "content": {"title": "C", "abstract": "c"}}) + "\n"
        + json.dumps({"id": "D", "content": {"title": "D", "abstract": "d"}}) + "\n"
    )

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    (sub_dir / "Sub1.jsonl").write_text(
        json.dumps({"id": "Sub1", "content": {"title": "S", "abstract": "s"}}) + "\n"
    )

    predictor = _make_predictor(
        tmp_path,
        average_score=False,
        max_score=True,
    )
    predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
    predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))

    # Basis vectors for publications; submission is a unit vector with chosen
    # components so dot(sub, e_i) equals the desired p2p score after normalization.
    emb_a = _pad_to_768([1.0])                         # e0
    emb_b = _pad_to_768([0.0, 1.0])                    # e1
    emb_c = _pad_to_768([0.0, 0.0, 1.0])               # e2
    emb_d = _pad_to_768([0.0, 0.0, 0.0, 1.0])          # e3
    # Sub1 = [0.3, 0.7, 0.5, 0.2, sqrt(0.13), 0, ...]  (unit length)
    sub_comps = [0.3, 0.7, 0.5, 0.2, math.sqrt(0.13)]
    emb_s = _pad_to_768(sub_comps)

    pub_lines = (
        json.dumps({"paper_id": "A", "embedding": emb_a}) + "\n"
        + json.dumps({"paper_id": "B", "embedding": emb_b}) + "\n"
        + json.dumps({"paper_id": "C", "embedding": emb_c}) + "\n"
        + json.dumps({"paper_id": "D", "embedding": emb_d}) + "\n"
    )
    sub_lines = json.dumps({"paper_id": "Sub1", "embedding": emb_s}) + "\n"

    pub_path = tmp_path / "pub2vec_specter.jsonl"
    sub_path = tmp_path / "sub2vec_specter.jsonl"
    pub_path.write_text(pub_lines)
    sub_path.write_text(sub_lines)

    predictor.all_scores(publications_path=pub_path, submissions_path=sub_path)

    assert predictor.test_id_list == ["Sub1"]
    assert set(predictor.reviewer_ids) == {"~Rev1", "~Rev2"}
    assert predictor.scores_matrix.shape == (1, 2)

    rev1_idx = predictor.reviewer_ids.index("~Rev1")
    rev2_idx = predictor.reviewer_ids.index("~Rev2")
    assert round(predictor.scores_matrix[0, rev1_idx].item(), 4) == 0.7000  # Rev1: max(0.3, 0.7)
    assert round(predictor.scores_matrix[0, rev2_idx].item(), 4) == 0.5000  # Rev2: max(0.5, 0.2)
    # Ordering: Rev1 scored higher than Rev2 for Sub1
    assert predictor.scores_matrix[0, rev1_idx].item() > predictor.scores_matrix[0, rev2_idx].item()

    # Also verify against a reference loop over the same p2p matrix
    reviewer_papers = {"~Rev1": ["A", "B"], "~Rev2": ["C", "D"]}
    _, reference = _reference_loop(pub_path, sub_path, reviewer_papers, mode="max")
    for rev_id, expected in reference.items():
        col = predictor.reviewer_ids.index(rev_id)
        assert round(predictor.scores_matrix[0, col].item(), 4) == round(expected[0].item(), 4)


def test_reviewer_aggregation_average_matches_manual_loop(tmp_path):
    """The vectorized average-score aggregation must match a plain Python loop."""
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    (archive_dir / "~Rev1.jsonl").write_text(
        json.dumps({"id": "A", "content": {"title": "A", "abstract": "a"}}) + "\n"
        + json.dumps({"id": "B", "content": {"title": "B", "abstract": "b"}}) + "\n"
    )
    (archive_dir / "~Rev2.jsonl").write_text(
        json.dumps({"id": "C", "content": {"title": "C", "abstract": "c"}}) + "\n"
        + json.dumps({"id": "D", "content": {"title": "D", "abstract": "d"}}) + "\n"
        + json.dumps({"id": "E", "content": {"title": "E", "abstract": "e"}}) + "\n"
    )

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    (sub_dir / "Sub1.jsonl").write_text(
        json.dumps({"id": "Sub1", "content": {"title": "S", "abstract": "s"}}) + "\n"
    )

    predictor = _make_predictor(
        tmp_path,
        average_score=True,
        max_score=False,
    )
    predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
    predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))

    emb_a = _pad_to_768([1.0])                         # e0
    emb_b = _pad_to_768([0.0, 1.0])                    # e1
    emb_c = _pad_to_768([0.0, 0.0, 1.0])               # e2
    emb_d = _pad_to_768([0.0, 0.0, 0.0, 1.0])          # e3
    emb_e = _pad_to_768([0.0, 0.0, 0.0, 0.0, 1.0])    # e4
    # Sub1 = [0.2, 0.6, 0.4, 0.1, 0.3, sqrt(0.34), 0, ...]  (unit length)
    sub_comps = [0.2, 0.6, 0.4, 0.1, 0.3, math.sqrt(0.34)]
    emb_s = _pad_to_768(sub_comps)

    pub_lines = (
        json.dumps({"paper_id": "A", "embedding": emb_a}) + "\n"
        + json.dumps({"paper_id": "B", "embedding": emb_b}) + "\n"
        + json.dumps({"paper_id": "C", "embedding": emb_c}) + "\n"
        + json.dumps({"paper_id": "D", "embedding": emb_d}) + "\n"
        + json.dumps({"paper_id": "E", "embedding": emb_e}) + "\n"
    )
    sub_lines = json.dumps({"paper_id": "Sub1", "embedding": emb_s}) + "\n"

    pub_path = tmp_path / "pub2vec_specter.jsonl"
    sub_path = tmp_path / "sub2vec_specter.jsonl"
    pub_path.write_text(pub_lines)
    sub_path.write_text(sub_lines)

    predictor.all_scores(publications_path=pub_path, submissions_path=sub_path)

    assert predictor.test_id_list == ["Sub1"]
    assert set(predictor.reviewer_ids) == {"~Rev1", "~Rev2"}
    assert predictor.scores_matrix.shape == (1, 2)

    rev1_idx = predictor.reviewer_ids.index("~Rev1")
    rev2_idx = predictor.reviewer_ids.index("~Rev2")
    assert round(predictor.scores_matrix[0, rev1_idx].item(), 4) == round((0.2 + 0.6) / 2, 4)
    assert round(predictor.scores_matrix[0, rev2_idx].item(), 4) == round((0.4 + 0.1 + 0.3) / 3, 4)
    # Ordering: Rev1 scored higher than Rev2 for Sub1
    assert predictor.scores_matrix[0, rev1_idx].item() > predictor.scores_matrix[0, rev2_idx].item()

    reviewer_papers = {"~Rev1": ["A", "B"], "~Rev2": ["C", "D", "E"]}
    _, reference = _reference_loop(pub_path, sub_path, reviewer_papers, mode="average")
    for rev_id, expected in reference.items():
        col = predictor.reviewer_ids.index(rev_id)
        assert round(predictor.scores_matrix[0, col].item(), 4) == round(expected[0].item(), 4)


def test_reviewer_aggregation_percentile_matches_manual_loop(tmp_path):
    """The vectorized percentile aggregation must match a plain Python loop."""
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    (archive_dir / "~Rev1.jsonl").write_text(
        json.dumps({"id": "A", "content": {"title": "A", "abstract": "a"}}) + "\n"
        + json.dumps({"id": "B", "content": {"title": "B", "abstract": "b"}}) + "\n"
    )
    (archive_dir / "~Rev2.jsonl").write_text(
        json.dumps({"id": "C", "content": {"title": "C", "abstract": "c"}}) + "\n"
        + json.dumps({"id": "D", "content": {"title": "D", "abstract": "d"}}) + "\n"
        + json.dumps({"id": "E", "content": {"title": "E", "abstract": "e"}}) + "\n"
    )

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    (sub_dir / "Sub1.jsonl").write_text(
        json.dumps({"id": "Sub1", "content": {"title": "S", "abstract": "s"}}) + "\n"
    )

    predictor = _make_predictor(
        tmp_path,
        average_score=False,
        max_score=True,  # required by constructor xor assertion; percentile_select wins in all_scores
        percentile_select=50,
    )
    predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
    predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))

    emb_a = _pad_to_768([1.0])                         # e0
    emb_b = _pad_to_768([0.0, 1.0])                    # e1
    emb_c = _pad_to_768([0.0, 0.0, 1.0])               # e2
    emb_d = _pad_to_768([0.0, 0.0, 0.0, 1.0])          # e3
    emb_e = _pad_to_768([0.0, 0.0, 0.0, 0.0, 1.0])    # e4
    # Sub1 = [0.2, 0.6, 0.3, 0.5, 0.1, 0.5, 0, ...]  (unit length)
    sub_comps = [0.2, 0.6, 0.3, 0.5, 0.1, 0.5]
    emb_s = _pad_to_768(sub_comps)

    pub_lines = (
        json.dumps({"paper_id": "A", "embedding": emb_a}) + "\n"
        + json.dumps({"paper_id": "B", "embedding": emb_b}) + "\n"
        + json.dumps({"paper_id": "C", "embedding": emb_c}) + "\n"
        + json.dumps({"paper_id": "D", "embedding": emb_d}) + "\n"
        + json.dumps({"paper_id": "E", "embedding": emb_e}) + "\n"
    )
    sub_lines = json.dumps({"paper_id": "Sub1", "embedding": emb_s}) + "\n"

    pub_path = tmp_path / "pub2vec_specter.jsonl"
    sub_path = tmp_path / "sub2vec_specter.jsonl"
    pub_path.write_text(pub_lines)
    sub_path.write_text(sub_lines)

    predictor.all_scores(publications_path=pub_path, submissions_path=sub_path)

    assert predictor.test_id_list == ["Sub1"]
    assert set(predictor.reviewer_ids) == {"~Rev1", "~Rev2"}
    assert predictor.scores_matrix.shape == (1, 2)

    rev1_idx = predictor.reviewer_ids.index("~Rev1")
    rev2_idx = predictor.reviewer_ids.index("~Rev2")
    # Rev1 papers [A=0.2, B=0.6] -> median = 0.4
    assert round(predictor.scores_matrix[0, rev1_idx].item(), 4) == 0.4000
    # Rev2 papers [C=0.3, D=0.5, E=0.1] -> median = 0.3
    assert round(predictor.scores_matrix[0, rev2_idx].item(), 4) == 0.3000
    # Ordering: Rev1 scored higher than Rev2 for Sub1
    assert predictor.scores_matrix[0, rev1_idx].item() > predictor.scores_matrix[0, rev2_idx].item()

    reviewer_papers = {"~Rev1": ["A", "B"], "~Rev2": ["C", "D", "E"]}
    _, reference = _reference_loop(pub_path, sub_path, reviewer_papers, mode="percentile", percentile=50)
    for rev_id, expected in reference.items():
        col = predictor.reviewer_ids.index(rev_id)
        assert round(predictor.scores_matrix[0, col].item(), 4) == round(expected[0].item(), 4)


def test_reviewer_aggregation_with_weights_preserves_and_flips_ordering(tmp_path):
    """Venue weights must flip reviewer ordering when raw scores differ.

    Setup: Rev1 raw score 0.3, Rev2 raw score 0.8  (Rev2 > Rev1 without weights).
    Weights: Rev1 paper gets 5.0 (boost), Rev2 paper gets 0.1 (penalty).
    Expected: with weights Rev1 > Rev2 (ordering flips).
    """
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    (archive_dir / "~Rev1.jsonl").write_text(
        json.dumps({"id": "A", "content": {"title": "A", "abstract": "a"}}) + "\n"
    )
    (archive_dir / "~Rev2.jsonl").write_text(
        json.dumps({"id": "B", "content": {"title": "B", "abstract": "b"}}) + "\n"
    )

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    (sub_dir / "Sub1.jsonl").write_text(
        json.dumps({"id": "Sub1", "content": {"title": "S", "abstract": "s"}}) + "\n"
    )

    predictor = _make_predictor(
        tmp_path,
        average_score=True,
        max_score=False,
        venue_specific_weights=True,
    )
    predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
    predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))

    emb_a = _pad_to_768([1.0])                         # e0
    emb_b = _pad_to_768([0.0, 1.0])                    # e1
    # Sub1 = [0.3, 0.8, sqrt(0.27), 0, ...]  (unit length)
    sub_comps = [0.3, 0.8, math.sqrt(0.27)]
    emb_s = _pad_to_768(sub_comps)

    pub_lines = (
        json.dumps({"paper_id": "A", "embedding": emb_a}) + "\n"
        + json.dumps({"paper_id": "B", "embedding": emb_b}) + "\n"
    )
    sub_lines = json.dumps({"paper_id": "Sub1", "embedding": emb_s}) + "\n"

    pub_path = tmp_path / "pub2vec_specter.jsonl"
    sub_path = tmp_path / "sub2vec_specter.jsonl"
    pub_path.write_text(pub_lines)
    sub_path.write_text(sub_lines)

    # Weights: A=5.0 (boost), B=0.1 (penalty)
    weights_meta = {"A": {"weight": 5.0}, "B": {"weight": 0.1}}
    with open(tmp_path / "specter_reviewer_paper_data.json", "w") as f:
        json.dump(weights_meta, f)

    predictor.all_scores(publications_path=pub_path, submissions_path=sub_path)

    # Manual reference for weighted average (same formula as the predictor)
    def apply_weight(score, w):
        epsilon = 1e-8
        logit = torch.logit(torch.tensor(score).clamp(epsilon, 1 - epsilon), eps=epsilon)
        return torch.sigmoid(logit + torch.log(torch.tensor(w).clamp(min=epsilon))).item()

    w_a = apply_weight(0.3, 5.0)
    w_b = apply_weight(0.8, 0.1)

    rev1_idx = predictor.reviewer_ids.index("~Rev1")
    rev2_idx = predictor.reviewer_ids.index("~Rev2")

    # Exact values match
    assert round(predictor.scores_matrix[0, rev1_idx].item(), 4) == round(w_a, 4)
    assert round(predictor.scores_matrix[0, rev2_idx].item(), 4) == round(w_b, 4)
    # Ordering flips: raw scores had Rev2 > Rev1; weights make Rev1 > Rev2
    assert predictor.scores_matrix[0, rev1_idx].item() > predictor.scores_matrix[0, rev2_idx].item()

    reviewer_papers = {"~Rev1": ["A"], "~Rev2": ["B"]}
    _, reference = _reference_loop(pub_path, sub_path, reviewer_papers, mode="average", weights={"A": 5.0, "B": 0.1})
    for rev_id, expected in reference.items():
        col = predictor.reviewer_ids.index(rev_id)
        assert round(predictor.scores_matrix[0, col].item(), 4) == round(expected[0].item(), 4)


def test_reviewer_aggregation_skips_bad_embeddings(tmp_path):
    """Reviewers whose only paper has a bad (empty) embedding are dropped.
    The remaining reviewer produces a [1, 1] matrix with a finite score.
    """
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    (archive_dir / "~Rev1.jsonl").write_text(
        json.dumps({"id": "good_paper", "content": {"title": "G", "abstract": "g"}}) + "\n"
    )
    (archive_dir / "~Rev2.jsonl").write_text(
        json.dumps({"id": "bad_paper", "content": {"title": "B", "abstract": "b"}}) + "\n"
    )

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    (sub_dir / "Sub1.jsonl").write_text(
        json.dumps({"id": "Sub1", "content": {"title": "S", "abstract": "s"}}) + "\n"
    )

    predictor = _make_predictor(
        tmp_path,
        average_score=True,
        max_score=False,
    )
    predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
    predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))

    good_emb = [0.5] * 768
    pub_lines = (
        json.dumps({"paper_id": "good_paper", "embedding": good_emb}) + "\n"
        + json.dumps({"paper_id": "bad_paper", "embedding": []}) + "\n"
    )
    sub_lines = json.dumps({"paper_id": "Sub1", "embedding": good_emb}) + "\n"

    pub_path = tmp_path / "pub2vec_specter.jsonl"
    sub_path = tmp_path / "sub2vec_specter.jsonl"
    pub_path.write_text(pub_lines)
    sub_path.write_text(sub_lines)

    predictor.all_scores(publications_path=pub_path, submissions_path=sub_path)

    assert predictor.reviewer_ids == ["~Rev1"]
    assert predictor.scores_matrix.shape == (1, 1)
    assert predictor.scores_matrix[0, 0].item() == predictor.scores_matrix[0, 0].item()  # not NaN

    reviewer_papers = {"~Rev1": ["good_paper"]}
    _, reference = _reference_loop(pub_path, sub_path, reviewer_papers, mode="average")
    for rev_id, expected in reference.items():
        col = predictor.reviewer_ids.index(rev_id)
        assert round(predictor.scores_matrix[0, col].item(), 4) == round(expected[0].item(), 4)


def _reference_loop(pub_path, sub_path, reviewer_papers, mode="max", percentile=None, weights=None, normalize=False):
    """Compute reviewer scores with a plain Python loop over the p2p matrix.

    Replicates load_emb_file's L2-normalization and all_scores' reduction
    exactly, using Python lists instead of vectorized ops. With normalize=True
    the whole p2p matrix is min-max normalized at once, as normalize_scores does.
    """
    def _load_norm(path):
        ids, embs = [], []
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                emb = d['embedding']
                if len(emb) == 0:
                    emb = [0.0] * 768
                t = torch.tensor(emb, dtype=torch.float32)
                t = t / (t.norm() + 1e-12)
                ids.append(d['paper_id'])
                embs.append(t)
        return ids, torch.stack(embs)

    train_ids, train_embs = _load_norm(pub_path)
    test_ids, test_embs = _load_norm(sub_path)
    p2p = test_embs @ train_embs.T
    if normalize:
        p2p = (p2p - p2p.min()) / (p2p.max() - p2p.min())

    train_id_to_idx = {pid: i for i, pid in enumerate(train_ids)}
    results = {}
    for rev_id, paper_ids in reviewer_papers.items():
        idxs = [train_id_to_idx[pid] for pid in paper_ids]
        scores = p2p[:, idxs]
        if weights is not None:
            epsilon = 1e-8
            w = torch.tensor([weights.get(pid, 1.0) for pid in paper_ids], dtype=torch.float32)
            logits = torch.logit(scores.clamp(epsilon, 1 - epsilon), eps=epsilon)
            log_w = torch.log(w.clamp(min=epsilon))
            scores = torch.sigmoid(logits + log_w.unsqueeze(0))
        if percentile is not None:
            q = max(0.0, min(1.0, percentile / 100.0))
            results[rev_id] = torch.quantile(scores, q, dim=1, interpolation='linear')
        elif mode == "average":
            results[rev_id] = scores.mean(dim=1)
        elif mode == "max":
            results[rev_id] = scores.max(dim=1)[0]
    return test_ids, results


@pytest.mark.parametrize("mode,avg,max_score,percentile", [
    ("max", False, True, None),
    ("average", True, False, None),
    ("percentile", False, True, 50),
])
def test_scale_matches_reference_loop(tmp_path, mode, avg, max_score, percentile):
    """Scale test: 30 submissions, 20 reviewers, 1-15 papers each.

    Uses a shared pool of 100 papers. Each reviewer draws 1-15 random papers.
    Submissions are random unit vectors. Asserts vectorized output matches
    the reference loop exactly in all 3 reduction modes.
    """
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()

    rng = np.random.default_rng(seed=42)
    num_papers = 100
    num_reviewers = 20
    num_submissions = 30

    paper_ids = [f"P{i}" for i in range(1, num_papers + 1)]
    reviewer_ids = [f"~Rev{i}" for i in range(1, num_reviewers + 1)]
    submission_ids = [f"Sub{i}" for i in range(1, num_submissions + 1)]

    reviewer_papers = {}
    for rev_id in reviewer_ids:
        n_papers = rng.integers(1, 16)
        papers = rng.choice(paper_ids, size=n_papers, replace=False).tolist()
        reviewer_papers[rev_id] = papers
        lines = "\n".join(
            json.dumps({"id": pid, "content": {"title": pid, "abstract": pid}})
            for pid in papers
        ) + "\n"
        (archive_dir / f"{rev_id}.jsonl").write_text(lines)

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    for sid in submission_ids:
        (sub_dir / f"{sid}.jsonl").write_text(
            json.dumps({"id": sid, "content": {"title": sid, "abstract": sid}}) + "\n"
        )

    predictor = _make_predictor(
        tmp_path,
        average_score=avg,
        max_score=max_score,
        percentile_select=percentile,
    )
    predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
    predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))

    pub_embs = {}
    for i, pid in enumerate(paper_ids):
        vec = [0.0] * num_papers
        vec[i] = 1.0
        pub_embs[pid] = _pad_to_768(vec)

    sub_embs = {}
    for sid in submission_ids:
        vec = rng.random(num_papers)
        t = torch.tensor(vec, dtype=torch.float32)
        t = t / t.norm()
        sub_embs[sid] = _pad_to_768(t.tolist())

    pub_lines = "\n".join(
        json.dumps({"paper_id": pid, "embedding": emb}) for pid, emb in pub_embs.items()
    ) + "\n"
    sub_lines = "\n".join(
        json.dumps({"paper_id": sid, "embedding": emb}) for sid, emb in sub_embs.items()
    ) + "\n"

    pub_path = tmp_path / "pub2vec_specter.jsonl"
    sub_path = tmp_path / "sub2vec_specter.jsonl"
    pub_path.write_text(pub_lines)
    sub_path.write_text(sub_lines)

    predictor.all_scores(publications_path=pub_path, submissions_path=sub_path)

    test_ids, reference = _reference_loop(
        pub_path, sub_path, reviewer_papers, mode=mode, percentile=percentile
    )

    assert predictor.test_id_list == test_ids
    assert set(predictor.reviewer_ids) == set(reviewer_papers.keys())
    assert predictor.scores_matrix.shape == (num_submissions, num_reviewers)

    for rev_id, expected in reference.items():
        col = predictor.reviewer_ids.index(rev_id)
        for row in range(num_submissions):
            assert round(predictor.scores_matrix[row, col].item(), 4) == round(expected[row].item(), 4)


def _write_random_scoring_inputs(tmp_path, rng, num_papers, num_reviewers, num_submissions, weights=False):
    """Random publications drawn by several reviewers each (so papers are
    co-authored), random submissions, and one reviewer whose only paper has an
    empty embedding. Returns the paths plus the reviewer -> papers map and the
    per-paper venue weights for _reference_loop."""
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    paper_ids = [f"P{i}" for i in range(num_papers)]
    paper_weights = {pid: float(rng.uniform(0.5, 2.0)) for pid in paper_ids} if weights else {}

    def content(pid):
        c = {"title": pid, "abstract": pid}
        if weights:
            c["weight"] = paper_weights[pid]
        return c

    reviewer_papers = {}
    for r in range(num_reviewers):
        papers = rng.choice(paper_ids, size=int(rng.integers(1, 9)), replace=False).tolist()
        reviewer_papers[f"~Rev{r}"] = papers
        (archive_dir / f"~Rev{r}.jsonl").write_text(
            "".join(json.dumps({"id": pid, "content": content(pid)}) + "\n" for pid in papers)
        )
    (archive_dir / "~BadOnly1.jsonl").write_text(
        json.dumps({"id": "BAD", "content": {"title": "Bad", "abstract": "bad"}}) + "\n"
    )

    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    sub_ids = [f"Sub{i}" for i in range(num_submissions)]
    for sid in sub_ids:
        (sub_dir / f"{sid}.jsonl").write_text(
            json.dumps({"id": sid, "content": {"title": sid, "abstract": sid}}) + "\n"
        )

    pub_path = tmp_path / "pub2vec_specter.jsonl"
    pub_path.write_text(
        "".join(json.dumps({"paper_id": pid, "embedding": rng.standard_normal(768).tolist()}) + "\n" for pid in paper_ids)
        + json.dumps({"paper_id": "BAD", "embedding": []}) + "\n"
    )
    sub_path = tmp_path / "sub2vec_specter.jsonl"
    sub_path.write_text(
        "".join(json.dumps({"paper_id": sid, "embedding": rng.standard_normal(768).tolist()}) + "\n" for sid in sub_ids)
    )
    return archive_dir, sub_dir, pub_path, sub_path, reviewer_papers, paper_weights


@pytest.mark.parametrize("weights", [False, True])
@pytest.mark.parametrize("mode,avg,max_score,percentile", [
    ("max", False, True, None),
    ("average", True, False, None),
    ("percentile", False, True, 30),
])
def test_chunked_scoring_matches_full_matrix(tmp_path, capsys, mode, avg, max_score, percentile, weights):
    """all_scores walks the submissions in row chunks so the full
    submissions x publications matrix (70GB for a 35k x 500k job) never exists.
    The result must not depend on the chunk size: the min-max normalization
    has to use the global min/max, not each chunk's, and venue weights and
    every reduction mode have to match scoring the whole matrix at once."""
    rng = np.random.default_rng(seed=7)
    num_papers, num_reviewers, num_submissions = 60, 15, 23
    archive_dir, sub_dir, pub_path, sub_path, reviewer_papers, paper_weights = _write_random_scoring_inputs(
        tmp_path, rng, num_papers, num_reviewers, num_submissions, weights=weights
    )
    _, reference = _reference_loop(
        pub_path, sub_path, reviewer_papers, mode=mode, percentile=percentile,
        weights=paper_weights or None, normalize=True,
    )

    num_train = num_papers + 1  # plus the empty "BAD" embedding, scored as a zero row
    budgets = {
        "single_chunk": (SCORE_CHUNK_BYTES, 1),
        "one_row_per_chunk": (1, num_submissions),
        "uneven_chunks": (7 * num_train * 4, 4),  # 7 rows per chunk: 7+7+7+2
    }
    for label, (budget, expected_chunks) in budgets.items():
        predictor = _make_predictor(
            tmp_path / label,
            average_score=avg,
            max_score=max_score,
            percentile_select=percentile,
            venue_specific_weights=weights or None,
        )
        predictor.normalize_scores = True
        predictor.score_chunk_bytes = budget
        predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
        predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))
        capsys.readouterr()
        predictor.all_scores(publications_path=pub_path, submissions_path=sub_path)
        assert f"in {expected_chunks} chunk(s)" in capsys.readouterr().out, label

        assert predictor.test_id_list == [f"Sub{i}" for i in range(num_submissions)]
        assert set(predictor.reviewer_ids) == set(reviewer_papers)  # ~BadOnly1 is skipped
        assert predictor.scores_matrix.shape == (num_submissions, num_reviewers)
        for rev_id, expected in reference.items():
            col = predictor.reviewer_ids.index(rev_id)
            torch.testing.assert_close(
                predictor.scores_matrix[:, col], expected.float(), atol=1e-4, rtol=0,
                msg=lambda m: f"{label} / {rev_id}: {m}",
            )


@pytest.mark.parametrize("normalize_scores", [True, False])
def test_chunked_scoring_is_bit_identical_to_one_chunk(tmp_path, normalize_scores):
    """With at least two rows per chunk, chunked scores must equal single-chunk
    scores bit for bit. A one-row matmul takes a different BLAS path and
    rounds differently, which flips cells by one 4-decimal step, so a leftover
    single row must not become a chunk of its own."""
    rng = np.random.default_rng(seed=19)
    num_papers, num_submissions = 300, 25
    archive_dir, sub_dir, pub_path, sub_path, _, _ = _write_random_scoring_inputs(
        tmp_path, rng, num_papers, num_reviewers=40, num_submissions=num_submissions
    )
    row_bytes = (num_papers + 1) * 4

    def score(label, budget):
        predictor = _make_predictor(tmp_path / label, average_score=False, max_score=True, dump_p2p=True)
        predictor.normalize_scores = normalize_scores
        predictor.score_chunk_bytes = budget
        predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
        predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))
        p2p_path = tmp_path / f"{label}_p2p.json"
        predictor.all_scores(publications_path=pub_path, submissions_path=sub_path, p2p_path=p2p_path)
        return predictor.scores_matrix, p2p_path.read_text()

    expected_scores, expected_p2p = score("single", SCORE_CHUNK_BYTES)
    mismatched = []
    for rows in range(2, num_submissions):
        scores, p2p = score(f"rows{rows}", rows * row_bytes)
        if not torch.equal(scores, expected_scores) or p2p != expected_p2p:
            mismatched.append(rows)
    assert mismatched == []


@pytest.mark.parametrize("normalize_scores,low", [(True, 0.0), (False, -1.0)])
def test_ensemble_merge_in_place_matches_full_merge(normalize_scores, low):
    """The ensemble merges the SPECTER2 and SciNCL matrices in place, and then releases the component matrices, so at most two full
    matrices exist at once. It must give exactly what merging the whole
    matrices at once into a new tensor gives."""
    gen = torch.Generator().manual_seed(0)
    # Values outside [low, 1] so the clamp is exercised on both ends.
    specter_m = torch.rand(9, 5, generator=gen) * 3 - 1.5
    scincl_m = torch.rand(9, 5, generator=gen) * 3 - 1.5
    alpha = 0.3
    expected = torch.clamp(specter_m * alpha + scincl_m * (1 - alpha), low, 1.0)
    expected = (expected * 10000).round() / 10000

    model = specter2_scincl.EnsembleModel.__new__(specter2_scincl.EnsembleModel)
    model.specter_predictor = SimpleNamespace(
        all_scores=lambda **kwargs: None, scores_matrix=specter_m.clone(),
        test_id_list=[f"Sub{i}" for i in range(9)], reviewer_ids=[f"~Rev{i}" for i in range(5)],
    )
    model.scincl_predictor = SimpleNamespace(
        all_scores=lambda **kwargs: None, scores_matrix=scincl_m.clone(),
        test_id_list=[f"Sub{i}" for i in range(9)], reviewer_ids=[f"~Rev{i}" for i in range(5)],
    )
    model.merge_alpha = alpha
    model.normalize_scores = normalize_scores

    model.all_scores()

    assert torch.equal(model.scores_matrix, expected)
    assert model.specter_predictor.scores_matrix is None
    assert model.scincl_predictor.scores_matrix is None


def test_ensemble_merge_rejects_mismatched_layouts():
    """Merging pairs rows and columns by position; if the two models disagree
    on which submission or reviewer a position holds, fail instead of mixing them."""
    model = specter2_scincl.EnsembleModel.__new__(specter2_scincl.EnsembleModel)
    model.specter_predictor = SimpleNamespace(
        all_scores=lambda **kwargs: None, scores_matrix=torch.zeros(2, 2),
        test_id_list=["S1", "S2"], reviewer_ids=["~A1", "~B1"],
    )
    model.scincl_predictor = SimpleNamespace(
        all_scores=lambda **kwargs: None, scores_matrix=torch.zeros(2, 2),
        test_id_list=["S2", "S1"], reviewer_ids=["~A1", "~B1"],
    )
    model.merge_alpha = 0.5
    model.normalize_scores = True
    with pytest.raises(ValueError, match="submission"):
        model.all_scores()


def test_load_emb_dict_accepts_numpy_arrays_and_lists(tmp_path):
    """Embeddings arrive as float32 numpy arrays (model output and the global
    cache) or as lists (JSON files). Loading must give exactly the tensor
    that torch.tensor(list_of_lists) gives."""
    predictor = _make_predictor(tmp_path, average_score=False, max_score=True)
    rng = np.random.default_rng(seed=1)
    as_list = rng.standard_normal(768).tolist()  # float64 values: exercises the float32 rounding
    as_array = rng.standard_normal(768).astype(np.float32)

    emb, ids, bad_ids, _ = predictor._load_emb_dict({"list": as_list, "array": as_array, "bad": []})

    expected = torch.tensor([as_list, as_array.tolist(), [0.0] * 768])
    expected = expected / (expected.norm(dim=1, keepdim=True) + 0.000000000001)
    assert ids == ["list", "array", "bad"]
    assert bad_ids == {"bad"}
    assert emb.dtype == torch.float32
    assert torch.equal(emb, expected)


def test_embed_writes_numpy_embeddings_as_json_lists(tmp_path):
    """embed() keeps embeddings as numpy arrays in memory but must write the
    same JSON lines as for lists of Python floats."""
    predictor = _make_predictor(tmp_path, average_score=False, max_score=True)
    as_array = np.random.default_rng(seed=2).standard_normal(768).astype(np.float32)
    as_list = [0.25] * 768
    metadata = tmp_path / "paper_data.json"
    metadata.write_text(json.dumps({
        "A": {"paper_id": "A", "title": "A", "abstract": "a"},
        "B": {"paper_id": "B", "title": "B", "abstract": "b"},
    }))
    predictor.cached_embeddings = {"A": as_array, "B": as_list}
    output_path = tmp_path / "pub2vec_specter.jsonl"

    embeddings = predictor.embed(str(metadata), output_path=output_path)

    assert embeddings["A"] is as_array
    assert output_path.read_text().splitlines() == [
        json.dumps({"paper_id": "A", "embedding": as_array.tolist()}),
        json.dumps({"paper_id": "B", "embedding": as_list}),
    ]


@pytest.mark.parametrize("module,model_cls,predictor_cls", [
    ("specter", "AutoAdapterModel", "Specter2Predictor"),
    ("scincl", "AutoModel", "SciNCLPredictor"),
])
def test_batch_predict_returns_independent_float32_arrays(tmp_path, module, model_cls, predictor_cls):
    """Each new embedding is its own float32 array (~3KB) instead of a list of
    Python floats (~25KB), and must not keep the batch's hidden states alive."""
    target = f"expertise.models.specter2_scincl.{module}"
    with patch(f"{target}.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch(f"{target}.{model_cls}.from_pretrained", return_value=MagicMock()):
        predictor = getattr(specter2_scincl, predictor_cls)(
            specter_dir="../expertise-utils/specter/", work_dir=str(tmp_path), use_cuda=False,
        )

    class _Inputs(dict):
        def to(self, device):
            return self

    hidden = torch.randn(2, 5, 768)
    predictor.tokenizer = MagicMock(return_value=_Inputs(input_ids=torch.zeros(2, 5, dtype=torch.long)))
    predictor.tokenizer.sep_token = "[SEP]"
    predictor.model = MagicMock(return_value=SimpleNamespace(last_hidden_state=hidden))

    out = predictor._batch_predict([
        ("A", {"paper_id": "A", "title": "a", "abstract": "x"}),
        ("B", {"paper_id": "B", "title": "b", "abstract": None}),
    ])

    assert [item["paper_id"] for item in out] == ["A", "B"]
    for i, item in enumerate(out):
        emb = item["embedding"]
        assert isinstance(emb, np.ndarray)
        assert emb.dtype == np.float32 and emb.shape == (768,)
        assert emb.base is None  # owns its memory rather than viewing the hidden-state buffer
        np.testing.assert_array_equal(emb, hidden[i, 0].numpy())


def _make_ensemble(work_dir, **kwargs):
    """EnsembleModel with tokenizer/model loading mocked out."""
    base = "expertise.models.specter2_scincl"
    with patch(f"{base}.specter.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch(f"{base}.specter.AutoAdapterModel.from_pretrained", return_value=MagicMock()), \
         patch(f"{base}.scincl.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch(f"{base}.scincl.AutoModel.from_pretrained", return_value=MagicMock()):
        return specter2_scincl.EnsembleModel(
            specter_dir="../expertise-utils/specter/", work_dir=str(work_dir), use_cuda=False, use_redis=False, **kwargs
        )


def test_ensemble_scores_do_not_depend_on_cache_coverage(tmp_path):
    """The global cache can hold a paper for one model but not the other (for
    example a submission embedded earlier by a 'specter2'-only job). The
    ensemble merges the SPECTER2 and SciNCL matrices row by row and column by
    column, so both models must lay out submissions and publications in the
    same order however many of their embeddings came from the cache. Each
    (submission, reviewer) score must match a run with no cache at all."""
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    for rev, papers in {"~Rev1": ["P1", "P2"], "~Rev2": ["P3"], "~Rev3": ["P2", "P4"]}.items():
        (archive_dir / f"{rev}.jsonl").write_text(
            "".join(json.dumps({"id": p, "content": {"title": p, "abstract": p}}) + "\n" for p in papers)
        )
    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    for sid in ("S1", "S2", "S3"):
        (sub_dir / f"{sid}.jsonl").write_text(json.dumps({"id": sid, "content": {"title": sid, "abstract": sid}}) + "\n")

    rng = np.random.default_rng(seed=5)
    paper_ids = ["P1", "P2", "P3", "P4", "S1", "S2", "S3"]
    true_emb = {(m, p): rng.standard_normal(768).astype(np.float32) for m in ("specter", "scincl") for p in paper_ids}

    def run(work_dir, specter_cache, scincl_cache, compute_paper_paper=False):
        model = _make_ensemble(work_dir, compute_paper_paper=compute_paper_paper)
        model.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
        model.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))
        for predictor, name, cache in ((model.specter_predictor, "specter", specter_cache),
                                       (model.scincl_predictor, "scincl", scincl_cache)):
            predictor.cached_embeddings = {p: true_emb[(name, p)] for p in cache}
            predictor._batch_predict = lambda batch, name=name: [
                {"paper_id": paper["paper_id"], "embedding": true_emb[(name, paper["paper_id"])]} for _, paper in batch
            ]
            predictor.publication_embeddings = predictor.embed(os.path.join(predictor.work_dir, f"{name}_reviewer_paper_data.json"))
            predictor.submission_embeddings = predictor.embed(os.path.join(predictor.work_dir, f"{name}_submission_paper_data.json"))
        model.all_scores()
        return {
            (tid, cid): model.scores_matrix[i, j].item()
            for i, tid in enumerate(model.test_id_list)
            for j, cid in enumerate(model.reviewer_ids)
        }

    for paper_paper in (False, True):
        label = "paper_paper" if paper_paper else "reviewers"
        uncached = run(tmp_path / f"uncached_{label}", [], [], paper_paper)
        # SPECTER2 has S3 and P4 cached, SciNCL has S1 cached: different coverage per model.
        partly_cached = run(tmp_path / f"cached_{label}", ["S3", "P4"], ["S1"], paper_paper)
        assert partly_cached == uncached, label


def test_scoring_keeps_one_similarity_block_alive(tmp_path):
    """Only one [rows, publications] similarity block may exist at a time.
    Each block must be freed before the next one is computed, in both the
    min/max pass and the scoring pass (and across the switch between them),
    or the memory bound doubles."""
    import weakref
    rng = np.random.default_rng(seed=11)
    archive_dir, sub_dir, pub_path, sub_path, _, _ = _write_random_scoring_inputs(
        tmp_path, rng, num_papers=20, num_reviewers=6, num_submissions=5
    )
    predictor = _make_predictor(tmp_path / "work", average_score=False, max_score=True)
    predictor.normalize_scores = True
    predictor.score_chunk_bytes = 1  # one submission per block
    predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
    predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))

    blocks = []
    real_p2p_chunk = predictor._p2p_chunk

    def tracking_p2p_chunk(*args):
        still_alive = [i for i, ref in enumerate(blocks) if ref() is not None]
        assert not still_alive, f"blocks {still_alive} still alive when computing block {len(blocks)}"
        block = real_p2p_chunk(*args)
        blocks.append(weakref.ref(block))
        return block

    predictor._p2p_chunk = tracking_p2p_chunk
    predictor.all_scores(publications_path=pub_path, submissions_path=sub_path)
    assert len(blocks) == 2 * 5  # min/max pass + scoring pass
