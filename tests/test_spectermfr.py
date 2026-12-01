from unittest.mock import patch, MagicMock
from pathlib import Path

import numpy
import openreview
import json
import os
import pytest
import numpy as np
from expertise.dataset import ArchivesDataset, SubmissionsDataset
from expertise.models import multifacet_recommender
import redisai
from expertise.utils.utils import generate_sparse_scores

@pytest.fixture
def create_smfr():
    def simple_smfr(config):
        archives_dataset = ArchivesDataset(archives_path=Path('tests/data/archives'))
        submissions_dataset = SubmissionsDataset(submissions_path=Path('tests/data/submissions'))

        ens_predictor = multifacet_recommender.EnsembleModel(
            specter_dir=config['model_params'].get('specter_dir', "../expertise-utils/specter/"),
            mfr_feature_vocab_file=config['model_params'].get('mfr_feature_vocab_file', "../expertise-utils/multifacet_recommender/feature_vocab_file"),
            mfr_checkpoint_dir=config['model_params'].get('mfr_checkpoint_dir', "../expertise-utils/multifacet_recommender/mfr_model_checkpoint/"),
            mfr_epochs=config['model_params'].get('mfr_epochs', 100),
            work_dir=config['model_params'].get('work_dir', "./"),
            average_score=config['model_params'].get('average_score', False),
            max_score=config['model_params'].get('max_score', True),
            specter_batch_size=config['model_params'].get('specter_batch_size', 16),
            mfr_batch_size=config['model_params'].get('mfr_batch_size', 50),
            merge_alpha=config['model_params'].get('merge_alpha', 0.8),
            use_cuda=config['model_params'].get('use_cuda', False),
            sparse_value=config['model_params'].get('sparse_value'),
            use_redis=config['model_params'].get('use_redis', False)
        )

        ens_predictor.set_archives_dataset(archives_dataset)
        ens_predictor.set_submissions_dataset(submissions_dataset)
        return ens_predictor
    return simple_smfr

@pytest.fixture
def create_specter():
    def simple_specter(config, archives_path=None):
        archives_dataset = ArchivesDataset(archives_path=Path(archives_path) if archives_path else Path('tests/data/archives'))
        submissions_dataset = SubmissionsDataset(submissions_path=Path('tests/data/submissions'))

        spcter_predictor = multifacet_recommender.SpecterPredictor(
            specter_dir=config['model_params'].get('specter_dir', "../expertise-utils/specter/"),
            work_dir=config['model_params'].get('work_dir', "./"),
            average_score=config['model_params'].get('average_score', False),
            max_score=config['model_params'].get('max_score', True),
            batch_size=config['model_params'].get('specter_batch_size', 16),
            use_cuda=config['model_params'].get('use_cuda', False),
            sparse_value=config['model_params'].get('sparse_value'),
            use_redis=config['model_params'].get('use_redis', False)
        )

        spcter_predictor.set_archives_dataset(archives_dataset)
        spcter_predictor.set_submissions_dataset(submissions_dataset)
        return spcter_predictor
    return simple_specter


def test_smfr_scores(tmp_path, create_smfr, create_specter):
    config = {
        'name': 'test_spectermfr',
        'model_params': {
            'use_title': False,
            'use_abstract': True,
            'use_cuda': False,
            'batch_size': 1,
            'average_score': True,
            'max_score': False,
            'work_dir': tmp_path
        }
    }

    specterModel = create_specter(config)
    smfrModel = create_smfr(config)

    publications_path = tmp_path / 'publications'
    publications_path.mkdir()
    submissions_path = tmp_path / 'submissions'
    submissions_path.mkdir()
    smfrModel.specter_predictor.publication_embeddings = smfrModel.specter_predictor.embed(
        os.path.join(smfrModel.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec.jsonl')
    )
    smfrModel.mfr_predictor.embed_publications(None)
    smfrModel.specter_predictor.submission_embeddings = smfrModel.specter_predictor.embed(
        os.path.join(smfrModel.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec.jsonl')
    )
    smfrModel.mfr_predictor.embed_submissions(None)

    scores_path = tmp_path / 'scores'
    scores_path.mkdir()
    all_scores = smfrModel.all_scores(
        specter_publications_path=publications_path.joinpath('pub2vec.jsonl'),
        mfr_publications_path=None,
        specter_submissions_path=submissions_path.joinpath('sub2vec.jsonl'),
        mfr_submissions_path=None,
        scores_path=scores_path.joinpath(config['name'] + '.csv')
    )

    specterModel.embed(
        os.path.join(specterModel.work_dir, "specter_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec.jsonl')
    )

def test_sparse_scores(tmp_path, create_smfr):
    config = {
        'name': 'test_spectermfr',
        'model_params': {
            'use_title': False,
            'use_abstract': True,
            'use_cuda': False,
            'batch_size': 1,
            'average_score': True,
            'max_score': False,
            'work_dir': tmp_path,
            'sparse_value': 1,
            'use_redis': False
        }
    }
    smfrModel = create_smfr(config)

    publications_path = tmp_path / 'publications'
    publications_path.mkdir()
    submissions_path = tmp_path / 'submissions'
    submissions_path.mkdir()
    smfrModel.specter_predictor.publication_embeddings = smfrModel.specter_predictor.embed(
        os.path.join(smfrModel.specter_predictor.work_dir, "specter_reviewer_paper_data.json"),
        publications_path.joinpath('pub2vec.jsonl')
    )
    smfrModel.mfr_predictor.embed_publications(None)
    smfrModel.specter_predictor.submission_embeddings = smfrModel.specter_predictor.embed(
        os.path.join(smfrModel.specter_predictor.work_dir, "specter_submission_paper_data.json"),
        submissions_path.joinpath('sub2vec.jsonl')
    )
    smfrModel.mfr_predictor.embed_submissions(None)

    scores_path = tmp_path / 'scores'
    scores_path.mkdir()
    all_scores = smfrModel.all_scores(
        specter_publications_path=publications_path.joinpath('pub2vec.jsonl'),
        mfr_publications_path=None,
        specter_submissions_path=submissions_path.joinpath('sub2vec.jsonl'),
        mfr_submissions_path=None,
        scores_path=scores_path.joinpath(config['name'] + '.csv')
    )
    all_users, all_submissions = set(), set()
    for score in all_scores:
        all_users.add(score[1])
        all_submissions.add(score[0])

    if config['model_params'].get('sparse_value'):
        all_scores = generate_sparse_scores(all_scores, config['model_params']['sparse_value'], scores_path.joinpath(config['name'] + '_sparse.csv'))
    
    sparse_users, sparse_submissions = set(), set()
    for score in all_scores:
        sparse_users.add(score[1])
        sparse_submissions.add(score[0])

    assert all_users == sparse_users
    assert all_submissions == sparse_submissions


def test_legacy_specter_accepts_numpy_cached_embeddings(tmp_path):
    """The global cache now returns float32 numpy arrays, and the legacy SPECTER
    predictor reads the same cache. It must write the same JSON and compute the
    same scores whether the cached embeddings are numpy arrays or lists."""
    from expertise.models.multifacet_recommender.specter import SpecterPredictor

    archive_dir = tmp_path / "archives"
    archive_dir.mkdir()
    (archive_dir / "~Rev1.jsonl").write_text(
        json.dumps({"id": "A", "content": {"title": "A", "abstract": "a"}}) + "\n"
        + json.dumps({"id": "B", "content": {"title": "B", "abstract": "b"}}) + "\n"
    )
    sub_dir = tmp_path / "submissions"
    sub_dir.mkdir()
    (sub_dir / "Sub1.jsonl").write_text(json.dumps({"id": "Sub1", "content": {"title": "S", "abstract": "s"}}) + "\n")

    rng = np.random.default_rng(seed=3)
    pub_arrays = {pid: rng.standard_normal(768).astype(np.float32) for pid in ("A", "B")}
    sub_arrays = {"Sub1": rng.standard_normal(768).astype(np.float32)}

    def run(as_arrays, work_dir):
        convert = (lambda e: e) if as_arrays else (lambda e: e.tolist())
        with patch("expertise.models.multifacet_recommender.specter.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
             patch("expertise.models.multifacet_recommender.specter.AutoModel.from_pretrained", return_value=MagicMock()):
            predictor = SpecterPredictor(specter_dir="../expertise-utils/specter/", work_dir=str(work_dir), use_cuda=False)
        predictor.set_archives_dataset(ArchivesDataset(archives_path=archive_dir))
        predictor.set_submissions_dataset(SubmissionsDataset(submissions_path=sub_dir))
        predictor.cached_embeddings = {pid: convert(e) for pid, e in {**pub_arrays, **sub_arrays}.items()}
        pub_path = work_dir / "pub2vec.jsonl"
        predictor.publication_embeddings = predictor.embed(
            os.path.join(predictor.work_dir, "specter_reviewer_paper_data.json"), output_path=pub_path
        )
        predictor.submission_embeddings = predictor.embed(
            os.path.join(predictor.work_dir, "specter_submission_paper_data.json"), output_path=work_dir / "sub2vec.jsonl"
        )
        return predictor.all_scores(), pub_path.read_text()

    scores_from_arrays, json_from_arrays = run(True, tmp_path / "arrays")
    scores_from_lists, json_from_lists = run(False, tmp_path / "lists")

    assert json_from_arrays == json_from_lists
    assert scores_from_arrays == scores_from_lists
    assert [(sub, rev) for sub, rev, _ in scores_from_arrays] == [("Sub1", "~Rev1")]
