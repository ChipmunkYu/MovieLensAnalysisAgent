import json
import numpy as np
import pytest
from sqlalchemy.orm import Session

from backend.tests.test_graph import kg
from backend.analysis.dataset import Dataset
from backend.db import Base, make_engine
from backend.graph.evaluation import ranking_metrics, evaluate
from backend.graph.service import GraphRequest, create, execute
from backend.models import AnalysisTask, TaskStatus


def test_known_ranking_metrics_short_lists_do_not_inflate_precision():
    score = ranking_metrics([{'movie_id': 1}], {1, 2}, 10)
    assert score['precision'] == .1
    assert score['recall'] == .5
    assert 0 < score['ndcg'] < 1
    assert ranking_metrics([], {1}, 10) == {'precision': 0, 'recall': 0, 'ndcg': 0}


def test_legacy_freeze_lock_is_preserved_without_similarity_cutoff():
    from backend.graph.service import freeze_key
    config = {'min_support': 5, 'algorithm': 'item_item_cf'}
    assert freeze_key(config, 'kg-test') == freeze_key(config | {'min_similarity': 0}, 'kg-test')
    assert freeze_key(config, 'kg-test') != freeze_key(config | {'min_similarity': .2}, 'kg-test')


def test_batch_evaluation_matches_served_recommendations(kg):
    from backend.graph.core import projection, recommend
    from backend.graph.evaluation import batch_ranker
    from collections import defaultdict
    graph = projection(kg, 1)
    history = defaultdict(set)
    for u, m, _, _ in kg['ratings']:
        history[int(u)].add(int(m))
    for algorithm in ('item_item_cf', 'kg_content'):
        batch = batch_ranker(kg, graph, algorithm, history, set(graph), 10)(1)
        served = recommend(kg, graph, algorithm, 1, 10, {'movies': [], 'genres': []})['ranking']
        assert [r['movie_id'] for r in batch] == [r['movie_id'] for r in served]
        assert [r['score'] for r in batch] == pytest.approx([r['score'] for r in served])


@pytest.fixture
def flow(tmp_path, monkeypatch, kg):
    monkeypatch.setenv('ARTIFACT_DIR', str(tmp_path))
    rows = np.asarray(kg['ratings'] + [[1, 6, 5, 100], [1, 7, 5, 110], [1, 8, 5, 200]])
    dataset = Dataset(tmp_path, rows, {}, [], {}, [], 50, 150, 'test', 'test-clean')
    monkeypatch.setattr('backend.graph.experiments.load_dataset', lambda *a, **kw: dataset)
    engine = make_engine('sqlite:///:memory:'); Base.metadata.create_all(engine)
    with Session(engine) as session:
        task = AnalysisTask(task_type='graph_build', status=TaskStatus.SUCCESS, input_path='clean.dat', input_data_version='test-clean', output_version=kg['kg_version'])
        session.add(task); session.commit()
        path = tmp_path / 'graph' / task.id / 'result.json'
        path.parent.mkdir(parents=True); path.write_text(json.dumps(kg), encoding='utf-8')
        yield session, task, dataset
    engine.dispose()


def test_validation_tuning_freeze_and_test_once(flow):
    session, kg_task, _ = flow
    queued = create(session, 'tuning', GraphRequest(kg_id=kg_task.id, min_support=1, top_n=3, grid=[{'min_support': 1}, {'min_support': 999}]))
    tuned = execute(session, session.get(AnalysisTask, queued['id']))
    assert tuned.status == TaskStatus.SUCCESS, tuned.error
    assert 'evaluation' in tuned.result, json.dumps(tuned.result, indent=2)
    assert tuned.result['evaluation']['split'] == 'validation'
    assert tuned.result['evaluation']['user_ids'] == [1]
    assert len(tuned.result['search_log']) == 2
    assert tuned.result['search_log'][1]['status'] == 'failed'
    assert tuned.result['selected_config']['min_support'] == 1
    frozen = create(session, 'freeze', GraphRequest(source_task_id=tuned.id))
    frozen = execute(session, session.get(AnalysisTask, frozen['id']))
    assert frozen.status == TaskStatus.SUCCESS, frozen.error
    tested = create(session, 'test', GraphRequest(source_task_id=frozen.id, min_support=999))
    assert tested['parameters']['min_support'] == 1
    with pytest.raises(ValueError, match='TEST_ALREADY_CLAIMED'):
        create(session, 'test', GraphRequest(source_task_id=frozen.id))
    tested = execute(session, session.get(AnalysisTask, tested['id']))
    assert tested.status == TaskStatus.SUCCESS, tested.error
    assert tested.result['evaluation']['split'] == 'test'
    duplicate = create(session, 'freeze', GraphRequest(source_task_id=tuned.id))
    duplicate = execute(session, session.get(AnalysisTask, duplicate['id']))
    assert duplicate.status == TaskStatus.FAILED
    assert 'CONFIG_ALREADY_FROZEN' in duplicate.error


def test_changed_training_data_rejected_before_scoring(flow):
    session, task, dataset = flow
    dataset.ratings[0, 2] = 1
    created = create(session, 'validation', GraphRequest(kg_id=task.id, min_support=1))
    failed = execute(session, session.get(AnalysisTask, created['id']))
    assert failed.status == TaskStatus.FAILED
    assert 'VERSION_MISMATCH' in failed.error


def test_mining_experiment_preserves_scope(flow, kg):
    from backend.graph.core import run
    from backend.graph.experiments import experiment
    session, task, dataset = flow
    for mid in ('1', '2', '3', '6', '7'):
        kg['movies'][mid]['genres'].append('Action')
    p = GraphRequest(target_task='mining', analysis_scope='genre', scope_genre='Action',
                     min_support=1, n_clusters=2, grid=[{'resolution': 1}, {'resolution': 2}]).model_dump()
    result = experiment(session, task, kg, 'tuning', p)
    assert len(result['search_log']) == 2
    assert result['selected_config']['scope_genre'] == 'Action'
    assert result['analysis_scope']['movie_count'] == 5
    direct = run(kg, 'mining', p)
    assert result['projection_version'] == direct['projection_version']
    assert result['graph_stats'] == direct['graph_stats']
    recomputed = evaluate(kg, result, dataset.validation, result['parameters'])
    assert recomputed == result['evaluation']
    assert recomputed['candidate_positive_count'] == 2
    tested = experiment(session, task, kg, 'test', result['selected_config'])
    assert tested['analysis_scope'] == result['analysis_scope']
    assert tested['projection_version'] == result['projection_version']


def test_experiment_rebuilds_when_similarity_changes_and_preserves_legacy(flow, kg, monkeypatch):
    from backend.graph.core import scoped_projection
    from backend.graph.experiments import experiment
    session, task, _ = flow
    built = []
    def track(*args, **kwargs):
        graph = scoped_projection(*args, **kwargs)
        built.append((graph.graph['projection_version'], graph.number_of_edges()))
        return graph
    monkeypatch.setattr('backend.graph.experiments.scoped_projection', track)
    p = GraphRequest(min_support=1, grid=[{'min_similarity': .2}, {'min_similarity': .9}]).model_dump()
    result = experiment(session, task, kg, 'tuning', p)
    assert len(result['search_log']) == 2 and len(built) == 2
    assert built[0][0] != built[1][0] and built[0][1] > built[1][1]
    assert result['selected_config']['min_similarity'] in (.2, .9)
    assert result['projection_parameters']['min_similarity'] == result['selected_config']['min_similarity']
    legacy = p | {'grid': []}
    del legacy['min_similarity']
    old_result = experiment(session, task, kg, 'validation', legacy)
    assert old_result['selected_config']['min_similarity'] == 0
    recomputed = evaluate(kg, old_result, [[1, 6, 5, 100], [1, 7, 5, 110]], old_result['parameters'])
    assert recomputed == old_result['evaluation']


def test_no_eligible_users_cannot_freeze(flow):
    session, task, dataset = flow
    dataset.ratings[dataset.ratings[:, 3] >= 50, 2] = 1
    created = create(session, 'validation', GraphRequest(kg_id=task.id, min_support=1))
    result = execute(session, session.get(AnalysisTask, created['id']))
    assert result.result['evaluation_status'] == 'NO_VALID_CONFIGURATION'
    with pytest.raises(ValueError, match='NO_VALID_CONFIGURATION'):
        create(session, 'freeze', GraphRequest(source_task_id=result.id))


def test_community_topic_binds_source_version(flow):
    session, kg_task, _ = flow
    mining = AnalysisTask(task_type='graph_mining', status=TaskStatus.SUCCESS, input_path='', input_data_version='test-clean',
                          result={'kg_version': kg_task.output_version, 'results':[{'algorithm':'louvain','communities':[{'community_id':0,'movies':[1,2]}]}]})
    session.add(mining);session.commit()
    request = GraphRequest(kg_id=kg_task.id, min_support=1, algorithm='topic_pagerank', topic_kind='community',community_task_id=mining.id)
    queued = create(session,'link-analysis',request)
    result = execute(session,session.get(AnalysisTask,queued['id']))
    assert result.status == TaskStatus.SUCCESS, result.error
    assert result.result['results'][0]['metrics']['seed_count'] == 2
    mining.result = mining.result | {'kg_version':'other-version'};session.commit()
    queued = create(session,'link-analysis',request)
    result = execute(session,session.get(AnalysisTask,queued['id']))
    assert result.status == TaskStatus.FAILED
    assert 'VERSION_MISMATCH' in result.error


def test_graph_explanation_is_read_only_and_fails_honestly(flow, monkeypatch):
    import httpx
    from backend.agent import route
    from backend.schemas import AgentMessage
    from sqlalchemy import select,func
    session, _, _ = flow
    task=AnalysisTask(task_type='graph_validation',status=TaskStatus.SUCCESS,input_path='',input_data_version='test-clean',result={'kg_version':'test','evaluation':{'split':'validation','ndcg':.2},'results':[]})
    session.add(task);session.commit()
    for key,value in {'MODEL_API_KEY':'test','MODEL_BASE_URL':'http://test.invalid','MODEL_NAME':'test'}.items():monkeypatch.setenv(key,value)
    calls=[]
    def post(url,**kwargs):
        calls.append(kwargs['json'])
        return httpx.Response(200,json={'choices':[{'message':{'content':'验证期 NDCG 为 0.2。'}}]},request=httpx.Request('POST',url))
    monkeypatch.setattr('backend.agent.httpx.post',post)
    count=session.scalar(select(func.count()).select_from(AnalysisTask))
    reply,data=route(session,AgentMessage(message='解释评价指标',task_id=task.id))
    assert '.2' in reply and data['id']==task.id
    assert 'tools' not in calls[0]
    monkeypatch.setattr('backend.agent.httpx.post',lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('429')))
    reply,data=route(session,AgentMessage(message='为什么这个指标这样',task_id=task.id))
    assert '暂不可用' in reply and data['id']==task.id
    assert session.scalar(select(func.count()).select_from(AnalysisTask))==count
