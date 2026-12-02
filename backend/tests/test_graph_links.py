import json

import networkx as nx
import pytest

from backend.graph.core import projection, run
from backend.graph.evaluation import evaluate
from backend.graph.service import GraphRequest, create, execute
from backend.models import AnalysisTask, TaskStatus
from backend.tests.test_graph import kg
from backend.tests.test_graph_experiments import flow


def test_movie_target_changes_association_not_global_scores_or_projection(kg):
    graph = nx.Graph()
    graph.add_weighted_edges_from([(1, 2, 1), (2, 3, 1), (4, 5, 1), (5, 6, 1)])
    graph.add_node(7)
    graph.graph['projection_version'] = 'controlled-projection'
    before = nx.node_link_data(graph)
    p = GraphRequest(topic_kind='movie', movie_id=1, top_n=100).model_dump()
    first = run(kg, 'link-analysis', p, graph)
    second = run(kg, 'link-analysis', p | {'movie_id': 3}, graph)
    a, b = first['results']
    assert a['ranking_role'] == 'global_reference'
    assert b['ranking_role'] == 'target_association'
    assert [r['movie_id'] for r in b['ranking']] == [2, 3]
    assert [r['movie_id'] for r in second['results'][1]['ranking']] == [2, 1]
    common = {r['movie_id']: r['score'] for r in a['ranking']}
    for row in second['results'][0]['ranking']:
        if row['movie_id'] in common:
            assert row['score'] == common[row['movie_id']]
    assert all(r['movie_id'] != 1 for algorithm in first['results'] for r in algorithm['ranking'])
    assert first['link_context']['target'] == {'movie_id': 1, 'title': 'Movie 1'}
    assert first['link_context']['seed_movies'][0]['weight'] == 1
    assert first['projection_version'] == second['projection_version']
    assert nx.node_link_data(graph) == before
    assert all(a['metrics']['score_sum'] == pytest.approx(1) for a in first['results'])


def test_user_seeds_are_training_high_ratings_and_seen_movies_are_marked(kg):
    kg['ratings'][0][2] = 3
    p = GraphRequest(topic_kind='user', user_id=1, min_support=1, top_n=100).model_dump()
    result = run(kg, 'link-analysis', p)
    context = result['link_context']
    assert {m['movie_id'] for m in context['seed_movies']} == {2, 3, 4, 5}
    assert all(m['rating'] == 5 and m['weight'] == .25 for m in context['seed_movies'])
    assert context['history_split'] == 'train'
    # Fixture has high validation/test ratings for 6 and 7, absent from training history.
    for algorithm in result['results']:
        assert {r['movie_id'] for r in algorithm['ranking'] if r['seen_in_training']} == {1, 2, 3, 4, 5}
        assert not next(r for r in algorithm['ranking'] if r['movie_id'] == 6)['seen_in_training']
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('values', [
    {'topic_kind': 'movie'}, {'topic_kind': 'user'},
    {'topic_kind': 'movie', 'movie_id': 0}, {'topic_kind': 'user', 'user_id': -1},
    {'topic_kind': 'invalid'},
])
def test_target_request_validation(values):
    with pytest.raises(ValueError):
        GraphRequest(**values)


def test_target_failure_states_and_isolated_seed_reporting(kg):
    p = GraphRequest(min_support=1).model_dump()
    for overrides, error in [({'topic_kind': 'movie', 'movie_id': 999}, 'UNKNOWN_MOVIE'),
                             ({'topic_kind': 'user', 'user_id': 999}, 'UNKNOWN_USER')]:
        with pytest.raises(ValueError, match=error):
            run(kg, 'link-analysis', p | overrides)
    kg['users']['3'] = {}
    kg['ratings'].append([3, 1, 2, 1])
    with pytest.raises(ValueError, match='INSUFFICIENT_HISTORY'):
        run(kg, 'link-analysis', p | {'topic_kind': 'user', 'user_id': 3})
    graph = projection(kg, 1)
    graph.remove_edges_from(list(graph.edges(1)))
    with pytest.raises(ValueError, match='NO_EFFECTIVE_CONNECTIONS'):
        run(kg, 'link-analysis', p | {'topic_kind': 'movie', 'movie_id': 1}, graph)
    result = run(kg, 'link-analysis', p | {'topic_kind': 'user', 'user_id': 1}, graph)
    assert result['link_context']['excluded_seed_count'] == 1
    assert {m['movie_id'] for m in result['link_context']['seed_movies']} == {2, 3, 4, 5}
    graph.remove_edges_from(list(graph.edges()))
    graph.add_edge(6, 7, weight=1)
    with pytest.raises(ValueError, match='NO_EFFECTIVE_CONNECTIONS'):
        run(kg, 'link-analysis', p | {'topic_kind': 'user', 'user_id': 1}, graph)


def test_link_tasks_persist_target_context_and_fail_unknown_target(flow, tmp_path):
    session, kg_task, _ = flow
    for target in ({'topic_kind': 'movie', 'movie_id': 1}, {'topic_kind': 'user', 'user_id': 1}):
        queued = create(session, 'link-analysis', GraphRequest(kg_id=kg_task.id, min_support=1, **target))
        task = execute(session, session.get(AnalysisTask, queued['id']))
        assert task.status == TaskStatus.SUCCESS, task.error
        saved = json.loads((tmp_path / 'graph' / task.id / 'result.json').read_text(encoding='utf-8'))
        assert saved == task.result
        assert saved['link_context']['kind'] == target['topic_kind']
        assert saved['parameters']['kg_id'] == kg_task.id
    queued = create(session, 'link-analysis', GraphRequest(topic_kind='movie', movie_id=999, min_support=1))
    failed = execute(session, session.get(AnalysisTask, queued['id']))
    assert failed.status == TaskStatus.FAILED and 'UNKNOWN_MOVIE' in failed.error


def test_user_evaluation_uses_only_target_user(kg):
    kg['users']['3'] = {}
    kg['ratings'].extend([[3, m, 5, m] for m in range(1, 6)])
    p = GraphRequest(target_task='link-analysis', topic_kind='user', user_id=1, min_support=1).model_dump()
    result = run(kg, 'link-analysis', p)
    rows = [[1, 6, 5, 100], [3, 7, 5, 100]]
    evaluation = evaluate(kg, result, rows, p)
    assert evaluation['user_ids'] == [1]
    assert evaluation['cohort_scope'] == 'target_user_only'
    assert evaluation['target_user_id'] == 1
    assert evaluate(kg, result, rows[1:], p)['status'] == 'NO_ELIGIBLE_USERS'


def test_target_validation_freeze_and_test_preserve_target(flow):
    session, kg_task, _ = flow
    queued = create(session, 'validation', GraphRequest(target_task='link-analysis', kg_id=kg_task.id,
                    topic_kind='user', user_id=1, min_support=1))
    validated = execute(session, session.get(AnalysisTask, queued['id']))
    assert validated.status == TaskStatus.SUCCESS, validated.error
    assert validated.result['evaluation']['user_ids'] == [1]
    frozen = create(session, 'freeze', GraphRequest(source_task_id=validated.id))
    frozen = execute(session, session.get(AnalysisTask, frozen['id']))
    assert frozen.status == TaskStatus.SUCCESS, frozen.error
    queued = create(session, 'test', GraphRequest(source_task_id=frozen.id))
    tested = execute(session, session.get(AnalysisTask, queued['id']))
    assert tested.status == TaskStatus.SUCCESS, tested.error
    assert tested.result['link_context']['target'] == {'user_id': 1}
    assert tested.result['evaluation']['split'] == 'test'


def test_target_chat_and_tools_do_not_require_model(flow, monkeypatch):
    from backend.agent import call_tool, route
    from backend.schemas import AgentMessage
    monkeypatch.setattr('backend.agent.model_route', lambda *a: pytest.fail('must not call model'))
    session, _, _ = flow
    for message, kind in [('围绕电影 1 分析关联电影，返回 5 部', 'movie'),
                          ('围绕用户 1 分析电影关联', 'user')]:
        _, queued = route(session, AgentMessage(message=message))
        assert queued['parameters']['topic_kind'] == kind
        assert queued['parameters']['algorithm'] == 'all'
        _, updated = route(session, AgentMessage(message='返回数量改为 8', task_id=queued['id']))
        assert updated['parameters']['topic_kind'] == kind
        assert updated['parameters']['top_n'] == 8
    queued = call_tool(session, 'analyze_movie_links', {'topic_kind': 'movie', 'movie_id': 1})
    assert queued['parameters']['algorithm'] == 'all'
    queued = call_tool(session, 'rank_topic_pagerank', {'topic_kind': 'user', 'user_id': 1})
    assert queued['parameters']['algorithm'] == 'topic_pagerank'


def test_http_target_submission_polling_and_artifact(tmp_path, monkeypatch, kg):
    from fastapi.testclient import TestClient
    from sqlalchemy.orm import Session
    from backend.db import Base, get_db, make_engine
    from backend.main import app
    monkeypatch.setenv('ARTIFACT_DIR', str(tmp_path))
    engine = make_engine(f'sqlite:///{tmp_path / "links.db"}')
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        task = AnalysisTask(task_type='graph_build', status=TaskStatus.SUCCESS, input_path='',
                            input_data_version='test-clean', output_version=kg['kg_version'])
        session.add(task); session.commit()
        path = tmp_path / 'graph' / task.id / 'result.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(kg), encoding='utf-8')

    def database():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = database
    try:
        client = TestClient(app)
        assert client.post('/api/graph/link-analysis', json={'topic_kind': 'movie'}).status_code == 422
        response = client.post('/api/graph/link-analysis', json={
            'topic_kind': 'movie', 'movie_id': 1, 'min_support': 1, 'top_n': 3})
        assert response.status_code == 202
        identifier = response.json()['id']
        with Session(engine) as session:
            task = execute(session, session.get(AnalysisTask, identifier))
            assert task.status == TaskStatus.SUCCESS, task.error
        response = client.get(f'/api/graph/tasks/{identifier}')
        assert response.status_code == 200
        saved = response.json()
        assert saved['result']['link_context']['target']['movie_id'] == 1
        artifact = client.get(saved['artifacts'][0]['download_url'])
        assert artifact.status_code == 200
        assert artifact.json() == saved['result']
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()
