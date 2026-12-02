import json

import numpy as np
import pytest

from backend.analysis.dataset import Dataset
from backend.graph.core import build, catalog, projection, run
from backend.graph.service import GraphRequest


@pytest.fixture
def kg(tmp_path):
    movies = tmp_path / 'movies.dat'
    users = tmp_path / 'users.dat'
    movies.write_text('\n'.join(f'{i}::Movie {i}::Drama' for i in range(1, 9)))
    users.write_text('1::F::25::1::12345\n2::M::35::2::12345')
    ratings = np.array([[u, m, 5, m] for u in (1, 2) for m in range(1, 9) if u == 2 or m <= 5] + [[1, 6, 5, 100], [1, 7, 5, 200]], dtype=float)
    dataset = Dataset(tmp_path, ratings, {}, [], {}, [], 50, 150, 'test', 'test-clean')
    return build(dataset, movies, users, [])


def test_training_isolation_and_fingerprint(kg):
    assert len(kg['ratings']) == 13
    assert all(r[3] < 50 for r in kg['ratings'])
    assert all(kg['validation'].values())
    assert kg['stats']['rated_relations'] == 13


def test_catalog_rejects_conflicts_and_bad_columns(tmp_path):
    path = tmp_path / 'movies.dat'
    path.write_text('1::Original::Drama\n1::Conflict::Comedy\n2::Title::Drama::EXTRA\n3::Title::UnknownGenre')
    records, anomalies = catalog(path, 'movie')
    assert records[1]['title'] == 'Original'
    assert 2 not in records
    assert records[3]['genres'] == []
    assert {a['reason'] for a in anomalies} == {'conflicting_id', 'column_count', 'invalid_genre'}


def test_six_algorithms_and_evidence(kg):
    parameters = GraphRequest(user_id=1, topic='Drama', min_support=1, n_clusters=2).model_dump()
    for kind in ('recommendation', 'mining', 'link-analysis'):
        result = run(kg, kind, parameters)
        assert len(result['results']) == 2
        assert result['kg_version'] == kg['kg_version']
        json.dumps(result, allow_nan=False)
        if kind == 'recommendation':
            for algorithm in result['results']:
                assert {r['movie_id'] for r in algorithm['ranking']} == {6, 7, 8}
                assert all(e['movie_id'] <= 5 for r in algorithm['ranking'] for e in r['evidence'])
        if kind == 'link-analysis':
            assert all(abs(r['metrics']['score_sum'] - 1) < 1e-8 for r in result['results'])


def test_projection_and_failure_states(kg):
    graph = projection(kg, 1)
    assert not list(__import__('networkx').selfloop_edges(graph))
    assert graph[1][2]['support'] == 2
    parameters = GraphRequest(user_id=999, min_support=1).model_dump()
    with pytest.raises(ValueError, match='UNKNOWN_USER'):
        run(kg, 'recommendation', parameters)
    with pytest.raises(ValueError, match='EMPTY_TOPIC_SEEDS'):
        run(kg, 'link-analysis', parameters | {'algorithm': 'topic_pagerank', 'topic': 'unknown'})
    with pytest.raises(ValueError, match='NO_EFFECTIVE_CONNECTIONS'):
        run(kg, 'mining', parameters | {'min_support': 100})


def test_projection_requires_both_support_and_similarity_and_versions_them():
    from backend.graph.core import fingerprint, scoped_projection
    histories = {1: list(range(1, 51)),
                 2: list(range(1, 11)) + list(range(51, 91)),
                 3: list(range(1, 10)) + list(range(91, 132)),
                 4: list(range(1, 11)) + list(range(132, 222))}
    kg = {'kg_version': 'threshold-test',
          'movies': {str(mid): {'genres': ['Drama']} for mid in histories},
          'ratings': [[user, mid, 5, 1] for mid, users in histories.items() for user in users]}
    request = GraphRequest()
    assert (request.min_support, request.min_similarity) == (10, .2)
    graph = projection(kg)
    assert graph[1][2] == {'weight': .2, 'support': 10}  # Both exact boundaries are inclusive.
    assert not graph.has_edge(1, 3)  # Only nine shared users.
    assert not graph.has_edge(1, 4)  # Ten shared users, but similarity below .2.
    assert projection(kg, 10, 0).has_edge(1, 4)
    assert not projection(kg, 10, 0).has_edge(1, 3)
    assert projection(kg, 9, 0).has_edge(1, 3)
    changed = scoped_projection(kg, 'mining', request.model_dump() | {'min_similarity': .21}, graph)
    assert not changed.has_edge(1, 2)
    assert changed.graph['projection_version'] != graph.graph['projection_version']
    assert graph.has_edge(1, 2)  # Rebuilding does not mutate the supplied projection.
    legacy = scoped_projection(kg, 'mining', {'min_support': 5})
    assert legacy.graph['projection_version'] == 'proj-' + fingerprint(['threshold-test', 'corating-cosine-v1', 5])
    assert legacy.has_edge(1, 3)
    for invalid in (-.1, 1.1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            GraphRequest(min_similarity=invalid)


def test_representative_subgraph_covers_communities_and_preserves_real_edges():
    import copy
    import networkx as nx
    from backend.graph.core import community_subgraph

    graph, communities = nx.Graph(), []
    for index, size in enumerate((14, 12, 10, 8, 2, 1)):
        movies = list(range(100 * (index + 1), 100 * (index + 1) + size))
        graph.add_nodes_from(movies)
        graph.add_weighted_edges_from((movies[-1], n, 2) for n in movies[:-1])
        communities.append({'community_id': index, 'movies': movies})
    # External popularity must not change ranking by INTERNAL connection strength.
    graph.add_edge(100, 200, weight=100, support=17)
    graph.add_node(999)
    before = copy.deepcopy((nx.node_link_data(graph), communities))
    sample = community_subgraph(graph, communities)
    nodes = set(sample['nodes'])
    assert len(sample['nodes']) == len(nodes) == 30
    assert [len(nodes & set(c['movies'])) for c in communities] == [7, 7, 7, 7, 2, 0]
    assert sample['nodes'][:5] == [113, 211, 309, 407, 500]
    expected_edges = {(min(a, b), max(a, b)): d for a, b, d in graph.subgraph(nodes).edges(data=True)}
    assert {(e['source'], e['target']): {k: v for k, v in e.items() if k not in ('source', 'target')}
            for e in sample['edges']} == expected_edges
    assert any(e['source'] == 100 and e['target'] == 200 and e['support'] == 17 for e in sample['edges'])
    assert sample['sampling']['selected_community_ids'] == [0, 1, 2, 3, 4]
    assert sample['sampling']['total_nodes'] == len(graph)
    assert sample['sampling']['total_communities'] == 6
    assert (nx.node_link_data(graph), communities) == before
    reversed_graph = nx.Graph()
    reversed_graph.add_nodes_from(reversed(list(graph)))
    reversed_graph.add_edges_from(reversed(list(graph.edges(data=True))))
    assert community_subgraph(reversed_graph, list(reversed(communities))) == sample
    small = community_subgraph(graph, communities[-2:])
    assert set(small['nodes']) == {500, 501, 600}
    assert community_subgraph(nx.Graph(), [])['nodes'] == []


def test_display_sampling_does_not_change_community_results_or_metrics(kg, monkeypatch):
    parameters = GraphRequest(min_support=1, n_clusters=2).model_dump()
    with monkeypatch.context() as context:
        context.setattr('backend.graph.core.community_subgraph', lambda *args: {'nodes': [], 'edges': []})
        baseline = run(kg, 'mining', parameters)
    result = run(kg, 'mining', parameters)
    for expected, actual in zip(baseline['results'], result['results']):
        assert actual['communities'] == expected['communities']
        assert actual['metrics'] == expected['metrics']
        assert actual['isolates'] == expected['isolates']
        assert len(actual['subgraph']['nodes']) == 8
        assert actual['subgraph']['sampling']['total_communities'] == len(actual['communities'])


@pytest.fixture
def mixed_kg(kg):
    for mid in ('1', '2', '3', '6', '7'):
        kg['movies'][mid]['genres'].append('Action')
    return kg


def test_mining_scope_is_induced_shared_and_does_not_mutate(mixed_kg):
    from backend.graph.core import scoped_projection
    before = json.dumps(mixed_kg, sort_keys=True)
    graph = projection(mixed_kg, 1)
    version = graph.graph['projection_version']
    p = GraphRequest(min_support=1, n_clusters=2).model_dump()
    all_result = run(mixed_kg, 'mining', p, graph)
    scoped = p | {'analysis_scope': 'genre', 'scope_genre': 'Action'}
    result = run(mixed_kg, 'mining', scoped, graph)
    expected = {1, 2, 3, 6, 7}
    assert len(all_result['results']) == len(result['results']) == 2
    assert result['analysis_scope'] == {'kind': 'genre', 'genre': 'Action', 'movie_count': 5}
    assert result['graph_stats'] == {'nodes': 5, 'edges': 10}
    for algorithm in result['results']:
        assert {m for c in algorithm['communities'] for m in c['movies']} == expected
        assert set(algorithm['subgraph']['nodes']) == expected
    assert result['projection_version'] != all_result['projection_version'] == version
    filtered = scoped_projection(mixed_kg, 'mining', scoped, graph)
    assert run(mixed_kg, 'mining', scoped, filtered)['projection_version'] == result['projection_version']
    assert len(graph) == 8 and graph.graph['projection_version'] == version
    assert json.dumps(mixed_kg, sort_keys=True) == before
    assert GraphRequest(scope_genre='Action').scope_genre is None
    for invalid in ({'scope_genre': None}, {'scope_genre': 'Unknown'}, {'analysis_scope': 'invalid'}):
        with pytest.raises(ValueError, match='范围'):
            run(mixed_kg, 'mining', scoped | invalid)
        with pytest.raises(ValueError):
            GraphRequest.model_validate(scoped | invalid)
    with pytest.raises(ValueError, match='没有电影'):
        run(mixed_kg, 'mining', scoped | {'scope_genre': 'Western'})
    with pytest.raises(ValueError, match='没有有效边'):
        run(mixed_kg, 'mining', scoped | {'min_support': 100})
    with pytest.raises(ValueError, match='必须小于.*节点数'):
        run(mixed_kg, 'mining', scoped | {'n_clusters': 5})
    for kind in ('recommendation', 'link-analysis'):
        other = run(mixed_kg, kind, scoped | {'user_id': 1, 'topic': 'Drama'})
        assert other['graph_stats']['nodes'] == 8
        assert other['projection_version'] == version


def test_tasks_pin_graph_and_reject_tampered_artifacts(tmp_path, monkeypatch, kg):
    from sqlalchemy.orm import Session
    from backend.db import Base, make_engine
    from backend.models import AnalysisTask, TaskStatus
    from backend.graph.service import create, execute
    monkeypatch.setenv('ARTIFACT_DIR', str(tmp_path))
    engine = make_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        for kind in ('recommendation', 'mining', 'link-analysis'):
            with pytest.raises(ValueError, match='KG_NOT_READY'):
                create(session, kind, GraphRequest(user_id=1))
        build_task = AnalysisTask(task_type='graph_build', status=TaskStatus.SUCCESS, input_path='',
                                  input_data_version='test-clean', output_version=kg['kg_version'], result={})
        session.add(build_task); session.commit()
        directory = tmp_path / 'graph' / build_task.id
        directory.mkdir(parents=True)
        (directory / 'result.json').write_text(json.dumps(kg), encoding='utf-8')
        created = create(session, 'recommendation', GraphRequest(user_id=1, min_support=1))
        task = session.get(AnalysisTask, created['id'])
        assert task.parameters['kg_id'] == build_task.id
        execute(session, task)
        assert task.status == TaskStatus.SUCCESS
        assert task.result['kg_version'] == kg['kg_version']
        kg['ratings'][0][2] = 1
        (directory / 'result.json').write_text(json.dumps(kg), encoding='utf-8')
        created = create(session, 'mining', GraphRequest())
        task = session.get(AnalysisTask, created['id'])
        execute(session, task)
        assert task.status == TaskStatus.FAILED
        assert 'VERSION_MISMATCH' in task.error
    engine.dispose()


def test_browse_real_relations_filters_and_version(tmp_path, monkeypatch, kg):
    from sqlalchemy.orm import Session
    from backend.db import Base, make_engine
    from backend.models import AnalysisTask, TaskStatus
    from backend.graph.browse import neighborhood
    monkeypatch.setenv('ARTIFACT_DIR', str(tmp_path))
    engine = make_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        task = AnalysisTask(task_type='graph_build', status=TaskStatus.SUCCESS, input_path='clean.dat',
                            input_data_version='test-clean', output_version=kg['kg_version'])
        session.add(task); session.commit()
        path = tmp_path / 'graph' / task.id / 'result.json'
        path.parent.mkdir(parents=True); path.write_text(json.dumps(kg), encoding='utf-8')
        graph = neighborhood(session, task.id, 'user', '1', 30, 4)
        assert {n['kind'] for n in graph['nodes']} == {'user', 'movie', 'genre'}
        assert graph['kg_version'] == kg['kg_version']
        rated = [e for e in graph['edges'] if e['relation'] == 'RATED']
        assert len(rated) == 5
        assert all(e['rating'] == 5 and e['timestamp'] < 50 for e in rated)
        assert all(e['input_path'] == 'clean.dat' for e in rated)
        ids = {n['id'] for n in graph['nodes']}
        assert all(e['source'] in ids and e['target'] in ids for e in graph['edges'])
        assert neighborhood(session, task.id, 'movie', 'Movie 1')['focus'] == 'movie:1'
        assert neighborhood(session, task.id, 'genre', 'Drama')['focus'] == 'genre:Drama'
        assert len(neighborhood(session, task.id, 'user', '2', 10)['nodes']) <= 10
        with pytest.raises(ValueError, match='UNKNOWN_USER'):
            neighborhood(session, task.id, 'user', '999')
        with pytest.raises(ValueError, match='EMPTY_TOPIC_SEEDS'):
            neighborhood(session, task.id, 'genre', 'FakeGenre')
    engine.dispose()


def test_chat_graph_commands_with_context(tmp_path, monkeypatch):
    from sqlalchemy.orm import Session
    from backend.db import Base, make_engine
    from backend.models import AnalysisTask, TaskStatus
    from backend.schemas import AgentMessage
    from backend.agent import route
    from backend.analysis.service import work_analysis_once
    engine = make_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        kg_task = AnalysisTask(task_type='graph_build', status=TaskStatus.SUCCESS, input_path='', input_data_version='clean')
        session.add(kg_task); session.commit()
        _, first = route(session, AgentMessage(message='为用户 1 推荐10部电影，排除恐怖片'))
        assert first['parameters']['exclude_genres'] == ['Horror']
        assert first['parameters']['top_n'] == 10
        _, second = route(session, AgentMessage(message='发现电影社区，3个社区', task_id=first['id']))
        assert second['id'] != first['id']
        assert second['parameters']['n_clusters'] == 3
        assert second['parameters']['target_task'] == 'mining'
        _, third = route(session, AgentMessage(message='分析电影节点重要性，主题 Comedy', task_id=second['id']))
        assert third['parameters']['topic'] == 'Comedy'
        assert third['parameters']['target_task'] == 'link-analysis'
        assert work_analysis_once(session) is None
    engine.dispose()
