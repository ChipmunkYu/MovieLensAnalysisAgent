import copy
import json

import networkx as nx
import pytest

from backend.graph.core import run
from backend.graph.service import GraphRequest, create, execute
from backend.graph.summaries import summarize_communities
from backend.models import AnalysisTask, TaskStatus
from backend.tests.test_graph import kg, mixed_kg
from backend.tests.test_graph_experiments import flow


def test_community_statistics_have_explicit_denominators_and_training_ratings():
    kg = {'movies': {'1': {'title': 'First (1995)', 'genres': ['Drama', 'Romance']},
                     '2': {'title': 'Second (1998)', 'genres': ['Drama']},
                     '3': {'title': 'Malformed [20XX]', 'genres': ['Comedy']},
                     '4': {'title': 'Other (2001)', 'genres': ['Comedy']}},
          'ratings': [[1, 1, 5, 1], [2, 1, 4, 2], [1, 2, 1, 3], [1, 4, 5, 4]]}
    before = copy.deepcopy(kg)
    graph = nx.path_graph([1, 2, 3, 4])
    communities = [{'movies': [1, 2, 3]}, {'movies': [4]}]
    method = summarize_communities(kg, graph, communities)
    stats = communities[0]['statistics']
    genres = {r['genre']: r for r in stats['genres']}
    assert genres['Drama']['share'] == pytest.approx(2 / 3)
    assert genres['Drama']['scope_share'] == .5
    assert genres['Drama']['share_difference'] == pytest.approx(1 / 6)
    assert sum(r['share'] for r in stats['genres']) > 1
    assert stats['years'] == {'known_count': 2, 'unknown_count': 1, 'earliest': 1995, 'latest': 1998,
                              'decades': [{'decade': 1990, 'movie_count': 2, 'share': 1.0}]}
    assert stats['ratings'] == {'rating_count': 3, 'unique_user_count': 2, 'rated_movie_count': 2,
                                'mean_rating': 10 / 3, 'high_rating_count': 2, 'high_rating_share': 2 / 3,
                                'mean_ratings_per_movie': 1.0}
    assert '1990 年代' in communities[0]['summary']
    assert '16.7 个百分点' in communities[0]['summary']
    assert method['scope_movie_count'] == 4 and method['rating_split'] == 'train'
    assert kg == before
    json.dumps(communities, allow_nan=False)


@pytest.mark.parametrize('title', ['Movie [20XX]', 'Movie', 'Movie (0000)', 'Movie (9999)',
                                  'Movie (199X)', 'Movie (1995) extra', 'Movie (1800)'])
def test_invalid_years_are_ignored_without_failing_or_inventing_decades(title):
    kg = {'movies': {'1': {'title': title, 'genres': []}}, 'ratings': []}
    communities = [{'movies': [1]}]
    summarize_communities(kg, nx.empty_graph([1]), communities)
    stats = communities[0]['statistics']
    assert stats['years'] == {'known_count': 0, 'unknown_count': 1, 'earliest': None,
                              'latest': None, 'decades': []}
    assert stats['ratings']['mean_rating'] is None
    assert stats['ratings']['high_rating_share'] is None
    assert '年代' not in communities[0]['summary']
    json.dumps(communities, allow_nan=False)


def test_both_algorithms_get_summaries_with_scoped_baseline_and_no_holdout_leak(mixed_kg):
    p = GraphRequest(min_support=1, n_clusters=2, analysis_scope='genre', scope_genre='Action').model_dump()
    result = run(mixed_kg, 'mining', p)
    expected_scope = {1, 2, 3, 6, 7}
    for algorithm in result['results']:
        assert algorithm['community_summary_method']['scope_movie_count'] == 5
        assert sum(c['statistics']['ratings']['rating_count'] for c in algorithm['communities']) == 8
        for community in algorithm['communities']:
            stats = community['statistics']
            assert community['summary']
            assert stats['years']['known_count'] == 0
            assert stats['years']['unknown_count'] == community['size']
            assert all(r['scope_share'] == 1 for r in stats['genres'])
            expected_ratings = [r for r in mixed_kg['ratings'] if int(r[1]) in community['movies']]
            assert stats['ratings']['rating_count'] == len(expected_ratings)
            assert stats['ratings']['high_rating_share'] == 1
            assert set(community['movies']) <= expected_scope


def test_community_task_persists_summary_and_model_receives_statistics(flow, tmp_path, monkeypatch):
    import httpx
    from backend.agent import route
    from backend.schemas import AgentMessage
    from sqlalchemy import func, select
    session, kg_task, _ = flow
    queued = create(session, 'mining', GraphRequest(kg_id=kg_task.id, min_support=1, n_clusters=2))
    task = execute(session, session.get(AnalysisTask, queued['id']))
    assert task.status == TaskStatus.SUCCESS, task.error
    saved = json.loads((tmp_path / 'graph' / task.id / 'result.json').read_text(encoding='utf-8'))
    assert saved == task.result
    assert all(c['summary'] for a in saved['results'] for c in a['communities'])
    for key, value in {'MODEL_API_KEY': 'test', 'MODEL_BASE_URL': 'http://test.invalid', 'MODEL_NAME': 'test'}.items():
        monkeypatch.setenv(key, value)
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs['json'])
        return httpx.Response(200, json={'choices': [{'message': {'content': '根据已登记统计，这个社区以 Drama 为主。'}}]},
                              request=httpx.Request('POST', url))

    monkeypatch.setattr('backend.agent.httpx.post', post)
    count = session.scalar(select(func.count()).select_from(AnalysisTask))
    reply, snapshot = route(session, AgentMessage(message='概括这个圈子的特点和年代', task_id=task.id))
    assert 'Drama' in reply and snapshot['id'] == task.id
    evidence = json.loads(calls[0]['messages'][1]['content'])['saved_evidence']
    for algorithm in evidence['results']:
        assert algorithm['community_summary_method']['rating_split'] == 'train'
        for community in algorithm['communities']:
            assert 'statistics' in community and 'summary' in community
            assert 'movies' not in community
    assert 'tools' not in calls[0]
    assert session.scalar(select(func.count()).select_from(AnalysisTask)) == count
