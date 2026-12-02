"""Holdout scoring; evaluation records never become graph edges."""
import math
from collections import Counter, defaultdict
from itertools import combinations

from backend.graph.core import scoped_projection, recommend
import numpy as np


def batch_ranker(kg, graph, algorithm, history, allowed, k):
    """Vectorized exact counterpart of the inference top-20-neighbor formula."""
    import networkx as nx
    nodes = sorted(graph)
    index = {mid: i for i, mid in enumerate(nodes)}
    genres = sorted({g for mid in nodes for g in kg['movies'][str(mid)]['genres']})
    features = np.asarray([[g in kg['movies'][str(mid)]['genres'] for g in genres] for mid in nodes], dtype=float)
    sizes = features.sum(axis=1)
    adjacency = nx.to_scipy_sparse_array(graph, nodelist=nodes, weight='weight', format='csr') if algorithm == 'item_item_cf' else None
    liked = defaultdict(dict)
    for u, m, rating, _ in kg['ratings']:
        if rating >= 4:
            liked[int(u)][int(m)] = rating

    def rank(user):
        seeds = sorted(mid for mid in liked[user] if mid in index)
        if not seeds:
            return []
        columns = [index[mid] for mid in seeds]
        if adjacency is not None:
            weights = adjacency[:, columns].toarray()
        else:
            shared = features @ features[columns].T
            weights = shared / np.maximum(sizes[:, None] + sizes[columns][None, :] - shared, 1)
        order = np.argsort(-weights, axis=1, kind='stable')[:, :20]
        top = np.take_along_axis(weights, order, axis=1)
        ratings = np.asarray([liked[user][mid] - 3 for mid in seeds])
        scores = sum((top[:, i] * ratings[order[:, i]] for i in range(top.shape[1])), np.zeros(len(nodes))) / len(liked[user])
        candidates = [i for i, mid in enumerate(nodes) if mid in allowed and mid not in history[user] and scores[i] > 0]
        candidates.sort(key=lambda i: (-scores[i], nodes[i]))
        return [{'movie_id': nodes[i], 'score': float(scores[i])} for i in candidates[:k]]
    return rank


def ranking_metrics(ranking, positives, k):
    ids = [r['movie_id'] for r in ranking[:k]]
    hits = [int(mid in positives) for mid in ids]
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(positives))))
    return {'precision': sum(hits) / k, 'recall': sum(hits) / len(positives) if positives else 0,
            'ndcg': sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal if ideal else 0}


def evaluate(kg, result, rows, parameters, graph=None):
    kind = parameters.get('target_task', 'recommendation')
    if any('communities' in a for a in result['results']):
        kind = 'mining'
    graph = scoped_projection(kg, kind, parameters, graph)
    history, high = defaultdict(set), Counter()
    popularity = Counter()
    for u, m, rating, _ in kg['ratings']:
        history[int(u)].add(int(m))
        if rating >= 4:
            high[int(u)] += 1; popularity[int(m)] += 1
    allowed = {m for m in graph if m not in parameters['exclude_movies'] and not
               set(kg['movies'][str(m)]['genres']) & set(parameters['exclude_genres'])}
    if kind == 'link-analysis' and parameters.get('topic_kind') == 'movie':
        allowed.discard(parameters['movie_id'])
    positives, raw = defaultdict(set), defaultdict(set)
    for u, m, rating, _ in rows:
        u, m = int(u), int(m)
        if rating >= 4 and m not in history[u]:
            raw[u].add(m)
            if m in allowed:
                positives[u].add(m)
    eligible = sorted(u for u in positives if positives[u] and high[u] >= 5)
    target_user = parameters.get('user_id') if kind == 'link-analysis' and parameters.get('topic_kind') == 'user' else None
    if target_user is not None:
        eligible = [u for u in eligible if u == target_user]
    users = eligible[:parameters['max_users']]
    k = parameters['top_n']
    baseline = sorted(allowed, key=lambda m: (-popularity[m], m))
    output = {'split': parameters.get('evaluation_split', 'validation'), 'k': k,
              'eligible_users': len(eligible), 'evaluated_users': len(users), 'user_ids': users,
              'max_users': parameters['max_users'], 'raw_positive_count': sum(map(len, raw.values())),
              'evaluated_positive_count': sum(len(positives[u]) for u in users),
              'candidate_positive_count': sum(map(len, positives.values())),
              'insufficient_history_users': sum(high[u] < 5 for u in raw),
              'no_candidate_positive_users': sum(not positives[u] for u in raw),
              'status': 'ready' if users else 'NO_ELIGIBLE_USERS', 'algorithms': []}
    if target_user is not None:
        output['cohort_scope'] = 'target_user_only'
        output['target_user_id'] = target_user
    if kind == 'link-analysis' and parameters.get('topic_kind') == 'movie':
        output['interpretation'] = '固定目标电影关联榜的留出评分诊断；不是电影关联真值评价'
    for algorithm in result['results']:
        totals = Counter(); baselines = Counter(); coverage = set()
        communities = {m: c['community_id'] for c in algorithm.get('communities', []) for m in c['movies']}
        pairs = matched = 0
        ranker = batch_ranker(kg, graph, algorithm['algorithm'], history, allowed, k) if algorithm['algorithm'] in ('item_item_cf', 'kg_content') else None
        for user in users:
            if algorithm['algorithm'] in ('item_item_cf', 'kg_content'):
                ranked = ranker(user)
            elif 'ranking' in algorithm:
                candidates = allowed - history[user]
                ranked = [r for r in algorithm['ranking'] if r['movie_id'] in candidates][:k]
            else:
                available = sorted(m for m in positives[user] if m in communities)
                counts = Counter(communities[m] for m in available)
                pairs += len(available) * (len(available) - 1) // 2
                matched += sum(count * (count - 1) // 2 for count in counts.values())
                continue
            totals.update(ranking_metrics(ranked, positives[user], k))
            base = [{'movie_id': m} for m in baseline if m not in history[user]][:k]
            baselines.update(ranking_metrics(base, positives[user], k))
            coverage.update(r['movie_id'] for r in ranked[:k])
        if communities:
            sizes = Counter(communities.values()); n = len(communities)
            chance = sum(s * (s - 1) for s in sizes.values()) / (n * (n - 1)) if n > 1 else 0
            metrics = {'community_pairs': pairs, 'same_community_rate': matched / pairs if pairs else None,
                       'random_pair_baseline': chance, 'community_lift': matched / pairs / chance if pairs and chance else None}
        else:
            metrics = {key: totals[key] / len(users) if users else None for key in ('precision', 'recall', 'ndcg')}
            metrics['catalog_coverage'] = len(coverage) / len(allowed) if allowed else 0
            metrics['popularity_baseline'] = {key: baselines[key] / len(users) if users else None for key in ('precision', 'recall', 'ndcg')}
        output['algorithms'].append({'algorithm': algorithm['algorithm'], 'metrics': metrics})
    return output
