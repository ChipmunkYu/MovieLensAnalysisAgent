from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from itertools import islice, zip_longest

import numpy as np

GENRES = set("Action Adventure Animation Children's Comedy Crime Documentary Drama Fantasy Film-Noir Horror Musical Mystery Romance Sci-Fi Thriller War Western".split())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:16]


def catalog(path, kind):
    records, anomalies = {}, []
    for number, line in enumerate(path.read_text(encoding='iso-8859-1').splitlines(), 1):
        fields = line.split('::')
        try:
            if len(fields) != (3 if kind == 'movie' else 5):
                raise ValueError('column_count')
            identifier = int(fields[0])
            if identifier <= 0:
                raise ValueError('invalid_id')
            if kind == 'movie':
                genres = sorted(set(fields[2].split('|')) & GENRES)
                record = {'title': fields[1], 'genres': genres}
                if not fields[1].strip() or fields[1].startswith('Conflicting title for'):
                    raise ValueError('invalid_title')
                if set(fields[2].split('|')) - GENRES:
                    anomalies.append({'line': number, 'reason': 'invalid_genre'})
            else:
                if fields[1] not in ('M', 'F') or int(fields[2]) not in (1,18,25,35,45,50,56) or not 0 <= int(fields[3]) <= 20:
                    raise ValueError('invalid_user_attributes')
                record = dict(zip(('gender', 'age', 'occupation', 'zip'), fields[1:]))
            if identifier in records:
                raise ValueError('duplicate_id' if record == records[identifier] else 'conflicting_id')
            records[identifier] = record | {'source_line': number}
        except ValueError as exc:
            anomalies.append({'line': number, 'reason': str(exc)})
    return records, anomalies


def build(dataset, movies, users, dependencies):
    train = dataset.train.tolist()
    if not train:
        raise ValueError('KG_VALIDATION_FAILED: empty training data')
    movie_catalog, movie_anomalies = catalog(movies, 'movie')
    user_catalog, user_anomalies = catalog(users, 'user')
    movie_ids = sorted({int(row[1]) for row in train})
    user_ids = sorted({int(row[0]) for row in train})
    source = {'input_data_version': dataset.input_data_version, 't1': dataset.t1, 't2': dataset.t2,
              'boundary_source': dataset.boundary_source, 'split': 'train', 'kind': 'observed'}
    graph = {'source': source, 'ratings': train,
             'movies': {str(mid): movie_catalog.get(mid, {'title': str(mid), 'genres': []}) for mid in movie_ids},
             'users': {str(uid): user_catalog.get(uid, {}) for uid in user_ids},
             'dependencies': dependencies,
             'catalog_sources': {'movies': str(movies), 'users': str(users)},
             'anomalies': {'movies': movie_anomalies, 'users': user_anomalies}}
    # The fingerprint includes actual records, catalogs, cutoffs and upstream lineage.
    graph['kg_version'] = 'kg-' + fingerprint(graph)
    graph['validation'] = {'training_only': all(row[3] < dataset.t1 for row in train),
                           'unique_ratings': len(train) == len({(r[0], r[1]) for r in train}),
                           'valid_ratings': all(1 <= r[2] <= 5 for r in train),
                           'endpoints_exist': all(str(int(r[0])) in graph['users'] and str(int(r[1])) in graph['movies'] for r in train)}
    if not all(graph['validation'].values()):
        raise ValueError('KG_VALIDATION_FAILED')
    graph['stats'] = {'users': len(user_ids), 'movies': len(movie_ids),
                      'genres': len({g for m in graph['movies'].values() for g in m['genres']}),
                      'rated_relations': len(train), 'genre_relations': sum(len(m['genres']) for m in graph['movies'].values()),
                      'excluded_movies': sum(mid not in movie_catalog for mid in movie_ids),
                      'missing_user_metadata': sum(uid not in user_catalog for uid in user_ids)}
    return graph


def projection(kg, min_support=10, min_similarity=.2):
    import networkx as nx
    graph = nx.Graph()
    graph.add_nodes_from(int(mid) for mid, movie in kg['movies'].items() if movie['genres'])
    histories = defaultdict(set)
    for user, movie, rating, _ in kg['ratings']:
        if rating >= 4 and int(movie) in graph:
            histories[int(user)].add(int(movie))
    from scipy.sparse import csr_matrix, triu
    nodes = sorted(graph)
    positions = {n: i for i, n in enumerate(nodes)}
    rows, columns = [], []
    for index, history in enumerate(histories.values()):
        for movie in history:
            rows.append(index); columns.append(positions[movie])
    matrix = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(histories), len(nodes)))
    counts = np.asarray(matrix.sum(axis=0)).ravel()
    support = triu(matrix.T @ matrix, k=1).tocoo()
    for a, b, count in zip(support.row, support.col, support.data):
        weight = float(count / (counts[a] * counts[b]) ** .5)
        if count >= min_support and weight >= min_similarity:
            graph.add_edge(nodes[a], nodes[b], weight=weight, support=int(count))
    version = [kg['kg_version'], 'corating-cosine-v1', min_support]
    # Preserve historical fingerprints when no similarity threshold was applied.
    if min_similarity > 0:
        version = [kg['kg_version'], 'corating-cosine-v2', min_support, min_similarity]
    graph.graph['projection_version'] = 'proj-' + fingerprint(version)
    graph.graph['projection_parameters'] = {'min_support': min_support, 'min_similarity': min_similarity}
    return graph


def recommend(kg, graph, algorithm, user_id, top_n, exclusions):
    if str(user_id) not in kg['users']:
        raise ValueError('UNKNOWN_USER')
    history = {int(m): r for u, m, r, _ in kg['ratings'] if int(u) == user_id}
    liked = {m: r for m, r in history.items() if r >= 4}
    if len(liked) < 5:
        raise ValueError('INSUFFICIENT_HISTORY: at least 5 high ratings required')
    rows = []
    for movie in graph:
        metadata = kg['movies'][str(movie)]
        if movie in history or movie in exclusions['movies'] or set(metadata['genres']) & set(exclusions['genres']):
            continue
        evidence = []
        for seed, rating in liked.items():
            if algorithm == 'item_item_cf':
                edge = graph.get_edge_data(movie, seed)
                if edge:
                    evidence.append({'movie_id': seed, 'rating': rating, **edge})
            else:
                shared = sorted(set(metadata['genres']) & set(kg['movies'][str(seed)]['genres']))
                if shared:
                    union = set(metadata['genres']) | set(kg['movies'][str(seed)]['genres'])
                    evidence.append({'movie_id': seed, 'rating': rating, 'weight': len(shared) / len(union), 'genres': shared})
        evidence.sort(key=lambda e: (-e['weight'], e['movie_id']))
        evidence = evidence[:20]
        if evidence:
            score = sum(e['weight'] * (e['rating'] - 3) for e in evidence) / len(liked)
            rows.append({'movie_id': movie, 'title': metadata['title'], 'score': score, 'evidence': evidence})
    rows.sort(key=lambda r: (-r['score'], r['movie_id']))
    return {'status': 'ready' if len(rows) >= top_n else 'INSUFFICIENT_CANDIDATES', 'ranking': rows[:top_n],
            'metrics': {'candidate_count': len(rows)}, 'score_meaning': '训练期高分历史的相似度加权关联分数'}


def analysis_scope(parameters):
    kind = parameters.get('analysis_scope', 'all')
    genre = parameters.get('scope_genre') if kind == 'genre' else None
    if kind not in ('all', 'genre'):
        raise ValueError('分析范围必须为 all 或 genre')
    if kind == 'genre' and genre not in GENRES:
        raise ValueError('类型分析范围需要有效的 scope_genre 电影类型')
    return {'kind': kind, 'genre': genre}


def scoped_projection(kg, kind, parameters, graph=None):
    scope = analysis_scope(parameters) if kind == 'mining' else {'kind': 'all', 'genre': None}
    # Stored tasks predating this field had no similarity cutoff.
    thresholds = {'min_support': parameters['min_support'], 'min_similarity': parameters.get('min_similarity', 0)}
    matching = graph is not None and graph.graph.get('projection_parameters', thresholds) == thresholds
    if matching and graph.graph.get('analysis_scope', {'kind': 'all', 'genre': None}) == scope:
        return graph
    if not matching or 'analysis_scope' in graph.graph:
        graph = projection(kg, **thresholds)
    if scope['kind'] == 'genre':
        graph = graph.subgraph([n for n in graph if scope['genre'] in kg['movies'][str(n)]['genres']]).copy()
        graph.graph['projection_version'] = 'proj-' + fingerprint([graph.graph['projection_version'], scope])
        graph.graph['analysis_scope'] = scope
    if not len(graph):
        raise ValueError('EMPTY_ANALYSIS_SCOPE: 分析范围内没有电影')
    return graph


def link_context(kg, graph, parameters):
    """Resolve training-only personalization seeds without changing the projection."""
    kind = parameters.get('topic_kind', 'genre')
    target = None
    ratings = {}
    if kind == 'movie':
        movie = parameters.get('movie_id')
        if str(movie) not in kg['movies']:
            raise ValueError('UNKNOWN_MOVIE: 目标电影不在当前图谱中')
        target = {'movie_id': movie, 'title': kg['movies'][str(movie)]['title']}
        candidates = {movie}
    elif kind == 'user':
        user = parameters.get('user_id')
        if str(user) not in kg['users']:
            raise ValueError('UNKNOWN_USER: 目标用户不在当前图谱中')
        target = {'user_id': user}
        ratings = {int(m): r for u, m, r, _ in kg['ratings'] if int(u) == user and r >= 4}
        candidates = set(ratings)
        if not candidates:
            raise ValueError('INSUFFICIENT_HISTORY: 用户没有训练期评分不低于4分的电影')
    elif kind == 'community':
        candidates = set(parameters.get('topic_seeds', []))
    elif kind == 'genre':
        candidates = {n for n in graph if parameters.get('topic') in kg['movies'][str(n)]['genres']}
    else:
        raise ValueError('unsupported topic_kind')
    seeds = sorted(n for n in candidates if n in graph and (kind not in ('movie', 'user') or graph.degree(n) > 0))
    if not seeds:
        if kind in ('movie', 'user'):
            raise ValueError('NO_EFFECTIVE_CONNECTIONS: 目标电影或用户高分历史在当前投影中没有有效连接')
        raise ValueError('EMPTY_TOPIC_SEEDS: specify a valid genre or community topic')
    return {'kind': kind, 'target': target, 'seed_count': len(seeds),
            'seed_movies': [{'movie_id': n, 'title': kg['movies'][str(n)]['title'],
                             'weight': 1 / len(seeds), **({'rating': ratings[n]} if kind == 'user' else {})} for n in seeds],
            'excluded_seed_count': len(candidates) - len(seeds),
            'seed_rule': '训练期评分 >= 4 且在当前投影有连接，出发点等权' if kind == 'user' else '出发电影等权',
            'history_split': 'train'}


def community_subgraph(graph, communities):
    """Display up to five large communities, without changing analysis results."""
    selected = sorted(communities, key=lambda c: (-len(c['movies']), min(c['movies'])))[:5]
    ranked = []
    for community in selected:
        strengths = dict(graph.subgraph(community['movies']).degree(weight='weight'))
        ranked.append(sorted(community['movies'], key=lambda n: (-strengths[n], n)))
    # Round-robin shares the budget; small communities release their unused places.
    nodes = list(islice((n for row in zip_longest(*ranked) for n in row if n is not None), 30))
    edges = [{'source': min(a, b), 'target': max(a, b), **data}
             for a, b, data in graph.subgraph(nodes).edges(data=True)]
    edges.sort(key=lambda edge: (edge['source'], edge['target']))
    return {'nodes': nodes, 'edges': edges,
            'sampling': {'method': '优先选规模最大的最多5个社区，按社区内加权连接强度降序轮流取样，最多30个节点；同分按电影ID升序。连线保留入选节点间的全部真实关系，含跨社区关系。',
                         'total_nodes': len(graph), 'total_communities': len(communities),
                         'selected_community_ids': [c['community_id'] for c in selected],
                         'node_limit': 30, 'community_limit': 5}}


def run(kg, kind, parameters, graph=None):
    import networkx as nx
    started = time.perf_counter()
    graph = scoped_projection(kg, kind, parameters, graph)
    if not graph.number_of_edges():
        raise ValueError('NO_EFFECTIVE_CONNECTIONS: 分析范围内没有有效边，请降低最小支持度或扩大范围')
    choices = {'recommendation': ['item_item_cf', 'kg_content'], 'mining': ['louvain', 'spectral_kmeans'],
               'link-analysis': ['global_pagerank', 'topic_pagerank']}
    selected = choices[kind] if parameters['algorithm'] == 'all' else [parameters['algorithm']]
    if any(a not in choices[kind] for a in selected):
        raise ValueError('unsupported algorithm')
    context = link_context(kg, graph, parameters) if kind == 'link-analysis' and (
        'topic_pagerank' in selected or parameters.get('topic_kind') in ('movie', 'user')) else None
    seeds = {m['movie_id'] for m in context['seed_movies']} if context else set()
    related = set()
    if context and context['kind'] in ('movie', 'user'):
        for component in nx.connected_components(graph):
            if seeds & component:
                related.update(component)
    results = []
    for algorithm in selected:
        begin = time.perf_counter()
        if kind == 'recommendation':
            result = recommend(kg, graph, algorithm, parameters['user_id'], parameters['top_n'],
                               {'movies': parameters['exclude_movies'], 'genres': parameters['exclude_genres']})
        elif kind == 'link-analysis':
            personalization = {n: float(n in seeds) for n in graph} if algorithm == 'topic_pagerank' else None
            try:
                scores = nx.pagerank(graph, alpha=parameters['alpha'], personalization=personalization,
                                     tol=1e-8 / len(graph), max_iter=500, weight='weight')
            except nx.PowerIterationFailedConvergence:
                raise ValueError('NOT_CONVERGED') from None
            candidates = set(graph)
            if personalization and related:
                candidates &= related
            if context and context['kind'] == 'movie':
                candidates.discard(parameters['movie_id'])
            ranking = sorted(candidates, key=lambda n: (-scores[n], n))[:parameters['top_n']]
            popularity = defaultdict(int)
            for _, mid, rating, _ in kg['ratings']:
                if rating >= 4:
                    popularity[int(mid)] += 1
            baseline = sorted(graph, key=lambda n: (-popularity[n], n))
            ranks = {n: i + 1 for i, n in enumerate(baseline)}
            result = {'status': 'ready', 'ranking': [{'movie_id': n, 'title': kg['movies'][str(n)]['title'], 'score': scores[n], 'popularity_rank': ranks[n], 'rank_difference': ranks[n] - i - 1} for i, n in enumerate(ranking)],
                      'metrics': {'score_sum': sum(scores.values()), 'seed_count': len(seeds) if personalization else len(graph), 'candidate_count': len(candidates)},
                      'ranking_role': 'target_association' if personalization and related else 'topic_importance' if personalization else 'global_reference',
                      'candidate_rule': ('仅返回出发点可达的电影' if personalization and related else '全图电影') +
                                        ('；排除目标电影本身' if context and context['kind'] == 'movie' else '') +
                                        ('；保留并标记训练期已看电影' if context and context['kind'] == 'user' else ''),
                      'score_meaning': ('从指定出发电影重启的随机游走稳态访问概率' if personalization else '全网随机游走的稳态访问概率，不随目标改变') + '；不代表电影质量或用户喜好'}
            if context and context['kind'] == 'user':
                seen = {int(m) for u, m, _, _ in kg['ratings'] if int(u) == parameters['user_id']}
                for row in result['ranking']:
                    row['seen_in_training'] = row['movie_id'] in seen
        else:
            connected = graph.subgraph([n for n in graph if graph.degree(n) > 0]).copy()
            if algorithm == 'louvain':
                communities = nx.community.louvain_communities(connected, weight='weight', seed=42, resolution=parameters['resolution'])
            else:
                from scipy.sparse.linalg import eigsh
                from backend.analysis.math_tools import kmeans
                nodes = sorted(connected)
                k = parameters['n_clusters']
                if k >= len(nodes):
                    raise ValueError(f'谱聚类社区数 K={k} 必须小于范围内有连接的节点数 {len(nodes)}')
                laplacian = nx.normalized_laplacian_matrix(connected, nodelist=nodes)
                _, vectors = eigsh(laplacian, k=k, which='SM', v0=np.ones(len(nodes)))
                vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
                labels, _ = kmeans(vectors, k)
                communities = [{nodes[i] for i in range(len(nodes)) if labels[i] == label} for label in sorted(set(labels))]
            communities = sorted(communities, key=lambda c: (-len(c), min(c)))
            result = {'status': 'ready', 'communities': [{'community_id': i, 'size': len(c), 'movies': sorted(c),
                       'representatives': sorted(c, key=lambda n: (-connected.degree(n, weight='weight'), n))[:10]} for i, c in enumerate(communities)],
                      'isolates': list(nx.isolates(graph)),
                      'metrics': {'modularity': nx.community.modularity(connected, communities, weight='weight')}}
            result['subgraph'] = community_subgraph(graph, result['communities'])
            conductances = []
            volume = sum(dict(connected.degree(weight='weight')).values())
            membership = {n: i for i, community in enumerate(communities) for n in community}
            cuts = defaultdict(float)
            for a, b, data in connected.edges(data=True):
                if membership[a] != membership[b]:
                    cuts[membership[a]] += data['weight']; cuts[membership[b]] += data['weight']
            for i, community in enumerate(communities):
                inside = sum(connected.degree(n, weight='weight') for n in community)
                cut = cuts[i]
                denominator = min(inside, volume - inside)
                conductances.append(cut / denominator if denominator > 0 else None)
            result['metrics']['mean_conductance'] = float(np.mean([v for v in conductances if v is not None])) if any(v is not None for v in conductances) else None
            for community, conductance in zip(result['communities'], conductances):
                community['conductance'] = conductance
            from backend.graph.summaries import summarize_communities
            result['community_summary_method'] = summarize_communities(kg, graph, result['communities'])
        results.append(result | {'algorithm': algorithm, 'elapsed_seconds': time.perf_counter() - begin})
    rank_sets = [set(r['movie_id'] for r in a.get('ranking', [])) for a in results]
    comparison = {'intersection_count': len(rank_sets[0] & rank_sets[1]), 'jaccard': len(rank_sets[0] & rank_sets[1]) / len(rank_sets[0] | rank_sets[1]) if rank_sets[0] | rank_sets[1] else None} if len(rank_sets) == 2 else None
    return {'kg_version': kg['kg_version'], 'projection_version': graph.graph['projection_version'], 'comparison': comparison,
            'projection_parameters': {'min_support': parameters['min_support'], 'min_similarity': parameters.get('min_similarity', 0),
                                      'default_basis': '默认10人及0.2为经验性初始设定，不是公认标准或验证集最优参数。'},
            **({'link_context': context} if context else {}),
            'analysis_scope': (analysis_scope(parameters) if kind == 'mining' else {'kind': 'all', 'genre': None}) | {'movie_count': len(graph)},
            'movie_titles': {str(n): kg['movies'][str(n)]['title'] for n in graph},
            'parameters': parameters, 'results': results, 'elapsed_seconds': time.perf_counter() - started,
            'graph_stats': {'nodes': len(graph), 'edges': graph.number_of_edges()},
            'evaluation_status': 'RESULT_NOT_GENERATED',
            'limitations': ['离线验证与测试评价尚未生成；当前指标仅为图结构或求解诊断。', '用户属性为自愿填写，未经核验。'],
            'provenance': kg['source'], 'coverage': kg['stats']}
