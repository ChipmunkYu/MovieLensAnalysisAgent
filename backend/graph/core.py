from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict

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


def projection(kg, min_support=5):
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
        if count >= min_support:
            graph.add_edge(nodes[a], nodes[b], weight=float(count / (counts[a] * counts[b]) ** .5), support=int(count))
    graph.graph['projection_version'] = 'proj-' + fingerprint([kg['kg_version'], 'corating-cosine-v1', min_support])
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


def run(kg, kind, parameters, graph=None):
    import networkx as nx
    started = time.perf_counter()
    if graph is None:
        graph = projection(kg, parameters['min_support'])
    if not graph.number_of_edges():
        raise ValueError('NO_EFFECTIVE_CONNECTIONS')
    choices = {'recommendation': ['item_item_cf', 'kg_content'], 'mining': ['louvain', 'spectral_kmeans'],
               'link-analysis': ['global_pagerank', 'topic_pagerank']}
    selected = choices[kind] if parameters['algorithm'] == 'all' else [parameters['algorithm']]
    if any(a not in choices[kind] for a in selected):
        raise ValueError('unsupported algorithm')
    results = []
    for algorithm in selected:
        begin = time.perf_counter()
        if kind == 'recommendation':
            result = recommend(kg, graph, algorithm, parameters['user_id'], parameters['top_n'],
                               {'movies': parameters['exclude_movies'], 'genres': parameters['exclude_genres']})
        elif kind == 'link-analysis':
            seeds = [n for n in graph if n in parameters.get('topic_seeds', [])] if parameters.get('topic_kind') == 'community' else [n for n in graph if parameters['topic'] in kg['movies'][str(n)]['genres']]
            if algorithm == 'topic_pagerank' and not seeds:
                raise ValueError('EMPTY_TOPIC_SEEDS: specify a valid genre topic')
            personalization = {n: float(n in seeds) for n in graph} if algorithm == 'topic_pagerank' else None
            try:
                scores = nx.pagerank(graph, alpha=parameters['alpha'], personalization=personalization,
                                     tol=1e-8 / len(graph), max_iter=500, weight='weight')
            except nx.PowerIterationFailedConvergence:
                raise ValueError('NOT_CONVERGED') from None
            ranking = sorted(scores, key=lambda n: (-scores[n], n))[:parameters['top_n']]
            popularity = defaultdict(int)
            for _, mid, rating, _ in kg['ratings']:
                if rating >= 4:
                    popularity[int(mid)] += 1
            baseline = sorted(graph, key=lambda n: (-popularity[n], n))
            ranks = {n: i + 1 for i, n in enumerate(baseline)}
            result = {'status': 'ready', 'ranking': [{'movie_id': n, 'title': kg['movies'][str(n)]['title'], 'score': scores[n], 'popularity_rank': ranks[n], 'rank_difference': ranks[n] - i - 1} for i, n in enumerate(ranking)],
                      'metrics': {'score_sum': sum(scores.values()), 'seed_count': len(seeds) if personalization else len(graph)},
                      'score_meaning': '网络随机游走的稳态访问概率；不代表电影质量或用户喜好'}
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
                    raise ValueError('n_clusters must be smaller than connected node count')
                laplacian = nx.normalized_laplacian_matrix(connected, nodelist=nodes)
                _, vectors = eigsh(laplacian, k=k, which='SM', v0=np.ones(len(nodes)))
                vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
                labels, _ = kmeans(vectors, k)
                communities = [{nodes[i] for i in range(len(nodes)) if labels[i] == label} for label in sorted(set(labels))]
            communities = sorted(communities, key=lambda c: (-len(c), min(c)))
            result = {'status': 'ready', 'communities': [{'community_id': i, 'size': len(c), 'movies': sorted(c),
                       'representatives': sorted(c, key=lambda n: (-connected.degree(n, weight='weight'), n))[:10]} for i, c in enumerate(communities)],
                      'isolates': list(nx.isolates(graph)),
                      'metrics': {'modularity': nx.community.modularity(connected, communities, weight='weight')},
                      'subgraph': {'nodes': sorted(connected)[:30], 'edges': []}}
            sample = set(result['subgraph']['nodes'])
            result['subgraph']['edges'] = [{'source': a, 'target': b, **d} for a,b,d in connected.edges(data=True) if a in sample and b in sample]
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
        results.append(result | {'algorithm': algorithm, 'elapsed_seconds': time.perf_counter() - begin})
    rank_sets = [set(r['movie_id'] for r in a.get('ranking', [])) for a in results]
    comparison = {'intersection_count': len(rank_sets[0] & rank_sets[1]), 'jaccard': len(rank_sets[0] & rank_sets[1]) / len(rank_sets[0] | rank_sets[1]) if rank_sets[0] | rank_sets[1] else None} if len(rank_sets) == 2 else None
    return {'kg_version': kg['kg_version'], 'projection_version': graph.graph['projection_version'], 'comparison': comparison,
            'movie_titles': {str(n): kg['movies'][str(n)]['title'] for n in graph},
            'parameters': parameters, 'results': results, 'elapsed_seconds': time.perf_counter() - started,
            'graph_stats': {'nodes': len(graph), 'edges': graph.number_of_edges()},
            'evaluation_status': 'RESULT_NOT_GENERATED',
            'limitations': ['离线验证与测试评价尚未生成；当前指标仅为图结构或求解诊断。', '用户属性为自愿填写，未经核验。'],
            'provenance': kg['source'], 'coverage': kg['stats']}
