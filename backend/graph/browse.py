"""Bounded neighborhoods of registered, immutable training graphs."""
import json
from collections import Counter
from functools import lru_cache

from backend.config import artifact_dir
from backend.graph.core import fingerprint
from backend.graph.service import ready


@lru_cache(maxsize=2)
def _read(path, modified, size):
    with open(path, encoding='utf-8') as stream:
        kg = json.load(stream)
    content = {k: v for k, v in kg.items() if k not in ('kg_version', 'validation', 'stats')}
    if 'kg-' + fingerprint(content) != kg['kg_version'] or not all(kg['validation'].values()):
        raise ValueError('VERSION_MISMATCH: 图谱内容校验失败')
    return kg


def neighborhood(session, kg_id=None, kind='user', query='', limit=45, min_rating=1):
    task = ready(session, kg_id)
    path = artifact_dir() / 'graph' / task.id / 'result.json'
    stat = path.stat()
    kg = _read(str(path), stat.st_mtime_ns, stat.st_size)
    if kg['kg_version'] != task.output_version:
        raise ValueError('VERSION_MISMATCH')
    counts = Counter(int(r[0]) for r in kg['ratings'] if r[2] >= 4)
    suggested = counts.most_common(1)[0][0] if counts else None
    query = query.strip() or str(suggested or '')
    if kind == 'movie' and query not in kg['movies']:
        matches = [mid for mid, value in kg['movies'].items() if query.casefold() in value['title'].casefold()]
        if matches:
            query = matches[0]
    if kind == 'user' and query not in kg['users']:
        raise ValueError('UNKNOWN_USER: 训练期图谱中没有该用户')
    if kind == 'movie' and query not in kg['movies']:
        raise ValueError('UNKNOWN_MOVIE: 未找到电影 ID 或标题')
    if kind == 'genre' and query not in {g for m in kg['movies'].values() for g in m['genres']}:
        raise ValueError('EMPTY_TOPIC_SEEDS: 未找到该类型')
    nodes, edges = {}, []

    def node(entity, identifier):
        key = f'{entity}:{identifier}'
        if key not in nodes:
            attrs = kg['users'].get(str(identifier), {}) if entity == 'user' else kg['movies'].get(str(identifier), {}) if entity == 'movie' else {'genre': identifier}
            nodes[key] = {'id': key, 'kind': entity, 'entity_id': identifier,
                          'label': f'用户 {identifier}' if entity == 'user' else attrs.get('title', identifier),
                          'attributes': attrs, 'source': kg['source'], 'catalog_sources': kg['catalog_sources']}
            if entity == 'user':
                nodes[key]['attributes'] = dict(attrs) | {'derived': [r for r in kg.get('derived', []) if str(r.get('user_id')) == str(identifier)]}
        return key

    focus = node(kind, query)
    selected = []
    candidates = [r for r in kg['ratings'] if r[2] >= min_rating and
                  ((kind == 'user' and str(int(r[0])) == query) or (kind == 'movie' and str(int(r[1])) == query))]
    candidates.sort(key=lambda r: (-r[2], -r[3], r[0], r[1]))
    for u, m, rating, timestamp in candidates:
        if len(nodes) >= limit - 3:
            break
        a, b = node('user', str(int(u))), node('movie', str(int(m)))
        edges.append({'id': f'rated:{int(u)}:{int(m)}', 'source': a, 'target': b, 'relation': 'RATED', 'rating': rating,
                      'timestamp': timestamp, 'provenance': kg['source'], 'input_path': task.input_path})
        selected.append(str(int(m)))
    if kind == 'genre':
        selected = [mid for mid, movie in kg['movies'].items() if query in movie['genres']][:limit - 1]
    if kind == 'movie':
        selected.append(query)
    for mid in dict.fromkeys(selected):
        for genre in kg['movies'][mid]['genres']:
            needed = int(f'movie:{mid}' not in nodes) + int(f'genre:{genre}' not in nodes)
            if len(nodes) + needed > limit:
                continue
            a, b = node('movie', mid), node('genre', genre)
            edges.append({'id': f'genre:{mid}:{genre}', 'source': a, 'target': b, 'relation': 'HAS_GENRE',
                          'provenance': kg['source'], 'source_line': kg['movies'][mid].get('source_line'),
                          'input_path': kg['catalog_sources']['movies']})
    return {'kg_id': task.id, 'kg_version': kg['kg_version'], 'focus': focus, 'nodes': list(nodes.values()), 'edges': edges,
            'stats': kg['stats'], 'suggested_user': suggested, 'source': kg['source'],
            'truncated': len(candidates) > len([e for e in edges if e['relation'] == 'RATED']) or (kind == 'genre' and len(selected) >= limit - 1)}
