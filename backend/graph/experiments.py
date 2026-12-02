import time
import tracemalloc
import numpy as np
from backend.analysis.dataset import load_dataset
from backend.graph.core import fingerprint, run, scoped_projection
from backend.graph.evaluation import evaluate


def experiment(session, kg_task, kg, phase, parameters, progress=None):
    dataset = load_dataset(kg_task.input_path, session=session)
    if (dataset.input_data_version != kg['source']['input_data_version'] or dataset.t1 != kg['source']['t1'] or
            dataset.t2 != kg['source']['t2'] or not np.array_equal(dataset.train, np.asarray(kg['ratings']))):
        raise ValueError('VERSION_MISMATCH: 原评分或时间边界已改变')
    p = dict(parameters)
    p.setdefault('min_similarity', 0)  # Historical configurations had no strength cutoff.
    p['evaluation_split'] = 'test' if phase == 'test' else 'validation'
    rows = dataset.test if phase == 'test' else dataset.validation
    grid = p.get('grid') or ([{'min_support': m} for m in (10, 20, 30)] if phase == 'tuning' else [{}])
    if any(set(c) - {'algorithm', 'min_support', 'min_similarity', 'n_clusters', 'resolution', 'alpha'} for c in grid):
        raise ValueError('调参不能更改评价队列或版本')
    from backend.graph.service import GraphRequest
    trace, best, best_key = [], None, None
    started = time.perf_counter(); tracemalloc.start()
    graph, projection_key = None, None
    try:
        for index, override in enumerate(grid):
            if progress:
                progress(f'evaluating_configuration_{index + 1}_of_{len(grid)}')
            begin = time.perf_counter()
            try:
                config = GraphRequest.model_validate(p | override).model_dump() | {'evaluation_split': p['evaluation_split']}
                if p['target_task'] == 'recommendation' and config['user_id'] is None:
                    from collections import Counter
                    counts = Counter(int(r[0]) for r in kg['ratings'] if r[2] >= 4)
                    candidates = sorted(u for u, count in counts.items() if count >= 5)
                    if not candidates:
                        raise ValueError('INSUFFICIENT_HISTORY')
                    config['user_id'] = candidates[0]
                ranking_config = config | ({'top_n': len(kg['movies'])} if p['target_task'] == 'link-analysis' else {})
                key = (config['min_support'], config['min_similarity'])
                if projection_key != key:
                    graph = None
                    import gc
                    gc.collect()
                    graph = scoped_projection(kg, p['target_task'], config)
                    projection_key = key
                result = run(kg, p['target_task'], ranking_config, graph)
                evaluation = evaluate(kg, result, rows, config, graph)
                result.update(parameters=config, evaluation=evaluation, evaluation_status=evaluation['status'],
                              limitations=['固定训练图谱；评价期评分未加入关系。', '用户属性为自填，未经核验。'])
                scored = []
                for algorithm, scores in zip(result['results'], evaluation['algorithms']):
                    score = algorithm['metrics'].get('modularity') if p['target_task'] == 'mining' else scores['metrics'].get('ndcg')
                    if score is not None:
                        scored.append((float(score), algorithm['algorithm']))
                    algorithm['evaluation_metrics'] = scores['metrics']
                    if 'ranking' in algorithm:
                        algorithm['ranking'] = algorithm['ranking'][:config['top_n']]
                entry = {'index': index, 'parameters': override, 'status': evaluation['status'], 'evaluation': evaluation,
                         'elapsed_seconds': time.perf_counter() - begin}
                if scored:
                    score, algorithm = sorted(scored, key=lambda v: (-v[0], v[1]))[0]
                    key = (-score, fingerprint(config | {'algorithm': algorithm}))
                    entry.update(score=score, selected_algorithm=algorithm)
                    if best_key is None or key < best_key:
                        best_key, best = key, result
                        best['selected_config'] = config | {'algorithm': algorithm, 'grid': []}
                trace.append(entry)
            except (ValueError, RuntimeError) as exc:
                trace.append({'index': index, 'parameters': override, 'status': 'failed', 'error': str(exc), 'elapsed_seconds': time.perf_counter() - begin})
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if best is None:
        return {'kg_version': kg['kg_version'], 'results': [], 'evaluation_status': 'NO_VALID_CONFIGURATION', 'search_log': trace, 'phase': phase, 'parameters': p, 'selection_reason': '没有有效评价配置，不能冻结。'}
    best.update(phase=phase, search_log=trace,
                selection_reason='验证 NDCG 最大化（社区采用模块度），参数指纹打破并列。' if phase != 'test' else '使用冻结配置，未按测试结果改参。',
                resources={'elapsed_seconds': time.perf_counter() - started, 'python_peak_allocated_mb': peak / 1024**2,
                           'memory_scope': 'Python allocations; excludes untracked native arrays and system RSS'})
    return best
