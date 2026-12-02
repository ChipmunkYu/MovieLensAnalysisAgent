"""Run real, persisted graph experiments. No example-data fallback."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.db import init_db, SessionLocal
from backend.graph.service import GraphRequest, create, execute, ready
from backend.models import AnalysisTask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=['recommendation', 'mining', 'link-analysis', 'all'], default='all')
    parser.add_argument('--max-users', type=int, default=20)
    parser.add_argument('--final-test', action='store_true')
    parser.add_argument('--kg-id')
    parser.add_argument('--resume', action='store_true', help='skip completed final-test families for this graph and cohort limit')
    args = parser.parse_args()
    init_db()
    with SessionLocal() as session:
        kg = ready(session, args.kg_id)
        def dispatch(kind, body):
            queued = create(session, kind, body)
            task = execute(session, session.get(AnalysisTask, queued['id']))
            print(json.dumps({'phase': kind, 'task_id': task.id, 'status': task.status.value, 'error': task.error,
                              'evaluation': {k:v for k,v in ((task.result or {}).get('evaluation') or {}).items() if k != 'user_ids'}, 'resources': (task.result or {}).get('resources')}, ensure_ascii=True), flush=True)
            if task.status.value != 'succeeded' or (kind == 'tuning' and not task.result.get('selected_config')):
                raise RuntimeError(f'Experiment failed: {task.id}')
            return task
        kinds = ['recommendation', 'mining', 'link-analysis'] if args.kind == 'all' else [args.kind]
        for kind in kinds:
            key, values = ('resolution', [.5, 1, 2]) if kind == 'mining' else ('alpha', [.8, .9, .95]) if kind == 'link-analysis' else ('min_support', [10, 20, 30])
            if args.resume:
                from sqlalchemy import select
                from backend.models import TaskStatus
                completed = session.scalars(select(AnalysisTask).where(AnalysisTask.task_type == 'graph_test', AnalysisTask.status == TaskStatus.SUCCESS)).all()
                matching = []
                for t in completed:
                    frozen = session.get(AnalysisTask, (t.parameters or {}).get('source_task_id')) if (t.parameters or {}).get('source_task_id') else None
                    tuned = session.get(AnalysisTask, (frozen.parameters or {}).get('source_task_id')) if frozen and (frozen.parameters or {}).get('source_task_id') else None
                    if ((t.parameters or {}).get('kg_id') == kg.id and (t.parameters or {}).get('target_task') == kind and
                            (t.parameters or {}).get('max_users') == args.max_users and (t.parameters or {}).get('top_n') == 10 and
                            (t.parameters or {}).get('topic') == 'Drama' and (t.result or {}).get('evaluation_status') == 'ready' and
                            tuned and (tuned.parameters or {}).get('grid') == [{key: value} for value in values]):
                        matching.append(t)
                if matching:
                    print(json.dumps({'phase':'resume','target_task':kind,'status':'already_completed_no_retest'}),flush=True)
                    continue
            key, values = ('resolution', [.5, 1, 2]) if kind == 'mining' else ('alpha', [.8, .9, .95]) if kind == 'link-analysis' else ('min_support', [10, 20, 30])
            task = dispatch('tuning', GraphRequest(kg_id=kg.id, target_task=kind, max_users=args.max_users,
                                                   topic='Drama', grid=[{key: value} for value in values]))
            if args.final_test:
                frozen = dispatch('freeze', GraphRequest(source_task_id=task.id))
                dispatch('test', GraphRequest(source_task_id=frozen.id))


if __name__ == '__main__':
    main()
