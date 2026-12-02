from __future__ import annotations

import json

from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select, update
from typing import Literal

from backend.analysis.dataset import load_dataset, split_metadata
from backend.analysis.inputs import resolve_analysis_source, metadata_file
from backend.config import artifact_dir, data_version
from backend.graph.core import build, run, fingerprint, analysis_scope
from backend.models import AnalysisTask, GraphTestLock, TaskStatus, now


class GraphRequest(BaseModel):
    target_task: Literal['recommendation', 'mining', 'link-analysis'] = 'recommendation'
    source_task_id: str | None = None
    max_users: int = Field(20, ge=1, le=10000)
    grid: list[dict] = Field(default_factory=list, max_length=12)
    input_path: str | None = None
    kg_id: str | None = None
    algorithm: str = 'all'
    analysis_scope: Literal['all', 'genre'] = 'all'
    scope_genre: str | None = None
    user_id: int | None = Field(None, gt=0)
    movie_id: int | None = Field(None, gt=0)
    topic: str | None = None
    topic_kind: Literal['genre', 'community', 'movie', 'user'] = 'genre'
    community_task_id: str | None = None
    community_id: int = Field(0, ge=0)
    community_algorithm: str = 'louvain'
    topic_seeds: list[int] = Field(default_factory=list)
    top_n: int = Field(10, ge=1, le=100)
    min_support: int = Field(10, ge=1, le=1000)
    min_similarity: float = Field(.2, ge=0, le=1, allow_inf_nan=False)
    n_clusters: int = Field(5, ge=2, le=20)
    resolution: float = Field(1, gt=0, le=10)
    alpha: float = Field(.9, gt=0, lt=1)
    exclude_movies: list[int] = Field(default_factory=list)
    exclude_genres: list[str] = Field(default_factory=list)

    @model_validator(mode='after')
    def validate_scope(self):
        scope = analysis_scope(self.model_dump())
        self.scope_genre = scope['genre']
        if self.topic_kind == 'movie' and self.movie_id is None:
            raise ValueError('电影关联分析需要 movie_id')
        if self.topic_kind == 'user' and self.user_id is None:
            raise ValueError('用户关联分析需要 user_id')
        return self


def snapshot(task):
    return {'id': task.id, 'task_type': task.task_type, 'status': task.status.value, 'stage': task.stage,
            'progress': task.progress, 'error': task.error, 'result': task.result, 'parameters': task.parameters,
            'artifacts': [{'name': a['name'], 'download_url': f'/api/graph/tasks/{task.id}/artifacts/{a["name"]}'} for a in task.artifacts or []]}


def freeze_key(parameters, kg_version):
    config = {k: v for k, v in parameters.items() if k not in ('source_task_id', 'grid', 'evaluation_split', 'kg_id')}
    if config.get('min_similarity') == 0:
        config.pop('min_similarity')  # Same semantics and final-test lock as historical configurations.
    return fingerprint(config | {'kg_version': kg_version})


def ready(session, identifier=None):
    if identifier:
        task = session.get(AnalysisTask, identifier)
    else:
        task = session.scalar(select(AnalysisTask).where(AnalysisTask.task_type == 'graph_build', AnalysisTask.status == TaskStatus.SUCCESS).order_by(AnalysisTask.created_at.desc()))
    if not task or task.task_type != 'graph_build' or task.status != TaskStatus.SUCCESS:
        raise ValueError('KG_NOT_READY: 请先构建并校验知识图谱')
    return task


def create(session, kind, body):
    if kind not in ('build', 'recommendation', 'mining', 'link-analysis', 'validation', 'tuning', 'freeze', 'test'):
        raise ValueError('unsupported graph task')
    parameters = body.model_dump()
    if kind in ('recommendation', 'mining', 'link-analysis'):
        parameters['target_task'] = kind
    if kind in ('freeze', 'test'):
        source = session.get(AnalysisTask, body.source_task_id) if body.source_task_id else None
        required = ('graph_validation', 'graph_tuning') if kind == 'freeze' else ('graph_freeze',)
        if not source or source.status != TaskStatus.SUCCESS or source.task_type not in required:
            raise ValueError('MISSING_DEPENDENCY: 需要成功的验证/调参或冻结任务')
        config = (source.result or {}).get('selected_config')
        if not config:
            raise ValueError('NO_VALID_CONFIGURATION')
        parameters = config | {'source_task_id': source.id, 'grid': []}
    if kind != 'build':
        kg = ready(session, parameters.get('kg_id'))
        parameters['kg_id'] = kg.id
        if kind == 'recommendation' and body.user_id is None:
            raise ValueError('recommendation requires user_id')
    else:
        from backend.agent import latest_clean_input
        parameters['input_path'] = body.input_path or latest_clean_input(session)
        if not parameters['input_path']:
            raise ValueError('MISSING_DEPENDENCY: 需要已登记的成功清洗产物')
    task = AnalysisTask(task_type='graph_' + kind, input_path=parameters.get('input_path') or '', input_data_version='pending', parameters=parameters)
    session.add(task); session.flush()
    if kind == 'test':
        claimed = session.execute(update(GraphTestLock).where(GraphTestLock.freeze_id == freeze_key(parameters, kg.output_version), GraphTestLock.test_task_id.is_(None)).values(test_task_id=task.id))
        if claimed.rowcount != 1:
            session.rollback()
            raise ValueError('TEST_ALREADY_CLAIMED: 此冻结配置已认领过最终测试')
    session.commit(); session.refresh(task)
    return snapshot(task)


def execute(session, task):
    try:
        task.status, task.stage, task.started_at = TaskStatus.RUNNING, 'loading_data', now()
        session.commit()
        parameters = task.parameters
        if task.task_type == 'graph_build':
            source = resolve_analysis_source(task.input_path, session=session)
            if source.version != f'{data_version()}-clean':
                raise ValueError('MISSING_DEPENDENCY: 图谱必须使用已登记的清洗产物')
            dataset = load_dataset(task.input_path, session=session)
            upstream = session.scalars(select(AnalysisTask).where(AnalysisTask.status == TaskStatus.SUCCESS, AnalysisTask.task_type.in_(['classification', 'clustering', 'dimensionality_reduction']))).all()
            compatible = [a for a in upstream if a.input_data_version == source.version and (a.result or {}).get('data_split') == split_metadata(dataset) and a.input_path == task.input_path]
            required = {'classification', 'clustering', 'dimensionality_reduction'}
            if required - {a.task_type for a in compatible}:
                raise ValueError('MISSING_DEPENDENCY: 缺少同一输入与时间边界的迭代二分类、聚类或降维结果')
            compatible = [max((a for a in compatible if a.task_type == kind), key=lambda a: a.created_at) for kind in sorted(required)]
            result = build(dataset, metadata_file(source.metadata, 'movies.dat'), metadata_file(source.metadata, 'users.dat'),
                           [{'task_id': a.id, 'version': a.output_version} for a in compatible])
            from backend.graph.derived import import_derived
            result = import_derived(result, compatible)
            task.input_data_version = source.version
            task.output_version = result['kg_version']
            payload = result
            task.result = {k: v for k, v in result.items() if k not in ('ratings', 'movies', 'users', 'anomalies', 'derived')}
        else:
            kg_task = ready(session, parameters['kg_id'])
            location = artifact_dir() / 'graph' / kg_task.id / 'result.json'
            payload = json.loads(location.read_text(encoding='utf-8'))
            content = {k: v for k, v in payload.items() if k not in ('kg_version', 'validation', 'stats')}
            if 'kg-' + fingerprint(content) != payload.get('kg_version'):
                raise ValueError('VERSION_MISMATCH: 图谱产物内容与登记指纹不一致')
            if payload['kg_version'] != kg_task.output_version or not all(payload['validation'].values()):
                raise ValueError('VERSION_MISMATCH')
            phase = task.task_type.removeprefix('graph_')
            if parameters.get('topic_kind') == 'community':
                community_task = session.get(AnalysisTask, parameters.get('community_task_id')) if parameters.get('community_task_id') else None
                if not community_task or community_task.status != TaskStatus.SUCCESS or (community_task.result or {}).get('kg_version') != payload['kg_version']:
                    raise ValueError('VERSION_MISMATCH: 社区主题必须引用同版本图谱的成功社区任务')
                algorithm = next((a for a in community_task.result.get('results', []) if a['algorithm'] == parameters['community_algorithm']), {})
                community = next((c for c in algorithm.get('communities', []) if c['community_id'] == parameters['community_id']), None)
                if not community:
                    raise ValueError('EMPTY_TOPIC_SEEDS')
                parameters = parameters | {'topic_seeds': community['movies']}
            if phase == 'freeze':
                result = {'kg_version': payload['kg_version'], 'selected_config': {k: v for k, v in parameters.items() if k != 'source_task_id'}, 'phase': 'freeze', 'results': [], 'selection_reason': '已冻结验证配置，最终测试只允许认领一次。'}
                lock_id = freeze_key(parameters, payload['kg_version'])
                if session.get(GraphTestLock, lock_id):
                    raise ValueError('CONFIG_ALREADY_FROZEN: 相同图谱和配置已冻结，不能借新任务重复测试')
                session.add(GraphTestLock(freeze_id=lock_id))
            elif phase in ('validation', 'tuning', 'test'):
                from backend.graph.experiments import experiment
                def progress(stage):
                    task.stage = stage
                    session.commit()
                result = experiment(session, kg_task, payload, phase, parameters, progress)
            else:
                result = run(payload, phase, parameters)
            task.result = payload = result
            task.input_data_version = kg_task.input_data_version
            task.output_version = result.get('projection_version', result['kg_version'])
        directory = artifact_dir() / 'graph' / task.id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'result.json'
        path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        task.artifacts = [{'name': path.name, 'path': str(path), 'size': path.stat().st_size}]
        task.status, task.stage = TaskStatus.SUCCESS, 'publishing'
    except ModuleNotFoundError as exc:
        task.status, task.error = TaskStatus.FAILED, f'MISSING_DEPENDENCY: {exc}'
    except Exception as exc:
        session.rollback()
        task = session.get(AnalysisTask, task.id)
        task.status, task.error = TaskStatus.FAILED, str(exc)
    task.finished_at = now(); session.commit(); session.refresh(task)
    return task


def work_graph_once(session):
    task = session.scalar(select(AnalysisTask).where(AnalysisTask.status == TaskStatus.QUEUED, AnalysisTask.task_type.like('graph_%')).order_by(AnalysisTask.created_at).limit(1))
    return execute(session, task) if task else None
