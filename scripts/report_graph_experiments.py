"""Write an auditable report from registered real experiment results."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy import select
from backend.db import SessionLocal
from backend.graph.service import ready
from backend.models import AnalysisTask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='docs/项目文档/迭代三_实验报告.md')
    parser.add_argument('--kg-id')
    args = parser.parse_args()
    with SessionLocal() as session:
        kg = ready(session, args.kg_id)
        lines = ['# 迭代三真实实验记录', '', f'图谱任务：`{kg.id}`；版本：`{kg.output_version}`。', '',
                 '统计只来自数据库登记产物。Python 峰值分配不是系统 RSS；耗时包含图构建、评价及分配追踪开销，不能当作在线请求延迟；缺失指标不填零。', '',
                 '## 图谱', '', '```json', json.dumps(kg.result.get('stats'), ensure_ascii=False, indent=2), '```', '']
        tasks = session.scalars(select(AnalysisTask).where(AnalysisTask.task_type.in_(['graph_validation','graph_tuning','graph_freeze','graph_test'])).order_by(AnalysisTask.created_at)).all()
        for task in tasks:
            if (task.parameters or {}).get('kg_id') != kg.id:
                continue
            result = task.result or {}
            evaluation = result.get('evaluation') or {}
            lines += [f'## {task.task_type} · {task.id}', '', f'状态：{task.status.value}；目标：{(task.parameters or {}).get("target_task")}。', '']
            if task.error:
                lines += [f'失败原因：{task.error}', '']
            if evaluation:
                lines += [f'评价期：{evaluation["split"]}；符合条件 {evaluation["eligible_users"]} 人，实际评价 {evaluation["evaluated_users"]} 人；K={evaluation["k"]}。', '',
                          '| 算法 | 指标 |', '| --- | --- |']
                for algorithm in evaluation.get('algorithms', []):
                    lines += [f'| {algorithm["algorithm"]} | {json.dumps(algorithm["metrics"], ensure_ascii=False)} |']
                lines += ['']
                for algorithm in result.get('results', []):
                    lines += [f'{algorithm["algorithm"]} 的结构/求解指标：`{json.dumps(algorithm.get("metrics"),ensure_ascii=False)}`', '']
            for key in ('selected_config','resources','selection_reason'):
                if key in result:
                    lines += [f'{key}：', '```json', json.dumps(result[key],ensure_ascii=False,indent=2), '```', '']
            if result.get('search_log'):
                lines += ['| 搜索参数 | 状态 | 分数 |', '| --- | --- | --- |']
                lines += [f'| {json.dumps(row["parameters"])} | {row["status"]} | {row.get("score",row.get("error","未生成"))} |' for row in result['search_log']]
                lines += ['']
            lines += [f'实际产物：`data/artifacts/graph/{task.id}/result.json`（以 ARTIFACT_DIR 配置为准）。', '']
        Path(args.output).write_text('\n'.join(lines), encoding='utf-8')
        print(args.output)


if __name__ == '__main__':
    main()
