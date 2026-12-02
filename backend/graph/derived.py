"""Import actual iteration-two artifacts with explicit derived lineage."""
import json
from pathlib import Path

from backend.config import artifact_dir


def import_derived(kg, tasks):
    from backend.graph.core import fingerprint
    derived = []
    for task in sorted(tasks, key=lambda a: a.task_type):
        lineage = {'kind': 'derived', 'task_id': task.id, 'model_version': task.output_version,
                   'input_data_version': task.input_data_version, 't1': kg['source']['t1']}
        if task.task_type == 'clustering':
            item = next((a for a in task.artifacts or [] if a['name'] == 'user-profiles.json'), None)
            if not item:
                raise ValueError('MISSING_DEPENDENCY: user-profiles.json')
            path = Path(item['path']).resolve()
            if not path.is_relative_to((artifact_dir() / 'analysis' / task.id).resolve()):
                raise ValueError('VERSION_MISMATCH: profile path')
            profiles = json.loads(path.read_text(encoding='utf-8'))
            if profiles.get('profile_version') != 'user-profile-v2' or profiles['source_data_version'] != task.input_data_version or profiles['time_boundary'] != task.result['data_split']:
                raise ValueError('VERSION_MISMATCH: profiles')
            for profile in profiles['profiles']:
                if str(profile['user_id']) in kg['users']:
                    derived.append({'relation': 'HAS_PROFILE', 'user_id': profile['user_id'], 'attributes': profile, 'source': lineage | {'profile_version': profiles['profile_version']}})
            for algorithm in task.result['results']:
                for row in algorithm['assignments']:
                    if str(row['user_id']) in kg['users']:
                        derived.append({'relation': 'IN_CLUSTER', **row, 'algorithm': algorithm['algorithm'], 'source': lineage})
        elif task.task_type == 'dimensionality_reduction':
            for algorithm in task.result['results']:
                for row in algorithm['coordinates']:
                    if str(row['user_id']) in kg['users']:
                        derived.append({'relation': 'HAS_EMBEDDING', 'attributes': row, 'user_id': row['user_id'],
                                        'algorithm': algorithm['algorithm'], 'source': lineage})
    kg['derived'] = derived
    kg['stats']['derived_relations'] = len(derived)
    content = {k: v for k, v in kg.items() if k not in ('kg_version', 'stats', 'validation')}
    kg['kg_version'] = 'kg-' + fingerprint(content)
    return kg
