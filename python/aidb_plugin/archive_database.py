"""Run the write boundary in the installed AIDB environment."""
import json
import os
from pathlib import Path
import sys


def same_frame_candidates(workspace, intended):
    expected_source = intended['source_metadata']['vasp_facts']['source']
    hashes = expected_source['sha256']
    submitted = expected_source.get('submitted_inputs')
    verified = []
    ambiguous = []
    for candidate in workspace.select_records({}):
        metadata = candidate.source_metadata
        if metadata.get('source_ref'):
            continue
        source = (metadata.get('vasp_facts') or {}).get('source') or {}
        decoded = source.get('sha256') or {}
        files = source.get('file_sha256') or {}
        xml = decoded.get('vasprun.xml') or files.get('vasprun.xml') or metadata.get('sha256')
        outcar = decoded.get('OUTCAR') or files.get('OUTCAR')
        if xml != hashes['vasprun.xml'] or candidate.frame_index not in (None, intended['frame_index']):
            continue
        if submitted and source.get('submitted_inputs') != submitted:
            if not source.get('submitted_inputs'):
                ambiguous.append(candidate)
            continue
        if outcar == hashes.get('OUTCAR') and candidate.frame_index == intended['frame_index']:
            verified.append(candidate)
        elif (hashes.get('OUTCAR') is not None and outcar is None) or candidate.frame_index is None:
            ambiguous.append(candidate)
    return verified, ambiguous


def archive(config_path, ops, run):
    config, _ = ops.workspace_config(config_path, reading=False)
    raw = json.loads((run / 'verified-source.json').read_text(encoding='utf-8'))
    facts = raw['source_metadata']['vasp_facts']
    raw['functional'] = ops.vasp_method(raw['calculation_parameters'])
    pbe_header = raw.pop('pbe_header')
    if not raw['functional'] and pbe_header:
        raw['functional'] = 'PBE'
        facts['method']['functional_evidence'] = 'OUTCAR · 势头 LEXCH=PE；XML 未指定替代泛函'
    elif raw['functional']:
        facts['method']['functional_evidence'] = 'vasprun.xml · 实际运行参数'
    record = ops.normalize_vasp_record(raw, 'local_dft', raw['hubbard_u'])
    intended = ops.stored_details(record)
    ops.write_json(run / 'intended-record.json', intended)
    identity = {'record_id': record.record_id, 'source_id': record.source_id, 'frame_index': record.frame_index}
    ops.write_json(run / 'write-attempt.json', {**identity, 'database': ops.storage_target(config), 'state': 'unverified'})
    phase = 'lookup_failed'
    try:
        storage = ops.open_workspace(config)
        if raw['source_metadata'].get('source_ref'):
            for candidate in storage.select_records({'source_id': record.source_id}):
                if candidate.source_id != record.source_id:
                    continue
                meta = candidate.source_metadata
                for field, failure in [('source_ref', 'source_conflict'), ('domain', 'metadata_conflict'),
                                       ('binding_id', 'stale_binding'), ('sha256', 'source_conflict')]:
                    if meta.get(field) != raw['source_metadata'].get(field):
                        return {'status': failure, **identity, 'message': '任务来源、领域、绑定或双文件指纹发生变化'}
                return {'status': 'existing', **identity, 'record_id': candidate.record_id}
        existing = storage.get_record(record.record_id)
        if existing is not None:
            return {'status': 'existing', **identity}
        verified, ambiguous = ([], []) if raw['source_metadata'].get('source_ref') else same_frame_candidates(storage, intended)
        if len(verified) == 1:
            return {'status': 'existing', **identity, 'record_id': verified[0].record_id,
                    'legacy_identity': True}
        if verified or ambiguous:
            return {'status': 'source_unverified', **identity,
                    'candidate_ids': [candidate.record_id for candidate in verified + ambiguous],
                    'message': '已有记录的来源不能唯一核实，需要检查原记录后再保存'}
        phase = 'write_unverified'
        written = storage.write_record(record, ops.storage_namespace(record), 'local_calculation', 'local_only')
    except Exception as exc:
        return {'status': phase, 'message': str(exc), **identity}
    if written != record.record_id:
        return {'status': 'write_unverified', 'message': 'AIDB 写入回执返回了意外的记录 ID', **identity}
    return {'status': 'saved', **identity}


def main():
    script, config, run = sys.argv[1:]
    sys.path.insert(0, str(Path(script).parent))
    try:
        import aidb_ops
        result = archive(config, aidb_ops, Path(run))
    except Exception as exc:
        result = {'status': 'lookup_failed', 'message': str(exc)}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
