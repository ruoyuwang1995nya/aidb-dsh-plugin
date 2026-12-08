"""AIDB read boundary. A workspace may contain many independently bound sessions."""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4
from aidb_plugin.facts import record_summary


class AIDBError(RuntimeError):
    def __init__(self, message, status='failed'):
        super().__init__(message)
        self.status = status


def _save(path, value, *, replace=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    if replace:
        temporary.replace(path)
        return True
    try:
        path.hardlink_to(temporary)
    except FileExistsError:
        return False
    finally:
        temporary.unlink()
    return True


class SessionAIDB:
    def __init__(self, workspace, session_id, *, query_database=None, query_timeout=None):
        if not session_id or session_id == 'default':
            raise AIDBError('AIDB 操作需要明确的会话身份', 'needs_configuration')
        self.workspace = Path(workspace).resolve()
        self.session_id = session_id
        self.root = self.workspace / '.aidb-sessions' / hashlib.sha256(session_id.encode()).hexdigest()
        self.query_database = query_database or (InstalledSkillQuery(timeout=query_timeout) if query_timeout is not None
                                                 else InstalledSkillQuery())

    @contextmanager
    def binding_guard(self):
        """Serialize database selection with task snapshot validation and archiving."""
        import fcntl
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / 'binding.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def bind(self, config_path, *, default=False):
        """Select a database. A default selection is read-only and yields to any existing binding."""
        config = Path(config_path).expanduser().resolve(strict=True)
        binding = {'config_path': str(config), 'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
                   'binding_id': uuid4().hex, 'session_id': self.session_id, 'workspace': str(self.workspace)}
        if default:
            binding['read_only'] = True
        with self.binding_guard():
            if not _save(self.root / 'binding.json', binding, replace=not default):
                return None
        return {'status': 'bound', 'binding_id': binding['binding_id'], 'session_id': self.session_id}

    def binding(self, expected=None, *, allow_missing=False, writable=False):
        """Read the owned binding, optionally allowing absence or requiring an explicit archive destination."""
        try:
            binding = json.loads((self.root / 'binding.json').read_text(encoding='utf-8'))
        except FileNotFoundError:
            if allow_missing:
                return None
            raise AIDBError('本会话尚未选择 AIDB 配置', 'needs_configuration') from None
        if binding.get('session_id') != self.session_id or binding.get('workspace') != str(self.workspace):
            raise AIDBError('绑定不属于当前会话和工作区', 'not_found')
        if expected and expected != binding['binding_id']:
            raise AIDBError('此结果绑定的数据库已切换，请重新查询', 'stale_binding')
        config = Path(binding['config_path'])
        if not config.is_file() or hashlib.sha256(config.read_bytes()).hexdigest() != binding['config_sha256']:
            raise AIDBError('所选 AIDB 配置已改变，请重新绑定并查询', 'stale_binding')
        if writable and binding.get('read_only'):
            raise AIDBError('归档前请用 aidb_bind 明确选择要写入的 AIDB 库', 'needs_configuration')
        return binding

    def query(self, conditions, *, deduplicate=True, select_default=None):
        """Query the selected library. Empty conditions return recent records."""
        if conditions is None:
            conditions = {}
        if not isinstance(conditions, dict):
            raise AIDBError('查询条件必须为 JSON 对象', 'needs_clarification')
        binding = self.binding(allow_missing=select_default is not None)
        native, filters = query_conditions(conditions)
        limit = native.pop('limit', None)
        if binding is None:
            self.bind(select_default(), default=True)
            binding = self.binding()
        records, report = self.query_database(Path(binding['config_path']), self.root, native)
        excluded = []
        matched = []
        for record in records:
            reasons = filter_reasons(record, filters)
            if reasons:
                excluded.append({'record_id': record['record_id'], 'reasons': reasons})
            else:
                matched.append(record)
        selected = {}
        for record in matched:
            identity = (frame_identity(record) if deduplicate else None) or ('record', record['record_id'])
            if identity not in selected:
                selected[identity] = record
        records = list(selected.values())
        if limit is not None:
            records = records[:limit]
        return {'status': 'complete', 'kind': 'aidb_result', 'session_id': self.session_id,
                'binding_id': binding['binding_id'], 'records': records, 'report': report,
                'conditions': conditions, 'matched_count': len(records), 'excluded': excluded,
                'host_filter': filters, 'coverage': coverage(records), 'duplicates': len(matched) - len(records)}

    def detail(self, record_id, *, binding_id=None):
        expected = self.binding(binding_id)['binding_id']
        result = self.query({'record_id': record_id}, deduplicate=False)
        if result['binding_id'] != expected:
            raise AIDBError('此结果绑定的数据库已切换，请重新查询', 'stale_binding')
        self.binding(expected)
        if len(result['records']) != 1 or result['records'][0].get('record_id') != record_id:
            raise AIDBError('该记录无法在本会话绑定的数据库中唯一读回', 'not_found')
        return {**result, 'record': result['records'][0], 'expanded_record_id': record_id}


    def publish(self, result):
        """Persist exact readback; return a UI reference and answerable model facts."""
        self.binding(result['binding_id'])
        result_id = uuid4().hex
        result = {**result, 'workspace': str(self.workspace)}
        _save(self.root / 'results' / (result_id + '.json'), result)
        detail = 'expanded_record_id' in result
        return {'kind': 'aidb_result', 'status': result['status'], 'session_id': self.session_id,
                'binding_id': result['binding_id'], 'result_id': result_id,
                'operation': 'detail' if detail else result.get('operation', 'query'), 'fresh_read': True,
                **({'frame_index': result['frame_index']} if 'frame_index' in result else {}),
                **({'eos_member': result['eos_member']} if 'eos_member' in result else {}),
                'expanded_record_id': result.get('expanded_record_id'),
                'parent_session_id': result.get('parent_session_id'),
                'matched_count': len(result['records']), 'conditions': result.get('conditions'),
                'report': {key: result.get('report', {}).get(key)
                           for key in ('complete', 'match_count', 'conditions')},
                'host_filter': result.get('host_filter'), 'duplicates': result.get('duplicates'),
                'coverage': result.get('coverage'),
                'facts_scope': {'omitted_arrays': 'full_values_in_ui_snapshot',
                                'comparison': 'not_exhaustive',
                                'null': 'unknown_or_not_saved',
                                'unlisted_fields': 'not_evidence_of_missing_or_not_applicable',
                                'optional_not_provided': 'not_in_returned_record; raw_output_not_assessed',
                                'label_presence': 'not_alignment_convergence_or_training_admission'},
                'records': [record_summary(r, detail=detail, frame_verified=frame_identity(r) is not None)
                    for r in result['records']]}

    def result(self, result_id):
        if not re.fullmatch(r'[a-f0-9]{32}', result_id):
            raise AIDBError('无效的查询结果标识', 'not_found')
        try:
            result = json.loads((self.root / 'results' / (result_id + '.json')).read_text(encoding='utf-8'))
        except FileNotFoundError:
            raise AIDBError('查询结果不存在', 'not_found') from None
        if result.get('session_id') != self.session_id or result.get('workspace') != str(self.workspace):
            raise AIDBError('结果不属于当前会话和工作区', 'not_found')
        self.binding(result['binding_id'])
        return result



class InstalledSkillQuery:
    def __init__(self, script=None, python=None, *, timeout=60, env=None):
        self.script = script
        self.python = python or sys.executable
        self.timeout = timeout
        self.env = env

    def script_path(self):
        script = self.script
        if not script or not Path(script).is_file():
            raise AIDBError('未安装 ai-ready-db skill 的 aidb_ops.py', 'needs_configuration')
        return Path(script).resolve()

    def __call__(self, config, workspace, conditions):
        script = self.script_path()
        workspace.mkdir(parents=True, exist_ok=True)
        path = workspace / ('conditions-' + uuid4().hex + '.json')
        _save(path, conditions)
        try:
            proc = subprocess.run([self.python, '-B', str(script), '--workspace', str(workspace),
                '--config', str(config), 'query', '--conditions-json', str(path)],
                cwd=workspace, text=True, capture_output=True, timeout=self.timeout, env=self.env)
            receipt = json.loads(proc.stdout)
            if not isinstance(receipt, dict):
                raise AIDBError('AIDB 未返回对象回执', 'incomplete')
            if proc.returncode or receipt.get('status') == 'error':
                raise AIDBError(str(receipt.get('message') or 'AIDB 查询失败'))
            if receipt.get('status') != 'query_complete' or receipt.get('complete') is not True:
                raise AIDBError('AIDB 查询回执不完整', 'incomplete')
            def artifact(name):
                candidate = Path(receipt[name]).resolve(strict=True)
                if not candidate.is_relative_to(workspace.resolve()):
                    raise AIDBError('AIDB 回执产物不在本次会话目录内', 'incomplete')
                return candidate
            report = json.loads(artifact('report_path').read_text(encoding='utf-8'))
            if not isinstance(report, dict):
                raise AIDBError('AIDB 未返回对象查询报告', 'incomplete')
            records = [json.loads(line) for line in artifact('details_path').read_text(encoding='utf-8').splitlines() if line.strip()]
            if (report.get('conditions') != conditions or report.get('complete') is not True
                or receipt.get('match_count') != len(records) or report.get('match_count') != len(records)
                or any(not isinstance(r, dict) or not isinstance(r.get('record_id'), str) or not r.get('record_id') for r in records)
                or len({r.get('record_id') for r in records}) != len(records)):
                raise AIDBError('AIDB 查询回执与记录不一致', 'incomplete')
            return records, report
        except subprocess.TimeoutExpired:
            raise AIDBError('AIDB 查询超时，未取得完整结果', 'timeout') from None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise AIDBError('AIDB 查询产物读取失败：' + str(exc), 'incomplete') from None

NATIVE_STRINGS = {'record_id', 'formula', 'functional', 'calculation_type', 'source_dataset', 'source_id'}
NATIVE_BOOLS = {'has_hubbard_u', 'has_forces', 'has_stress', 'allow_dft_u'}
HOST_FILTERS = {'structure_role', 'spacegroup', 'target_kelvin'}


def query_conditions(conditions):
    unsupported = set(conditions) - NATIVE_STRINGS - NATIVE_BOOLS - {'elements', 'formulas', 'tags', 'prototypes', 'domain', 'limit'} - HOST_FILTERS
    if unsupported:
        raise AIDBError('尚不支持这些查询条件：' + ', '.join(sorted(unsupported)), 'unsupported')
    conditions = {key: value for key, value in conditions.items() if value is not None}
    for key, value in conditions.items():
        valid = True
        if key in NATIVE_STRINGS | {'spacegroup', 'domain'}:
            valid = isinstance(value, str) and bool(value.strip())
        elif key in NATIVE_BOOLS:
            valid = isinstance(value, bool)
        elif key == 'elements':
            valid = isinstance(value, list) and bool(value) and all(isinstance(el, str) and el for el in value)
        elif key in ('formulas', 'tags', 'prototypes'):
            valid = isinstance(value, list) and all(isinstance(x, str) and bool(x.strip()) for x in value)
        elif key == 'limit':
            valid = type(value) is int and value > 0
        elif key == 'structure_role':
            valid = value in ('initial', 'final')
        elif key == 'target_kelvin':
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        if not valid:
            raise AIDBError('查询条件格式不正确：' + key, 'needs_clarification')
    if ('spacegroup' in conditions) != ('structure_role' in conditions):
        raise AIDBError('空间群筛选需同时明确 initial 起始结构或 final 末帧角色', 'needs_clarification')
    native = {key: value for key, value in conditions.items() if key not in HOST_FILTERS}
    return native, {key: value for key, value in conditions.items() if key in HOST_FILTERS}


def filter_reasons(record, filters):
    facts = (record.get('source_metadata') or {}).get('vasp_facts') or {}
    reasons = []
    if 'spacegroup' in filters:
        structure = (facts.get('initial_structure') or {}) if filters['structure_role'] == 'initial' else facts
        actual = structure.get('spacegroup') or (structure.get('symmetry') or {}).get('symbol')
        if actual != filters['spacegroup']:
            reasons.append(filters['structure_role'] + ' 空间群：' + (actual or '未核实'))
    if 'target_kelvin' in filters:
        sampling = facts.get('sampling') or {}
        if (sampling.get('target_start_kelvin'), sampling.get('target_end_kelvin')) != (filters['target_kelvin'], filters['target_kelvin']):
            reasons.append('未核实指定的恒定设定温度')
    return reasons


def frame_identity(record):
    meta = record.get('source_metadata') or {}
    source = (meta.get('vasp_facts') or {}).get('source') or {}
    index = record.get('frame_index')
    fingerprint = source.get('run_fingerprint')
    if fingerprint and index is not None:
        return ('vasp_run', fingerprint, index)
    hashes = source.get('sha256') or {}
    file_hashes = source.get('file_sha256') or {}
    digest = hashes.get('vasprun.xml') or file_hashes.get('vasprun.xml') or meta.get('sha256')
    # Only a recorded frame index establishes identity; a formula or directory cannot.
    return (digest, index) if digest and index is not None else None


def coverage(records):
    frames = {}
    for record in records:
        identity = frame_identity(record)
        if identity is not None:
            flags = frames.setdefault(identity, [False, False])
            labels = record.get('energy') is not None and record.get('forces') is not None
            flags[0] |= labels
            flags[1] |= labels and record.get('virial') is not None
    return {'records': len(records), 'verified_frames': len(frames),
            'unverified_records': sum(frame_identity(r) is None for r in records),
            'energy_force_frames': sum(v[0] for v in frames.values()),
            'also_virial_frames': sum(v[1] for v in frames.values())}
