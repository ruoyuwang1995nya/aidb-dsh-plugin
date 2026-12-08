"""Read-only capability checks before constructing a writable session."""
import importlib
from pathlib import Path
import sys


def diagnose(operation, args, runtime):
    """Return an actionable capability failure, or None without creating files."""
    capability = 'base'
    try:
        if sys.version_info[:2] != (3, 12):
            raise ValueError('需要 CPython 3.12 ABI；请设置 python 为科学虚拟环境解释器')
        root = Path(runtime.get('aidb_root', ''))
        if not (root / 'ai_ready_db/cli.py').is_file():
            raise ValueError('包内 runtime/aidb 损坏；请重新安装发行包')
        for module in ('numpy', 'ase', 'yaml', 'h5py', 'sqlalchemy', 'psycopg', 'pymatgen.io.vasp.outputs',
                       'ai_ready_db.core.normalization', 'ai_ready_db.database.factory'):
            loaded = importlib.import_module(module)
            if module.startswith('ai_ready_db.') and not Path(loaded.__file__).resolve().is_relative_to(root.resolve()):
                raise ValueError('未加载包内固定 AIDB 源码；请重新安装发行包')
        if operation in ('prepare_finetune', 'confirm_finetune'):
            capability = 'finetune'
            if operation == 'prepare_finetune':
                model = args.get('model', runtime.get('finetune_checkpoint'))
                branch = args.get('branch', runtime.get('finetune_branch'))
                if not model or not branch:
                    raise ValueError('设置 finetune_checkpoint 和 finetune_branch，或显式传入 model/branch；基础工具仍可使用')
                if not Path(model).expanduser().is_file():
                    raise ValueError('finetune_checkpoint 必须是已有检查点文件；按 README 校验 SHA-256')
            if not (root / 'skills/dpa-fine-tuning/scripts/utils/config_extractor.py').is_file():
                raise ValueError('包内 config_extractor.py 缺失；请重新安装发行包')
            for module in ('dpdata', 'torch', 'deepmd.pt.utils.dataloader'):
                importlib.import_module(module)
    # Extension loaders can raise dependency-specific exceptions such as StopIteration.
    except Exception as exc:
        return {'status': 'needs_configuration', 'capability': capability, 'message': str(exc),
                'repair': '按照随包 README.md 安装 Python 3.12 科学依赖、mpich，并配置完整 id: aidb config'}
    return None
