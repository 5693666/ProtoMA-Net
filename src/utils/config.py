from pathlib import Path
from omegaconf import OmegaConf
from ..models.registry import get_active_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value):
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def prepare_config(cfg, overrides=()):
    cfg = OmegaConf.merge(cfg)
    for override in overrides:
        key, separator, value = override.partition('=')
        if not separator:
            raise ValueError(f'Expected KEY=VALUE override, received: {override}')
        parsed = OmegaConf.from_dotlist(['value=' + value]).value
        OmegaConf.update(cfg, key, parsed, merge=True)
    spec = get_active_model(cfg)
    task, classes = str(cfg.data.task).lower(), int(cfg.data.num_classes)
    if task not in ('binary', 'multiclass'):
        raise ValueError('data.task must be binary or multiclass.')
    if (task == 'binary' and classes != 1) or (task == 'multiclass' and classes < 2):
        raise ValueError('Invalid num_classes for data.task.')
    if int(spec.kwargs.get('out_channels', classes)) != classes:
        raise ValueError('Model out_channels must match data.num_classes.')
    if int(spec.kwargs.get('in_channels', cfg.data.image_channels)) != int(cfg.data.image_channels):
        raise ValueError('Model in_channels must match data.image_channels.')
    if len(cfg.data.input_size) != 2 or min(cfg.data.input_size) < 32:
        raise ValueError('input_size must contain two dimensions >= 32.')
    if int(cfg.data.batch_size) < 1 or int(cfg.data.num_workers) < 0:
        raise ValueError('Invalid batch_size or num_workers.')
    if spec.name == 'madgnet':
        if int(cfg.data.batch_size) < 2 or not bool(cfg.data.get('drop_last_train', False)):
            raise ValueError('MADGNet/ResNeSt training requires batch_size >= 2 and drop_last_train=true.')
    if not 0 < float(cfg.metrics.threshold) < 1:
        raise ValueError('metrics.threshold must be between zero and one.')
    for ds in cfg.data.datasets:
        ds.root = str(resolve_path(ds.root))
        split = ds.get('split_json')
        if split is not None:
            value = str(split).strip()
            if not value or value.lower() in ('null', 'none'):
                ds.split_json = None
            else:
                local = Path(ds.root) / value
                ds.split_json = str(local.resolve() if local.is_file() else resolve_path(value))
    cfg.logging.save_dir = str(resolve_path(cfg.logging.save_dir))
    if spec.kwargs.get('backbone_pretrained_path'):
        spec.kwargs.backbone_pretrained_path = str(resolve_path(spec.kwargs.backbone_pretrained_path))
    return cfg


def load_config(path, overrides=()):
    return prepare_config(OmegaConf.load(resolve_path(path)), overrides)
