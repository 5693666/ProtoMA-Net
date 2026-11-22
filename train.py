"""Training entrypoint shared by train.py and the legacy train_duibi.py command."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import traceback
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def input_path(value):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return path.resolve() if path.exists() else (PROJECT_ROOT / path).resolve()


def read_manifest(manifest_path):
    path = input_path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f'Manifest must be a file: {path}')
    configs = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        value = line.strip()
        if not value or value.startswith('#'):
            continue
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            local = path.parent / candidate
            candidate = local if local.is_file() else PROJECT_ROOT / candidate
        configs.append(str(candidate.resolve()))
    if not configs:
        raise ValueError(f'Manifest contains no configurations: {path}')
    return configs


class TeeStream:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, value):
        self.stream.write(value)
        if not self.file.closed:
            self.file.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.stream.flush()
        if not self.file.closed:
            self.file.flush()

    def close(self):
        # Both streams are borrowed. Third-party logging handlers may retain this
        # wrapper after the per-run file context has closed; never close stdout.
        self.flush()

    def isatty(self):
        return False

    @property
    def encoding(self):
        return getattr(self.stream, 'encoding', 'utf-8')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def model_specification(cfg):
    from omegaconf import OmegaConf
    from src.models.registry import get_active_model
    spec = get_active_model(cfg)
    kwargs = OmegaConf.to_container(spec.kwargs, resolve=True)
    # These two options affect initialization, not checkpoint architecture.
    kwargs.pop('backbone_pretrained', None)
    kwargs.pop('backbone_pretrained_path', None)
    # Treat historical registry names as aliases when comparing checkpoints.
    aliases = {
        'axismorph_mamba': 'protoma_net',
        'axismorph_mamba_ablation': 'protoma_net_ablation',
    }
    name = str(spec.name)
    return {'name': aliases.get(name, name), 'kwargs': kwargs}


def build_lit_module(cfg, *, restore=False):
    from omegaconf import OmegaConf
    from src.models.registry import build_model, get_active_model
    from src.lightning.seg_module import SegLitModule
    spec = get_active_model(cfg)
    kwargs = OmegaConf.to_container(spec.kwargs, resolve=True)
    if restore:
        kwargs.update(backbone_pretrained=False, backbone_pretrained_path=None)
    module = SegLitModule(build_model(spec.name, **kwargs), cfg)
    module.strict_loading = True
    return module


def freeze_split(dm, cfg, destination):
    splits = {}
    for name in ('train', 'val', 'test'):
        subset = getattr(dm, name + '_ds').base
        splits[name] = [Path(subset.dataset.samples[int(i)].image_path).stem for i in subset.indices]
    write_json(destination, splits)
    dm._select_dataset_spec(cfg.data.datasets).split_json = str(Path(destination).resolve())
    return {name: len(ids) for name, ids in splits.items()}


def prepare_resume(cfg, checkpoint):
    from omegaconf import OmegaConf
    from src.data.datamodule import MultiDatasetDataModule
    saved = OmegaConf.create(checkpoint['hyper_parameters']['cfg'])
    if model_specification(saved) != model_specification(cfg):
        raise ValueError('Resume requires the same model and architecture as the checkpoint.')
    for key in ('task', 'num_classes', 'image_channels', 'input_size'):
        if OmegaConf.to_container(saved.data, resolve=True)[key] != OmegaConf.to_container(cfg.data, resolve=True)[key]:
            raise ValueError(f'Resume data setting differs from the checkpoint: {key}')
    previous = MultiDatasetDataModule(saved)._select_dataset_spec(saved.data.datasets)
    current = MultiDatasetDataModule(cfg)._select_dataset_spec(cfg.data.datasets)
    saved_split = previous.get('split_json')
    if not saved_split or not Path(str(saved_split)).is_file():
        raise FileNotFoundError('Resume requires the checkpoint run\'s saved split.json. Restore it with the run artifacts.')
    if current.get('split_json'):
        if json.loads(Path(str(current.split_json)).read_text(encoding='utf-8-sig')) != json.loads(Path(str(saved_split)).read_text(encoding='utf-8-sig')):
            raise ValueError('Resume split differs from the checkpoint run.')
    current.split_json = str(saved_split)


def run_one_config(config_path, continue_on_error=True, *, resume=None, overrides=(), test_after_fit=True):
    tb_logger = None
    success = False
    try:
        import torch
        import pytorch_lightning as pl
        from omegaconf import OmegaConf
        from pytorch_lightning.loggers import TensorBoardLogger
        from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
        from src.callbacks.checkpoint import ResumeModelCheckpoint
        from src.callbacks.earlystop_print import EarlyStopPrinter
        from src.callbacks.predictions import PredictionWriter
        from src.callbacks.visualize import SegVisCallback
        from src.data.datamodule import MultiDatasetDataModule
        from src.utils.config import load_config

        cfg = load_config(str(input_path(config_path)), overrides)
        resume_path = input_path(resume) if resume else None
        if resume_path:
            if not resume_path.is_file():
                raise FileNotFoundError(f'Resume checkpoint not found: {resume_path}')
            state = torch.load(resume_path, map_location='cpu', weights_only=False)
            prepare_resume(cfg, state)
            del state
        tb_logger = TensorBoardLogger(str(cfg.logging.save_dir), name=str(cfg.experiment_name), default_hp_metric=False)
        run_dir = Path(tb_logger.log_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / 'console.full.txt').open('w', encoding='utf-8') as stream:
            with contextlib.redirect_stdout(TeeStream(sys.stdout, stream)), contextlib.redirect_stderr(TeeStream(sys.stderr, stream)):
                try:
                    pl.seed_everything(int(cfg.seed), workers=True)
                    dm = MultiDatasetDataModule(cfg)
                    dm.setup('fit')
                    counts = freeze_split(dm, cfg, run_dir / 'split.json')
                    if not counts['train']:
                        raise ValueError('The training split is empty.')
                    options = OmegaConf.to_container(cfg.trainer, resolve=True)
                    early = options.pop('early_stopping', {}) or {}
                    monitor = early.get('monitor', 'val/Dice')
                    mode = early.get('mode', 'max')
                    if monitor.startswith('val/') and (not counts['val'] or options.get('limit_val_batches', 1.0) == 0):
                        raise ValueError(f'{monitor} requires a nonempty enabled validation split.')
                    for reserved in ('logger', 'callbacks', 'default_root_dir'):
                        if reserved in options:
                            raise ValueError(f'trainer.{reserved} is managed by the training entrypoint.')
                    options.setdefault('gradient_clip_val', 1.0)
                    options.setdefault('gradient_clip_algorithm', 'norm')
                    callbacks = [LearningRateMonitor(logging_interval='step')]
                    checkpoint_cb = None
                    if options.get('enable_checkpointing', True):
                        checkpoint_cb = ResumeModelCheckpoint(
                            dirpath=str(run_dir / 'checkpoints'), monitor=monitor, mode=mode,
                            save_top_k=1, save_last=True, filename='{epoch:03d}-{step}', auto_insert_metric_name=False,
                        )
                        callbacks.append(checkpoint_cb)
                    if early.get('enabled', True):
                        callbacks.extend([
                            EarlyStopping(monitor=monitor, mode=mode, patience=int(early.get('patience', 40)),
                                          min_delta=float(early.get('min_delta', 0.0))),
                            EarlyStopPrinter(monitor=monitor, mode=mode),
                        ])
                    if counts['val'] and int(cfg.logging.get('topk', 0)) > 0:
                        callbacks.append(SegVisCallback(topk=int(cfg.logging.topk), threshold=float(cfg.metrics.threshold)))
                    callbacks.append(PredictionWriter(run_dir / 'test_outputs'))
                    lit = build_lit_module(cfg, restore=bool(resume_path))
                    trainer = pl.Trainer(logger=tb_logger, callbacks=callbacks, default_root_dir=str(run_dir), **options)
                    if trainer.is_global_zero:
                        OmegaConf.save(cfg, run_dir / 'config.yaml')
                        sources = list((PROJECT_ROOT / 'src').rglob('*.py')) + list(PROJECT_ROOT.glob('*.py'))
                        write_json(run_dir / 'source_sha256.json', {
                            str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
                        })
                        write_json(run_dir / 'run.json', {'status': 'running', 'config_source': str(input_path(config_path)),
                                                         'resume': str(resume_path) if resume_path else None,
                                                         'split_counts': counts, 'monitor': monitor, 'mode': mode})
                    print(f'Training output: {run_dir}', flush=True)
                    trainer.fit(lit, datamodule=dm, ckpt_path=str(resume_path) if resume_path else None, weights_only=False)
                    if test_after_fit and counts['test']:
                        best = checkpoint_cb.best_model_path if checkpoint_cb else None
                        if checkpoint_cb and not best:
                            raise RuntimeError(f'No best checkpoint was saved for {monitor}; inspect validation and checkpoint settings.')
                        results = trainer.test(lit, datamodule=dm, ckpt_path=best, weights_only=False)
                        if trainer.is_global_zero:
                            write_json(run_dir / 'test_metrics.json', results)
                    if trainer.is_global_zero:
                        write_json(run_dir / 'run.json', {'status': 'complete', 'config_source': str(input_path(config_path)),
                                                         'resume': str(resume_path) if resume_path else None,
                                                         'split_counts': counts, 'monitor': monitor, 'mode': mode,
                                                         'best_checkpoint': checkpoint_cb.best_model_path if checkpoint_cb else None,
                                                         'test_requested': test_after_fit, 'global_step': trainer.global_step})
                    success = True
                except Exception as error:
                    traceback.print_exc()
                    write_json(run_dir / 'failure.json', {'error': repr(error)})
                    raise
        return True
    except Exception:
        if not continue_on_error:
            raise
        traceback.print_exc()
        return False
    finally:
        if tb_logger is not None:
            tb_logger.finalize('success' if success else 'failed')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train ProtoMA-Net using explicit YAML configurations.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--config', nargs='+', help='One or more configuration YAML files.')
    source.add_argument('--manifest', help='Text file listing configuration paths, one per line.')
    parser.add_argument('--resume', help='Trusted full Lightning checkpoint to resume; requires one configuration.')
    parser.add_argument('--override', action='append', default=[], metavar='KEY=VALUE', help='Configuration override; repeat as needed.')
    parser.add_argument('--skip-test', action='store_true', help='Train and save checkpoints without evaluating the test split.')
    parser.add_argument('--continue-on-error', action='store_true', help='Continue a manifest after a failed run; still exit nonzero.')
    args = parser.parse_args(argv)
    try:
        configs = args.config if args.config else read_manifest(args.manifest)
        if args.resume and len(configs) != 1:
            parser.error('--resume requires exactly one configuration.')
        for config in configs:
            if not input_path(config).is_file():
                parser.error(f'Configuration file not found: {input_path(config)}')
        failed = False
        for config in configs:
            ok = run_one_config(config, resume=args.resume, overrides=args.override,
                                test_after_fit=not args.skip_test, continue_on_error=args.continue_on_error)
            failed = failed or not ok
        return 1 if failed else 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
