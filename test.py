"""Evaluate a trusted complete checkpoint with its recorded configuration."""
from __future__ import annotations

import argparse
from pathlib import Path

from train import build_lit_module, input_path, model_specification, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate ProtoMA-Net and export masks and per-sample metrics.')
    parser.add_argument('--checkpoint', required=True, help='Trusted full Lightning checkpoint.')
    parser.add_argument('--output', required=True, help='New output directory for this evaluation.')
    parser.add_argument('--config', help='Optional evaluation YAML; must use the checkpoint model architecture.')
    parser.add_argument('--override', action='append', default=[], metavar='KEY=VALUE')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args(argv)

    import torch
    import pytorch_lightning as pl
    from omegaconf import OmegaConf
    from src.callbacks.predictions import PredictionWriter
    from src.data.datamodule import MultiDatasetDataModule
    from src.utils.config import load_config, prepare_config

    checkpoint_path = input_path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    output = Path(args.output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Choose a new or empty evaluation output directory: {output}')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    saved = OmegaConf.create(checkpoint['hyper_parameters']['cfg'])
    cfg = load_config(str(input_path(args.config)), args.override) if args.config else prepare_config(saved, args.override)
    if model_specification(saved) != model_specification(cfg):
        raise ValueError('Evaluation model architecture must match the checkpoint.')
    pl.seed_everything(int(cfg.seed), workers=True)
    dm = MultiDatasetDataModule(cfg)
    dm.setup('test')
    if not len(dm.test_ds):
        raise ValueError('The test split is empty.')
    model = build_lit_module(cfg, restore=True)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    del checkpoint
    output.mkdir(parents=True, exist_ok=True)
    accelerator = 'gpu' if args.device == 'cuda' else args.device
    trainer = pl.Trainer(
        accelerator=accelerator, devices=1, logger=False, enable_checkpointing=False,
        callbacks=[PredictionWriter(output)],
        precision=cfg.trainer.get('precision', '32-true'),
        deterministic=cfg.trainer.get('deterministic', False),
        limit_test_batches=cfg.trainer.get('limit_test_batches', 1.0),
        enable_progress_bar=cfg.trainer.get('enable_progress_bar', True),
        enable_model_summary=False,
    )
    results = trainer.test(model, datamodule=dm)
    OmegaConf.save(cfg, output / 'config.yaml')
    write_json(output / 'test_metrics.json', results)
    write_json(output / 'evaluation.json', {'checkpoint': str(checkpoint_path), 'split_json':
               dm._select_dataset_spec(cfg.data.datasets).get('split_json'), 'test_samples': len(dm.test_ds)})
    print(f'Evaluation output: {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
