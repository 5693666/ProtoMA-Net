import csv
from pathlib import Path
import numpy as np
from PIL import Image
import pytorch_lightning as pl
from ..metrics.distance_metric import _surface_distances


class PredictionWriter(pl.Callback):
    def __init__(self, directory):
        self.directory = Path(directory)

    def on_test_start(self, trainer, pl_module):
        self.folder = self.directory
        if trainer.world_size > 1:
            self.folder = self.folder / f'rank_{trainer.global_rank}'
        (self.folder / 'masks').mkdir(parents=True, exist_ok=True)
        self.rows = []

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        logits = outputs['logits']
        binary = pl_module.task == 'binary'
        pred = (logits[:, 0].sigmoid() > pl_module.thr) if binary else logits.argmax(dim=1)
        target = batch['mask'][:, 0] if binary else batch['mask']
        for sid, pr, gt in zip(batch['id'], pred.cpu().numpy(), target.cpu().numpy()):
            classes = [1] if binary else range(0 if pl_module.include_background else 1, pl_module.num_classes)
            scores = []
            for label in classes:
                a, b = pr == label, gt == label
                intersection = int(np.sum(a & b))
                denom, union = int(a.sum() + b.sum()), int(np.sum(a | b))
                d1, d2 = _surface_distances(a, b)
                scores.append((2 * intersection / denom if denom else 0.0,
                               intersection / union if union else 0.0,
                               float(np.percentile(np.concatenate([d1, d2]), 95)),
                               float((d1.mean() + d2.mean()) / 2)))
            values = np.mean(scores, axis=0)
            self.rows.append(dict(id=str(sid), **dict(zip(['Dice', 'IoU', 'HD95', 'ASD'], values))))
            mask = pr.astype(np.uint8) * 255 if binary else pr.astype(np.uint8 if pl_module.num_classes <= 256 else np.uint16)
            Image.fromarray(mask).save(self.folder / 'masks' / (Path(str(sid)).name + '.png'))

    def on_test_end(self, trainer, pl_module):
        with (self.folder / 'per_sample_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['id', 'Dice', 'IoU', 'HD95', 'ASD'])
            writer.writeheader()
            writer.writerows(self.rows)
