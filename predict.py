import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from omegaconf import OmegaConf

from src.data.datasets import IMG_EXTS, _load_2d, _ensure_channels
from src.lightning.seg_module import SegLitModule
from src.models.registry import build_model, get_active_model
from src.utils.config import prepare_config, resolve_path


def main(argv=None):
    parser = argparse.ArgumentParser(description='Predict masks without ground-truth labels using a trusted checkpoint.')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    checkpoint = torch.load(resolve_path(args.checkpoint), map_location='cpu', weights_only=False)
    cfg = prepare_config(checkpoint['hyper_parameters']['cfg'])
    spec = get_active_model(cfg)
    kwargs = OmegaConf.to_container(spec.kwargs, resolve=True)
    kwargs.update(backbone_pretrained=False, backbone_pretrained_path=None)
    model = SegLitModule(build_model(spec.name, **kwargs), cfg)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval().to(args.device)
    source, output = resolve_path(args.input), resolve_path(args.output)
    files = [source] if source.is_file() else sorted(p for p in source.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not files:
        raise ValueError('No input images found.')
    if len({p.stem.lower() for p in files}) != len(files):
        raise ValueError('Duplicate input stems would overwrite predictions.')
    output.mkdir(parents=True, exist_ok=True)
    if any((output / (p.stem + '.png')).exists() for p in files):
        raise FileExistsError('Output masks already exist. Choose a new output directory.')
    with torch.inference_mode():
        for path in files:
            array = _ensure_channels(_load_2d(str(path), cfg.data.image_channels), cfg.data.image_channels)
            shape = array.shape[:2]
            if array.max() > 1.5:
                array = array / 255.0
            x = torch.from_numpy(array.transpose(2, 0, 1).copy()).float()[None].to(args.device)
            x = F.interpolate(x, size=tuple(cfg.data.input_size), mode='bilinear', align_corners=False)
            logits = model(x)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            logits = F.interpolate(logits, size=shape, mode='bilinear', align_corners=False)
            if cfg.data.task == 'binary':
                mask = (logits[0, 0].sigmoid() > cfg.metrics.threshold).cpu().numpy().astype(np.uint8) * 255
            else:
                dtype = np.uint8 if cfg.data.num_classes <= 256 else np.uint16
                mask = logits[0].argmax(0).cpu().numpy().astype(dtype)
            Image.fromarray(mask).save(output / (path.stem + '.png'))
    print(f'Saved {len(files)} masks to {output}')


if __name__ == '__main__':
    main()
