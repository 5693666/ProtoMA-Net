# ProtoMA-Net

PyTorch implementation of **ProtoMA-Net: Region Prototype Fusion with Morphology-Conditioned Routing and Orthogonal-Axis Modulation for Medical Image Segmentation**.

- [Model](src/models/protoma_net.py) implements MCR, OAM, RPF and grouped channel state-space scanning.
- [Ablations](src/models/ablation_models.py) implements A0, A1, A2, P1 and FULL.
- [Datasets and splits](DATASETS.md) lists the seven data sources and their fixed train, validation and test partitions.

## Setup

Install dependencies from the repository root.

~~~bash
python -m pip install -r requirements.txt
~~~

For the native CUDA scan, use a compatible PyTorch/CUDA/Mamba environment and see [requirements-cuda.txt](requirements-cuda.txt). The PyTorch scan is available for CPU inference and evaluation. Prepare the data as described in [DATASETS.md](DATASETS.md). For training with a pretrained backbone, place the EfficientNetV2-M weights at weights/model.safetensors.

## Training

[configs/protoma_net.yaml](configs/protoma_net.yaml) defines the shared recipe for this repository. It uses batch size 4, an initial learning rate of 0.0008, at most 170 epochs, and early stopping with a patience of 40 epochs.

Select the dataset with a command-line override. Dataset names are CVC-ClinicDB, ISIC18, BUSI, USG, DSB18, PROMISE12 and Synapse. The YAML selects the fixed split and the binary or multiclass output automatically.

~~~bash
python train.py --config configs/protoma_net.yaml --override data.activate_dataset=BUSI
python train.py --config configs/protoma_net.yaml --override data.activate_dataset=Synapse
~~~

The default model is FULL. For an ablation, select the variant at the command line. For example, use the following command for A0 with random backbone initialization.

~~~bash
python train.py --config configs/protoma_net.yaml --override data.activate_dataset=CVC-ClinicDB --override model.models.0.name=protoma_net_ablation --override model.models.0.kwargs.ablation_variant=A0 --override model.models.0.kwargs.backbone_pretrained_path=null --override experiment_name=ProtoMA-Net-CVC-ClinicDB-A0
~~~

## Evaluation and prediction

Use a trusted Lightning checkpoint. Evaluation loads the checkpoint's recorded configuration by default. Override the data root or split path if the files have moved.

~~~bash
python test.py --checkpoint path/to/model.ckpt --output evaluation/run
python predict.py --checkpoint path/to/model.ckpt --input path/to/images --output predictions/run
~~~

Dataset files and checkpoints are external inputs.
