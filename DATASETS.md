# Datasets and fixed splits

Download the images and annotations from the source listed for each dataset. The counts below come from the JSON files used in our experiments. Each JSON has three sample-ID lists named train, val and test.

## Main experiments

| Dataset | Source | Train | Validation | Test | Fixed split |
| --- | --- | ---: | ---: | ---: | --- |
| CVC-ClinicDB | [Computer Vision Center](https://pages.cvc.uab.es/CVC-Colon/index.php/databases/) | 489 | 61 | 62 | [JSON](splits/main/CVC-ClinicDB.json) |
| ISIC 2018 | [ISIC 2018, Task 1](https://challenge.isic-archive.com/landing/2018/) · [Data downloads](https://challenge.isic-archive.com/data/#2018) | 2075 | 259 | 260 | [JSON](splits/main/ISIC18.json) |
| BUSI | [Cairo University author page](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset) · [Dataset paper](https://pubmed.ncbi.nlm.nih.gov/31867417/) | 623 | 77 | 80 | [JSON](splits/main/BUSI.json) |
| Breast-Lesions-USG | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/) | 201 | 25 | 26 | [JSON](splits/main/USG.json) |
| 2018 Data Science Bowl | [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC038) · [Kaggle](https://www.kaggle.com/c/data-science-bowl-2018/data) | 536 | 67 | 67 | [JSON](splits/main/DSB18.json) |
| PROMISE12 | [Challenge download page](https://promise12.grand-challenge.org/Download/) · [Organizer archive](https://zenodo.org/records/8026660) | 1678 | 200 | 294 | [JSON](splits/main/PROMISE12.json) |
| Synapse abdominal CT | [Multi-Atlas Labeling Beyond the Cranial Vault](https://www.synapse.org/Synapse:syn3193805/datasets/) | 2997 | 402 | 380 | [JSON](splits/main/Synapse.json) |

The counts for PROMISE12 and Synapse are two-dimensional slice counts. PROMISE12 is grouped by case identifier (40/5/5 groups), preserving the prefixes in the sample IDs. Synapse is split by patient (24/3/3 patients). All slices in a group belong to the same subset. The other five datasets have image-level splits. The data source and the experiment split describe different things. The JSON files specify the subset of prepared samples used in each experiment.

## Ablation splits

CVC-ClinicDB, USG and PROMISE12 use the same fixed JSON partition for the main configuration and all five ablation variants. Select the dataset and variant using the [training command](README.md#training).

## Input layout


The shared YAML expects prepared image–mask pairs in data/DATASET/images and data/DATASET/masks. Pass --override data.datasets.0.root=YOUR_DATASET_DIRECTORY to use an existing location. Use the sample IDs in the split JSON as image filename stems. Masks can use the same stem or add the _mask suffix, for example images/246.png and masks/246_mask.png. Follow the naming convention in the JSON for prepared PROMISE12 and Synapse slices.

Use binary masks for the six binary tasks. Multiple foreground annotations for the same binary image are combined into a union. Keep BUSI normal images with an empty mask. Synapse masks are integer label maps with IDs 0–8, in the order background, aorta, gallbladder, left kidney, right kidney, liver, pancreas, spleen and stomach. The Synapse configuration expects the same prepared slice intensities as the study. In the recorded preparation, 16-bit PNG intensities were converted to float32 NumPy arrays by dividing by 65535.

Image–mask pairing and resizing are handled by the dataset loader. Prepare raw volumes or dataset-specific directory layouts before using these configurations.
