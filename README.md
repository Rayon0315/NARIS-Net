# NARIS-Net

**NAMLab-Augmented Region-Informed Saliency Network for Scribble-Supervised Salient Object Detection in Optical Remote Sensing Images**

## Results

### Quantitative comparison on EORSSD and ORSSD

![Quantitative comparison on EORSSD and ORSSD](assets/quantitative_comparison.png)

![Precision-recall and F-measure curves on EORSSD and ORSSD](assets/performance_curves.png)

### Qualitative comparison

![Qualitative comparison with fully and weakly supervised methods](assets/qualitative_comparison.png)

## Installation

Python ≥ 3.10, PyTorch ≥ 2.4.

```bash
conda create -n naris python=3.11 -y
conda activate naris
python -m pip install -r requirements.txt
```

## Downloads

Download checkpoints, predictions, NAMLab partitions and ORSI-4199 scribbles from [Releases](../../releases).

| Release asset | Contents |
| --- | --- |
| `EORSSD-EORSSD-S.zip` | EORSSD-S-trained checkpoint and 600 EORSSD predictions |
| `EORSSD-S-EOR.zip` | S-EOR-trained checkpoint and 600 EORSSD predictions |
| `ORSSD-EORSSD-S.zip` | EORSSD-S-trained checkpoint and 200 ORSSD predictions |
| `ORSSD-S-EOR.zip` | S-EOR-trained checkpoint and 200 ORSSD predictions |
| `ORSI-4199-Coverage.zip` | Coverage-trained checkpoint and 2,199 ORSI-4199 predictions |
| `ORSI-4199-Sparse.zip` | Sparse-trained checkpoint and 2,199 ORSI-4199 predictions |
| `EORSSD-NAM.zip` | 1,400 training partitions in `train-nam-npz/` |
| `ORSSD-NAM.zip` | 600 training partitions in `train-nam-npz/` |
| `ORSI-4199-NAM.zip` | 2,000 training partitions in `train-nam-npz/` |
| `Scribble-ORSI-4199-Coverage.zip` | 2,000 scribble target/mask pairs |
| `Scribble-ORSI-4199-Sparse.zip` | 2,000 scribble target/mask pairs |

Official dataset and pretrained weight sources:

| Resource | Official source |
| --- | --- |
| EORSSD images and dense evaluation masks | [DAFNet / EORSSD](https://github.com/rmcong/DAFNet_TIP20) |
| EORSSD-S training scribbles | [PAFR](https://github.com/melonless/PAFR#training-dataset-eorssd-s) |
| SMT-Tiny ImageNet weights | [SMT](https://github.com/AFeng-x/SMT#main-results-on-imagenet-with-pretrained-models) |
| S-EOR scribbles | [SBA-Net](https://github.com/ZhouHuang23/SBA-Net) |
| ORSSD images and masks | [ORSSD](https://github.com/rmcong/ORSSD-dataset) |
| ORSI-4199 images and masks | [ORSI-SOD](https://github.com/wchao1213/ORSI-SOD) |
| NAMLab region segmentation | [NAMLab](https://github.com/YunpingZheng/NAMLab) |

## EORSSD-S training and EORSSD evaluation

### Datasets and pretrained weights

Download EORSSD and EORSSD-S from the sources above, and extract `EORSSD-NAM.zip` into `datasets/EORSSD/`. Arrange the folders as follows:

```text
NARIS-Net/
├── datasets/
│   └── EORSSD/
│       ├── train-images/
│       ├── train-scribble-gt/
│       ├── train-scribble-mask/
│       ├── train-nam-npz/
│       ├── test-images/
│       └── test-labels/
└── pretrained/
    └── smt/
        └── smt_tiny.pth
```

Download the **SMT-T / ImageNet-1K / 224×224** checkpoint from [SMT](https://github.com/AFeng-x/SMT#main-results-on-imagenet-with-pretrained-models) and save it as `pretrained/smt/smt_tiny.pth`.

### Train

Run from the repository root:

```bash
python train_nam.py --run-dir runs/naris_eorssd
```

### Test and evaluate

Extract `EORSSD-EORSSD-S.zip` into `downloads/`, then run:

```bash
python test.py \
  --checkpoint downloads/EORSSD-EORSSD-S/final.pth \
  --backbone-weights pretrained/smt/smt_tiny.pth \
  --output-dir runs/naris_eorssd/test/EORSSD
```

To evaluate your own model, set `--checkpoint` to `runs/naris_eorssd/checkpoints/final.pth`. Predictions and metrics are saved under `--output-dir`.
