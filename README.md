# PASCAL VOC Semantic Segmentation

PyTorch semantic segmentation on PASCAL VOC 2012 + SBD (21 classes). It compares a U-Net (ResNet-50 encoder) and DeepLabV3+ (ResNet-101 encoder), both trained with a combined cross-entropy + Dice loss.

**Best result: DeepLabV3+ reaches 0.7628 mIoU on the VOC 2012 `val` split** (0.7542 when the background class is excluded). It is the default model of this repo.

```bash
python evaluate.py --platform kaggle --output-dir /kaggle/working   # downloads the data and the trained weights, prints the metrics
```

## Quickstart

Python 3.10 or newer.

```bash
git clone https://github.com/anas-okda/pascal-voc-semantic-segmentation.git
cd pascal-voc-semantic-segmentation
pip install -r requirements.txt

python evaluate.py --platform kaggle --output-dir /kaggle/working                   # evaluate the default model
python train.py    --platform kaggle --output-dir /kaggle/working --save_model yes  # train it (14 epochs by default)
```

- On Kaggle the defaults already point to `/kaggle/working`, so `python evaluate.py` and `python train.py` work without flags.
- The datasets and the trained weights are fetched with [`kagglehub`](https://github.com/Kaggle/kagglehub). Inside a Kaggle notebook it attaches them; elsewhere it downloads and caches them. If Kaggle asks for credentials, set `KAGGLE_USERNAME` and `KAGGLE_KEY`.
- `save_model` is `False` by default, so training writes `best.pt` only when you pass `--save_model yes` (or change `configs.yml`).
- Runs on Linux (Kaggle / Colab). Windows paths are not supported yet.

## Configuration

Everything lives in `configs.yml`; every value can be overridden from the command line (**command line > `configs.yml`**).

| Section | Keys | Meaning |
|---|---|---|
| `model` | | `DeepLabV3Plus` or `UNet` |
| `frozen_backbone` | `batch_size`, `epochs` | Stage 1: only the decoder is trained |
| `unfrozen_backbone` | `batch_size`, `epochs` | Stage 2: `layer3` and `layer4` of the encoder are unfrozen |
| `optimizer` | `decoder_LR`, `encoder_LR` | Adam learning rates |
| `scheduler` | `mode`, `factor`, `patience` | `ReduceLROnPlateau` on the validation loss |
| `check_point` | `stage1`, `stage2` | Resume the given stage from `paths.weights` |
| `save_model` | | Save `best.pt` whenever the validation loss improves |
| `paths` | `platform`, `output_dir`, `weights` | See below |
| `data` | `voc`, `sbd` | A local folder, or a Kaggle dataset handle (`owner/dataset`) |
| `runtime` | `gpu_mode`, `gpu_index`, `num_workers` | `single` GPU or `multi` (`DataParallel`); falls back to CPU if there is no GPU |

**Where weights are saved and loaded** are two independent settings:

- `paths.output_dir`: where `best.pt` and the evaluation plots are written.
- `paths.weights`: what `evaluate.py` loads (and `train.py` resumes from). A local file, or a Kaggle model handle such as `owner/model/framework/variation/version/file.pt`. If `null`, it is `<output_dir>/best.pt`.
- `paths.platform` (`auto`, `kaggle`, `colab`, `local`) only chooses the default `output_dir` when it is `null`.

```bash
python evaluate.py --weights /path/to/model.pt --output-dir results      # load from one place, save to another
python train.py --model UNet --unfrozenE 10 --decoderLR 5e-4             # run `python train.py --help` for all flags
```

**Using your own model.** Add it to `MODELS` in `src/models/__init__.py` (the constructor takes `num_classes`, `forward` returns `(B, 21, H, W)` logits), set `model:` in the config, and point `paths.weights` to your checkpoint (a raw `state_dict` or a checkpoint with `model_state_dict`). `train.py` also needs the model's encoder/decoder parameters in `split_parameters`; evaluation does not.

## Data

- **PASCAL VOC 2012 (segmentation):** 21 classes (20 objects + background), 1,464 `train` and 1,449 `val` images. Pixels labeled `255` (object borders and "difficult" regions) are ignored by the loss and by every metric.
- **SBD:** extra annotated images, added to the training set through `sbd_all_not_voc_trainval.txt` (the SBD images that are not in VOC trainval, so none of the `val` images leak into training).
- **Training set** = VOC `train` + that SBD list. **Validation / evaluation** = VOC `val` only.
- Kaggle sources: [`gopalbhattrai/pascal-voc-2012-dataset`](https://www.kaggle.com/datasets/gopalbhattrai/pascal-voc-2012-dataset), `anasokda/sbdataset`.

| | Pipeline (`src/transforms.py`) |
|---|---|
| Train | pad to 512×512 → `RandomScale` (−0.15 to +0.25, p=0.4) → pad → random crop 512×512 → brightness/contrast ±0.2 (p=0.5) → hue/saturation/value 10/20/15 (p=0.5) → horizontal flip (p=0.5) → ImageNet normalization |
| Val | pad to 512×512 (mask padded with `255`) → ImageNet normalization. No resizing |

## Models

**U-Net** (`src/models/unet.py`). An ImageNet-pretrained ResNet-50 encoder and a five-stage decoder built from transposed convolutions. Each stage is concatenated with the matching encoder feature (`conv1`, `layer1`, `layer2`, `layer3`), and the input image itself is concatenated before the final 1×1 convolution, so the output has the input resolution.

**DeepLabV3+** (`src/models/deeplabv3plus.py`). An ImageNet-pretrained ResNet-101 encoder with output stride 16 (`layer4` uses dilation instead of stride). The ASPP module has a 1×1 branch, three atrous depthwise-separable branches (rates 6, 12, 18) and image pooling. The decoder upsamples the ASPP output ×4, concatenates it with the 48-channel low-level features from `layer1`, applies a depthwise-separable 3×3 convolution and a classifier, then upsamples to the input size. The interpolation sizes are hard-coded, so the input must be 512×512 (which is what the pipeline produces).

**Training.** Both models use the same two-stage recipe. In stage 1 the encoder is frozen and only the decoder is trained. In stage 2 `layer3` and `layer4` are unfrozen with a smaller learning rate (decoder 1e-4, encoder 1e-5), with a fresh Adam optimizer and a `ReduceLROnPlateau` scheduler. `best.pt` is saved when the validation loss (CE + Dice) improves.

## Dice loss

Pixel accuracy is misleading on VOC because the background dominates, so the training loss combines per-pixel cross-entropy with a loss that directly rewards mask overlap (`src/losses.py`):

$$\text{Dice}_c = \frac{2\sum p_c\,y_c + \varepsilon}{\sum y_c + \sum p_c + \varepsilon}, \qquad \mathcal{L} = \text{CE} + \Big(-\log \tfrac{1}{|C|}\sum_{c \in C}\text{Dice}_c\Big)$$

- `p_c` is the softmax probability of class `c` and `y_c` the one-hot ground truth. The sums run over the whole batch and all pixels, so a class is scored once per batch, not once per image.
- `C` is the set of classes present in the batch's ground truth; absent classes do not count.
- Pixels labeled `255` are excluded from the prediction sum, and the cross-entropy uses `ignore_index=255`.
- The Dice term is `−log(Dice)` rather than `1 − Dice`: the penalty grows quickly when the overlap is small, which is why the logged Dice loss starts well above 1.
- Both terms are logged separately for every epoch.

## Experiments

Each folder in `experiments/` holds the training log (`results.txt`), the plots, and an `evaluation.md` report with per-class metrics, the confusion matrix and IoU by object size. `mIoU` includes the background class.

| Experiment | Model | Train data | Scale augmentation | Epochs | mIoU | mIoU (no bg) | Mean F1 |
|---|---|---|---|---:|---:|---:|---:|
| [`Unet/exp_01`](experiments/Unet/exp_01/evaluation.md) | OldUNet (earlier, weaker variant) | VOC | strong: (−0.3, 0.5), p=0.7 | 60 | 0.6495 | 0.6359 | 0.7762 |
| [`Unet/exp_02`](experiments/Unet/exp_02/evaluation.md) | UNet | VOC | strong: (−0.3, 0.5), p=0.7 | 90 | 0.6610 | 0.6478 | 0.7836 |
| [`Unet/exp_03`](experiments/Unet/exp_03/evaluation.md) | UNet | VOC + SBD | default: (−0.15, 0.25), p=0.4 | 45 | 0.7238 | 0.7132 | 0.8275 |
| [`deeplabv3+/exp_01`](experiments/deeplabv3%2B/exp_01/evaluation.md) | DeepLabV3+ | VOC + SBD | default: (−0.15, 0.25), p=0.4 | 14 | **0.7628** | **0.7542** | **0.8524** |

`exp_03` and `deeplabv3+/exp_01` use the main pipeline, and their `00_configs.yml` files are the exact configs. `exp_01` and `exp_02` keep a snapshot of the code that differs (model and/or augmentation). The configs in `experiments/` use an older layout (a single `environment:` section), so they document the runs but cannot be passed to `--config` as they are.

**What the comparison shows, and what it does not:**

- `exp_01` → `exp_02` changes only the model (same data, same augmentation): +0.0115 mIoU.
- `exp_02` → `exp_03` changes the training data (SBD added) **and** the augmentation at the same time: +0.0628 mIoU. The gain cannot be split between the two.
- `exp_03` → DeepLabV3+ is +0.0390 mIoU, but the two differ in more than the architecture: ResNet-101 vs ResNet-50 encoder, and 14 vs 45 training epochs.
- The same classes are the hardest in every run: `chair`, `sofa`, `diningtable`, `pottedplant` (and `bicycle`). `diningtable` pixels are predicted as background 38–43% of the time in all four runs, and `chair` is confused with `sofa` (15–20%). DeepLabV3+ finds almost every bicycle (recall 0.953) but over-predicts it (precision 0.421).
- Small objects (< 1% of the image) are hard for every model (IoU 0.26–0.39). By the per-image size metric, UNet `exp_03` is slightly better than DeepLabV3+ on small (0.39 vs 0.36) and medium (0.71 vs 0.67) objects, while DeepLabV3+ is better on large ones (0.84 vs 0.83) and in the pooled mIoU, which large objects dominate.

![Per-class IoU of DeepLabV3+](experiments/deeplabv3%2B/exp_01/per_class_iou.png)

**How the metrics are computed.** `evaluate.py` runs the model on the 1,449 VOC `val` images (padded to 512×512), accumulates one confusion matrix over all valid pixels (`255` excluded), and derives IoU, precision, recall and F1 per class from it. mIoU is reported with and without the background class. The size breakdown scores each class region in each image (small < 1% of the image, large ≥ 10%), so an image can appear in more than one bucket.

## Smoke tests

Short runs that check the pipeline works end to end under different configurations. They verify the code path, not model quality.

| Configuration | What it checks | Result |
|---|---|---|
| DeepLabV3+, both stages (Kaggle) | Full pipeline: Stage 1 followed by Stage 2 in a single run | PASS |
| DeepLabV3+, Stage 2 only (Kaggle) | Stage 2 runs independently, without running Stage 1 first | PASS |
| DeepLabV3+, resume Stage 2 (Kaggle) | Stage 2 training resumes correctly from a saved checkpoint | PASS |
| DeepLabV3+, Stage 1 only (Kaggle) | Stage 1 runs on its own and stops without starting Stage 2 | PASS |
| DeepLabV3+, resume Stage 1 (Kaggle) | Stage 1 training resumes correctly from a saved checkpoint | PASS |
| DeepLabV3+, Stage 1, saving disabled (Kaggle) | Training runs normally with saving turned off, and no checkpoints are written | PASS |
| U-Net, Stage 1 only (Kaggle) | Stage 1 runs on its own with the U-Net model | Pending |
| U-Net, Stage 2 only (Colab) | Stage 2 runs independently, including Colab environment and path setup | Pending |
| U-Net, resume Stage 1 (Kaggle) | Stage 1 training resumes correctly from a saved checkpoint | Pending |
| U-Net, resume Stage 2 (Colab) | Stage 2 training resumes correctly from a saved checkpoint on Colab | Pending |

## Limitations

- **One run per setting.** There are no repeated seeds or error bars, so a difference of about one point (such as `exp_01` vs `exp_02`) may be within run-to-run variation.
- **Optimistic numbers.** `best.pt` is selected by the lowest validation loss on the same VOC `val` split that is used for reporting, and there is no separate test set .
- **Unequal training budgets** across experiments (14 to 90 epochs), and the DeepLabV3+ vs U-Net comparison also differs in encoder depth (see above).
- **DeepLabV3+ needs 512×512 inputs** because of its hard-coded interpolation sizes.
- **Platform defaults:** `configs.yml` ships with Kaggle paths (`platform: kaggle`, `output_dir: /kaggle/working`), so on any other machine pass `--platform local --output-dir <dir>`. Windows paths are not supported yet.

## Project structure

```
configs.yml          training / path / runtime settings
train.py             two-stage training
evaluate.py          evaluation on the VOC val split
src/
  config.py          loads configs.yml and applies the command-line overrides
  paths.py           resolves data / weights / output paths (local folder or Kaggle handle)
  device.py          CPU, single GPU or DataParallel
  dataset.py         VOC + SBD dataset
  transforms.py      train / val augmentation
  losses.py          Dice + cross-entropy loss
  trainer.py         training loop, validation, checkpointing
  evaluator.py       metrics, confusion matrix, plots
  models/            UNet, DeepLabV3Plus
experiments/         logs, plots, configs and evaluation reports of every run
```

## Credits

The models, loss and pipeline are written for this project; no third-party code is copied. The U-Net here is a U-Net-style decoder over a ResNet-50 encoder, not the original architecture. Credits go to the data, papers and libraries it builds on:

- **Data:** M. Everingham et al., *The PASCAL Visual Object Classes Challenge 2012 (VOC2012)*; B. Hariharan et al., *Semantic Contours from Inverse Detectors* (SBD, ICCV 2011).
- **Papers:** O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation* (MICCAI 2015); L.-C. Chen et al., *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* (ECCV 2018); K. He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016); F. Milletari et al., *V-Net* (3DV 2016), for the Dice loss.
- **Libraries:** PyTorch and torchvision (ImageNet-pretrained ResNet weights), Albumentations, kagglehub.

Released under the [MIT License](LICENSE).
