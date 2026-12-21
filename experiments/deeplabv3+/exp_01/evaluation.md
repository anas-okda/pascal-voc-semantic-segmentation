# Evaluation: DeepLabV3+ (exp_01)

> **Setup.** This is the project's **default configuration** and its best result: `DeepLabV3Plus` from `src/models`, trained on **VOC + SBD** with the project's augmentation (`src/transforms.py`, `RandomScale` with `scale_limit=(-0.15, 0.25)` and `p=0.4`).
> The training hyperparameters are the same as the default `configs.yml`, and are also saved in [`00_configs.yml`](00_configs.yml): 8 epochs with the backbone frozen (batch size 32), then 6 epochs unfrozen (batch size 16), 14 in total. Trained on Colab with a single GPU.
> The config uses the older layout (a single `environment:` section), so it documents the run but cannot be passed to `--config` as is.
> 
## Summary

| Metric         | With background | Without background |
|----------------|----------------:|-------------------:|
| mIoU           | 0.7628          | 0.7542             |
| Mean precision | 0.8457          | 0.8395             |
| Mean recall    | 0.8738          | 0.8693             |
| Mean F1        | 0.8524          | 0.8467             |

Pixel accuracy: **0.9432** (misleading, since the background class dominates).

## Per-class IoU

![Per-class IoU](per_class_iou.png)

| Class       | IoU   | Precision | Recall | F1    |
|-------------|------:|----------:|-------:|------:|
| chair       | 0.384 | 0.627     | 0.497  | 0.555 |
| bicycle     | 0.412 | 0.421     | 0.953  | 0.584 |
| diningtable | 0.466 | 0.807     | 0.525  | 0.636 |
| sofa        | 0.518 | 0.672     | 0.693  | 0.682 |
| pottedplant | 0.560 | 0.681     | 0.759  | 0.718 |
| boat        | 0.677 | 0.776     | 0.842  | 0.807 |
| tvmonitor   | 0.756 | 0.824     | 0.901  | 0.861 |
| bottle      | 0.773 | 0.816     | 0.936  | 0.872 |
| person      | 0.833 | 0.907     | 0.911  | 0.909 |
| sheep       | 0.845 | 0.952     | 0.883  | 0.916 |
| motorbike   | 0.846 | 0.899     | 0.935  | 0.917 |
| train       | 0.858 | 0.899     | 0.950  | 0.924 |
| car         | 0.866 | 0.949     | 0.909  | 0.928 |
| cow         | 0.870 | 0.925     | 0.936  | 0.931 |
| horse       | 0.880 | 0.936     | 0.937  | 0.936 |
| aeroplane   | 0.887 | 0.918     | 0.964  | 0.940 |
| dog         | 0.888 | 0.921     | 0.961  | 0.941 |
| bird        | 0.914 | 0.954     | 0.956  | 0.955 |
| cat         | 0.922 | 0.958     | 0.961  | 0.959 |
| bus         | 0.928 | 0.949     | 0.977  | 0.963 |
| background  | 0.936 | 0.969     | 0.964  | 0.967 |

## Confusion matrix

![Confusion matrix](confusion_matrix.png)

*Row-normalized, diagonal masked; the color scale is capped at the largest off-diagonal value.*

### Top 10 confusions

Percentage of the true class's pixels predicted as another class.

| True class  | Predicted as | Share |
|-------------|--------------|------:|
| diningtable | background   | 41.5% |
| chair       | background   | 25.6% |
| sofa        | background   | 23.0% |
| pottedplant | background   | 22.9% |
| chair       | sofa         | 19.9% |
| boat        | background   | 15.3% |
| tvmonitor   | background   |  9.5% |
| car         | background   |  8.0% |
| person      | background   |  6.2% |
| sheep       | cow          |  5.2% |

## IoU by object size

Small: object covers < 1% of the image. Large: >= 10%.

| Size   | Images (n) | IoU  |
|--------|-----------:|-----:|
| small  | 168        | 0.36 |
| medium | 612        | 0.67 |
| large  | 1041       | 0.84 |
