# Evaluation: UNet (exp_03)

> **Setup.** Same pipeline as the main project: `UNet` from `src/models`, trained on **VOC + SBD**, with the project's augmentation (`src/transforms.py`, `RandomScale` with `scale_limit=(-0.15, 0.25)` and `p=0.4`).
> The hyperparameters are in [`00_configs.yml`](00_configs.yml): 28 epochs with the backbone frozen (batch size 32), then 17 epochs unfrozen (batch size 16), 45 in total.
> The config uses the older layout (a single `environment:` section), so it documents the run but cannot be passed to `--config` as is.
> 
## Summary

| Metric         | With background | Without background |
|----------------|----------------:|-------------------:|
| mIoU           | 0.7238          | 0.7132             |
| Mean precision | 0.8520          | 0.8467             |
| Mean recall    | 0.8146          | 0.8065             |
| Mean F1        | 0.8275          | 0.8205             |

Pixel accuracy: **0.9380** (misleading, since the background class dominates).

## Per-class IoU

![Per-class IoU](per_class_iou.png)

| Class       | IoU   | Precision | Recall | F1    |
|-------------|------:|----------:|-------:|------:|
| chair       | 0.343 | 0.637     | 0.426  | 0.511 |
| bicycle     | 0.436 | 0.473     | 0.848  | 0.608 |
| sofa        | 0.444 | 0.717     | 0.538  | 0.615 |
| diningtable | 0.447 | 0.743     | 0.528  | 0.618 |
| pottedplant | 0.588 | 0.772     | 0.711  | 0.740 |
| boat        | 0.676 | 0.790     | 0.824  | 0.807 |
| bottle      | 0.748 | 0.910     | 0.808  | 0.856 |
| cow         | 0.751 | 0.905     | 0.815  | 0.858 |
| motorbike   | 0.752 | 0.903     | 0.818  | 0.859 |
| horse       | 0.753 | 0.895     | 0.826  | 0.859 |
| sheep       | 0.755 | 0.840     | 0.882  | 0.861 |
| tvmonitor   | 0.771 | 0.914     | 0.832  | 0.871 |
| dog         | 0.818 | 0.865     | 0.938  | 0.900 |
| car         | 0.819 | 0.925     | 0.878  | 0.901 |
| train       | 0.820 | 0.934     | 0.871  | 0.901 |
| person      | 0.844 | 0.919     | 0.912  | 0.915 |
| cat         | 0.862 | 0.939     | 0.913  | 0.926 |
| bird        | 0.873 | 0.955     | 0.911  | 0.932 |
| aeroplane   | 0.875 | 0.942     | 0.925  | 0.933 |
| bus         | 0.887 | 0.955     | 0.926  | 0.940 |
| background  | 0.935 | 0.958     | 0.976  | 0.967 |

## Confusion matrix

![Confusion matrix](confusion_matrix.png)

*Row-normalized, diagonal masked; the color scale is capped at the largest off-diagonal value.*

### Top 10 confusions

Percentage of the true class's pixels predicted as another class.

| True class  | Predicted as | Share |
|-------------|--------------|------:|
| diningtable | background   | 42.9% |
| sofa        | background   | 39.9% |
| chair       | background   | 38.1% |
| pottedplant | background   | 25.6% |
| bottle      | background   | 16.5% |
| tvmonitor   | background   | 16.2% |
| boat        | background   | 15.5% |
| chair       | sofa         | 14.8% |
| train       | background   | 11.5% |
| car         | background   | 10.2% |

## IoU by object size

Small: object covers < 1% of the image. Large: >= 10%.

| Size   | Images (n) | IoU  |
|--------|-----------:|-----:|
| small  | 168        | 0.39 |
| medium | 612        | 0.71 |
| large  | 1041       | 0.83 |
