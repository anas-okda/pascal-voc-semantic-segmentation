# Evaluation: UNet (exp_02)

> **Setup.** Same model as the main pipeline (`UNet` in `src/models`), with two differences:
> 1. **Data:** trained on **PASCAL VOC 2012 only** (no SBD), validated on the VOC `val` split.
> 2. **Augmentation:** more aggressive random scaling. `RandomScale` uses `scale_limit=(-0.3, 0.5)` with `p=0.7`, versus `(-0.15, 0.25)` with `p=0.4` in the main pipeline. Crop, color jitter and flip are the same.
>
> Trained for 90 epochs. The augmentation code is kept as a snapshot in [`Augmentations.py`](Augmentations.py).

## Summary

| Metric         | With background | Without background |
|----------------|----------------:|-------------------:|
| mIoU           | 0.6610          | 0.6478             |
| Mean precision | 0.7969          | 0.7889             |
| Mean recall    | 0.7747          | 0.7653             |
| Mean F1        | 0.7836          | 0.7747             |

Pixel accuracy: **0.9208** (misleading, since the background class dominates).

## Per-class IoU

![Per-class IoU](per_class_iou.png)

| Class       | IoU   | Precision | Recall | F1    |
|-------------|------:|----------:|-------:|------:|
| chair       | 0.281 | 0.438     | 0.440  | 0.439 |
| sofa        | 0.377 | 0.624     | 0.488  | 0.548 |
| diningtable | 0.422 | 0.696     | 0.517  | 0.593 |
| pottedplant | 0.437 | 0.604     | 0.612  | 0.608 |
| boat        | 0.612 | 0.826     | 0.702  | 0.759 |
| cow         | 0.629 | 0.742     | 0.806  | 0.772 |
| bottle      | 0.633 | 0.839     | 0.721  | 0.776 |
| bicycle     | 0.634 | 0.740     | 0.815  | 0.776 |
| horse       | 0.645 | 0.824     | 0.748  | 0.784 |
| tvmonitor   | 0.676 | 0.822     | 0.792  | 0.806 |
| sheep       | 0.684 | 0.770     | 0.860  | 0.812 |
| dog         | 0.694 | 0.863     | 0.781  | 0.820 |
| train       | 0.700 | 0.792     | 0.858  | 0.823 |
| motorbike   | 0.733 | 0.862     | 0.830  | 0.846 |
| cat         | 0.754 | 0.814     | 0.911  | 0.860 |
| car         | 0.775 | 0.866     | 0.881  | 0.873 |
| bus         | 0.790 | 0.881     | 0.885  | 0.883 |
| bird        | 0.809 | 0.941     | 0.853  | 0.894 |
| person      | 0.815 | 0.890     | 0.907  | 0.898 |
| aeroplane   | 0.855 | 0.944     | 0.900  | 0.922 |
| background  | 0.926 | 0.958     | 0.965  | 0.961 |

## Confusion matrix

![Confusion matrix](confusion_matrix.png)

*Row-normalized, diagonal masked; the color scale is capped at the largest off-diagonal value.*

### Top 10 confusions

Percentage of the true class's pixels predicted as another class.

| True class  | Predicted as | Share |
|-------------|--------------|------:|
| diningtable | background   | 38.6% |
| pottedplant | background   | 34.8% |
| sofa        | background   | 34.6% |
| chair       | background   | 32.6% |
| bottle      | background   | 23.5% |
| boat        | background   | 22.6% |
| tvmonitor   | background   | 18.2% |
| chair       | sofa         | 14.7% |
| bicycle     | background   | 12.7% |
| dog         | cat          | 11.4% |

## IoU by object size

Small: object covers < 1% of the image. Large: >= 10%.

| Size   | Images (n) | IoU  |
|--------|-----------:|-----:|
| small  | 168        | 0.26 |
| medium | 612        | 0.67 |
| large  | 1041       | 0.79 |
