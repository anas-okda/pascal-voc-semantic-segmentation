# Evaluation: Old UNet (exp_01)

> **Setup.** This run differs from the main pipeline in three ways:
> 1. **Model:** `OldUNet`, an earlier and weaker U-Net variant, not the `UNet` in `src/models`.
> 2. **Data:** trained on **PASCAL VOC 2012 only** (no SBD), validated on the VOC `val` split.
> 3. **Augmentation:** more aggressive random scaling. `RandomScale` uses `scale_limit=(-0.3, 0.5)` with `p=0.7`, versus `(-0.15, 0.25)` with `p=0.4` in the main pipeline. Crop, color jitter and flip are the same.
>
> Trained for 60 epochs. The exact model and augmentation code is kept as a snapshot in
> [`00_model&Augmentations.py`](00_model%26Augmentations.py).
> 
## Summary

| Metric         | With background | Without background |
|----------------|----------------:|-------------------:|
| mIoU           | 0.6495          | 0.6359             |
| Mean precision | 0.7970          | 0.7892             |
| Mean recall    | 0.7611          | 0.7509             |
| Mean F1        | 0.7762          | 0.7670             |

Pixel accuracy: **0.9173** (misleading, since the background class dominates).

## Per-class IoU

![Per-class IoU](per_class_iou.png)

| Class       | IoU   | Precision | Recall | F1    |
|-------------|------:|----------:|-------:|------:|
| chair       | 0.285 | 0.434     | 0.455  | 0.444 |
| sofa        | 0.386 | 0.609     | 0.513  | 0.557 |
| diningtable | 0.413 | 0.650     | 0.531  | 0.584 |
| pottedplant | 0.483 | 0.606     | 0.705  | 0.652 |
| bicycle     | 0.552 | 0.665     | 0.764  | 0.711 |
| bottle      | 0.608 | 0.887     | 0.660  | 0.756 |
| boat        | 0.615 | 0.865     | 0.680  | 0.761 |
| cow         | 0.637 | 0.828     | 0.734  | 0.778 |
| horse       | 0.642 | 0.785     | 0.779  | 0.782 |
| tvmonitor   | 0.658 | 0.839     | 0.752  | 0.794 |
| sheep       | 0.665 | 0.796     | 0.802  | 0.799 |
| dog         | 0.682 | 0.828     | 0.794  | 0.811 |
| motorbike   | 0.694 | 0.795     | 0.845  | 0.819 |
| train       | 0.712 | 0.883     | 0.786  | 0.832 |
| cat         | 0.750 | 0.832     | 0.883  | 0.857 |
| car         | 0.762 | 0.873     | 0.857  | 0.865 |
| bus         | 0.764 | 0.846     | 0.888  | 0.866 |
| bird        | 0.782 | 0.910     | 0.848  | 0.878 |
| person      | 0.793 | 0.890     | 0.880  | 0.885 |
| aeroplane   | 0.835 | 0.962     | 0.863  | 0.910 |
| background  | 0.922 | 0.953     | 0.966  | 0.959 |

## Confusion matrix

![Confusion matrix](confusion_matrix.png)

*Row-normalized, diagonal masked; the color scale is capped at the largest off-diagonal value.*

### Top 10 confusions

Percentage of the true class's pixels predicted as another class.

| True class  | Predicted as | Share |
|-------------|--------------|------:|
| diningtable | background   | 38.0% |
| sofa        | background   | 34.1% |
| chair       | background   | 29.5% |
| bottle      | background   | 27.6% |
| pottedplant | background   | 26.3% |
| boat        | background   | 24.7% |
| tvmonitor   | background   | 22.7% |
| chair       | sofa         | 16.3% |
| train       | background   | 15.6% |
| bicycle     | motorbike    | 10.6% |

## IoU by object size

Small: object covers < 1% of the image. Large: >= 10%.

| Size   | Images (n) | IoU  |
|--------|-----------:|-----:|
| small  | 168        | 0.30 |
| medium | 612        | 0.66 |
| large  | 1041       | 0.77 |
