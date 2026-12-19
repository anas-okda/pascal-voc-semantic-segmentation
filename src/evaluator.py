import os
import numpy as np
import torch
import matplotlib.pyplot as plt

VOC_CLASS_NAMES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


class Evaluator:
  def __init__(self, model, device, save_plots=None, class_names=VOC_CLASS_NAMES, ignore_index=255):
    self.model = model
    self.device = device
    self.save_plots = save_plots
    self.class_names = class_names
    self.ignore_index = ignore_index
    self.confusion_matrix = None  
    
    self.small_threshold, self.large_threshold = 0.01, 0.10
    self.size_iou_sum = {"small": 0.0, "medium": 0.0, "large": 0.0}
    self.size_image_count = {"small": 0, "medium": 0, "large": 0}

  def load_weights(self, weights_path):
    checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    getattr(self.model, "module", self.model).load_state_dict(state_dict)

  def _size_name(self, share):
    if share < self.small_threshold:
      return "small"
    if share >= self.large_threshold:
      return "large"
    return "medium"

  def _score_batch(self, predictions, masks):
    for position, (prediction, ground_truth) in enumerate(zip(predictions, masks)):
      is_valid = ground_truth != self.ignore_index
      valid_pixels = is_valid.sum().item()
      ious_by_size = {"small": [], "medium": [], "large": []}
  
      for class_index in torch.unique(ground_truth[is_valid]).tolist():
        if class_index == 0:  # background
          continue
        in_ground_truth = ground_truth == class_index
        in_prediction = (prediction == class_index) & is_valid
        intersection = (in_ground_truth & in_prediction).sum().item()
        union = (in_ground_truth | in_prediction).sum().item()
        iou = intersection / union
        share = in_ground_truth.sum().item() / valid_pixels
        ious_by_size[self._size_name(share)].append(iou)
    
      for size_name, ious in ious_by_size.items():
        if ious:
          self.size_iou_sum[size_name] += sum(ious) / len(ious)
          self.size_image_count[size_name] += 1
          
  @torch.no_grad()
  def run(self, loader):
    self.model.eval()
    num_classes = len(self.class_names)
    confusion_matrix = torch.zeros(num_classes, num_classes, dtype=torch.long, device=self.device)

    for images, masks in loader:
      images, masks = images.to(self.device), masks.to(self.device).long()
      predictions = self.model(images).argmax(dim=1)
      self._score_batch(predictions, masks)
      is_valid = masks != self.ignore_index
      flat_index = masks[is_valid] * num_classes + predictions[is_valid]
      counts = torch.bincount(flat_index, minlength=num_classes * num_classes)
      confusion_matrix += counts.reshape(num_classes, num_classes)

    self.confusion_matrix = confusion_matrix.cpu().double()

  def per_class_metrics(self):
    true_positives = self.confusion_matrix.diag()
    predicted_pixels = self.confusion_matrix.sum(dim=0)
    actual_pixels = self.confusion_matrix.sum(dim=1)
    return {
        "precision": true_positives / predicted_pixels,
        "recall": true_positives / actual_pixels,
        "f1": 2 * true_positives / (predicted_pixels + actual_pixels),
        "iou": true_positives / (predicted_pixels + actual_pixels - true_positives),
    }

  def summary(self):
    metrics = self.per_class_metrics()
    pixel_accuracy = self.confusion_matrix.diag().sum() / self.confusion_matrix.sum()

    print(f"{'':<16}{'with background':>16}{'without background':>20}")
    for name, label in [("iou", "mIoU"), ("precision", "mean precision"), ("recall", "mean recall"), ("f1", "mean F1")]:
      values = metrics[name]
      print(f"{label:<16}{values.nanmean():>16.4f}{values[1:].nanmean():>20.4f}")
    print(f"pixel accuracy: {pixel_accuracy:.4f} (misleading, background dominates)")

  def per_class_table(self):
    metrics = self.per_class_metrics()
    print(f"\n{'class':<12}{'IoU':>7}{'precision':>11}{'recall':>8}{'F1':>7}")
    for class_index in metrics["iou"].argsort():  # worst IoU first
      print(f"{self.class_names[class_index]:<12}{metrics['iou'][class_index]:>7.3f}"
            f"{metrics['precision'][class_index]:>11.3f}{metrics['recall'][class_index]:>8.3f}"
            f"{metrics['f1'][class_index]:>7.3f}")

  def top_confusions(self, top_k=10):
    normalized = self.confusion_matrix / self.confusion_matrix.sum(dim=1, keepdim=True)
    normalized = normalized.nan_to_num()
    normalized.fill_diagonal_(0)  # keep only mistakes

    print(f"\nTop {top_k} confusions (% of the true class's pixels predicted as another class)")
    values, flat_indices = normalized.flatten().topk(top_k)
    for value, flat_index in zip(values, flat_indices):
      true_class, predicted_class = divmod(flat_index.item(), len(self.class_names))
      print(f"{self.class_names[true_class]:>12} -> {self.class_names[predicted_class]:<12} {100 * value:.1f}%")

  def print_per_size_iou(self):
    print(f"IoU by object size (small < {self.small_threshold:.0%}, large >= {self.large_threshold:.0%})")
    for size_name in ("small", "medium", "large"):
      count = self.size_image_count[size_name]
      mean_iou = self.size_iou_sum[size_name] / count if count else float("nan")
      print(f"{size_name:<8}n = {count:<6}IoU = {mean_iou:.2f}")

  def plot_results(self, save_dir=None):
    metrics = self.per_class_metrics()
    names = self.class_names
    iou = metrics["iou"].nan_to_num()
    order = iou.argsort().tolist()
    miou = iou.mean().item()
    normalized = (self.confusion_matrix / self.confusion_matrix.sum(dim=1, keepdim=True)).nan_to_num().numpy()

    figure, axis = plt.subplots(figsize=(12, 5))
    bars = axis.bar([names[i] for i in order], iou[order].numpy(), color="#636EFA", width=0.8)
    axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=9)

    axis.axhline(miou, color="red", linestyle="--", linewidth=2)
    axis.text(0.01, miou + 0.015, f"mIoU = {miou:.3f}", color="red",
              fontsize=11, fontweight="bold", ha="left", va="bottom",
              transform=axis.get_yaxis_transform())

    axis.set_ylim(0, 1)
    axis.set_ylabel("IoU")
    axis.set_title("Per-class IoU")
    axis.tick_params(axis="x", rotation=90)
    axis.grid(axis="y", alpha=0.3)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        figure.savefig(os.path.join(save_dir, "per_class_iou.png"), dpi=150)
    plt.show()

    errors = normalized.copy()
    np.fill_diagonal(errors, np.nan)
    vmax = np.nanmax(errors)

    figure, axis = plt.subplots(figsize=(11, 10))
    image = axis.imshow(errors, cmap="Blues", vmin=0, vmax=vmax)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02, label="fraction of ground-truth pixels")

    axis.set_xticks(range(len(names)), names, rotation=90)
    axis.set_yticks(range(len(names)), names)
    axis.set(xlabel="predicted", ylabel="ground truth",
             title="Confusion matrix (row-normalized, diagonal masked)")

    for i in range(errors.shape[0]):
        for j in range(errors.shape[1]):
            value = errors[i, j]
            if not np.isnan(value) and value >= 0.05:
                axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                          color="white" if value > vmax * 0.6 else "black")

    figure.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        figure.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=150)
    plt.show()

  def analyize(self):
    self.summary()
    self.per_class_table()
    self.top_confusions()
    self.print_per_size_iou()
    self.plot_results(self.save_plots)
