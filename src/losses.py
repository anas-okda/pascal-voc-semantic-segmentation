import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
  def __init__(self):
    super().__init__()
    self.epsilon = 1e-7

  def forward(self, logits, ground_truth):
    probs = F.softmax(logits, dim=1) # [B, 21, H, W]
    idx = torch.arange(probs.size(1), device = probs.device).view(1, -1, 1, 1)
    idx = (idx==ground_truth.unsqueeze(1)).to(probs.dtype)
    mask = (ground_truth!=255).unsqueeze(1)
    yipi = probs * idx
    yi = torch.sum(idx, dim = (0, 2, 3))
    pi = torch.sum(probs * mask , dim = (0, 2, 3))

    Dice_score = ((2 * torch.sum(yipi, dim=(0, 2, 3)) + self.epsilon ) / (yi + pi + self.epsilon))

    present = yi > 0
    Dice_score = Dice_score[present].mean()

    return -torch.log(Dice_score)


class DiceCELoss(nn.Module):
  def __init__(self):
    super().__init__()
    self.criterion1 = nn.CrossEntropyLoss(ignore_index=255)
    self.criterion2 = DiceLoss()

  def forward(self, logits, gt):
    ce_loss = self.criterion1(logits, gt)
    dice_loss = self.criterion2(logits, gt)
    loss = ce_loss + dice_loss
    return loss
    




