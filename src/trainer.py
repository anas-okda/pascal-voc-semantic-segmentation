import os
import torch
from tqdm import tqdm


class Trainer:
  def __init__(self, model, criterion, optimizer, scheduler, device, save_dir, save_model=False, num_classes=21, best_loss=float("inf")):
    self.model = model
    self.criterion = criterion
    self.optimizer = optimizer
    self.scheduler = scheduler
    self.device = device
    self.save_dir = save_dir
    self.num_classes = num_classes
    self.best_loss = best_loss
    self.save_model = save_model

  def train_one_epoch(self, train_loader):
    self.model.train()
    sum_CrossEntropy_loss, sum_Dice_loss = 0.0, 0.0
    number_of_batches = len(train_loader)
    pbar = tqdm(train_loader, desc="train", leave=False)
    
    for i, (images, masks) in enumerate(pbar, start=1):
      images, masks = images.to(self.device), masks.to(self.device)
      self.optimizer.zero_grad()
      CrossEntropy_loss, Dice_loss = self.criterion(self.model(images), masks)
      (CrossEntropy_loss + Dice_loss).backward()
      self.optimizer.step()
      
      sum_CrossEntropy_loss += CrossEntropy_loss.item()
      sum_Dice_loss += Dice_loss.item()
      if i % 50 == 0:
        pbar.set_postfix(cross_entropy_loss=f"{sum_CrossEntropy_loss / i:.3f}", dice_loss=f"{sum_Dice_loss / i:.3f}")
    
    return sum_CrossEntropy_loss / number_of_batches, sum_Dice_loss / number_of_batches 

  @torch.no_grad()
  def validate(self, loader):
    self.model.eval()
    sum_CrossEntropy_loss, sum_Dice_loss = 0.0, 0.0
    number_of_batches = len(loader)
    cm = torch.zeros(self.num_classes, self.num_classes, dtype=torch.long, device=self.device)

    for images, masks in tqdm(loader, desc="val", leave=False):
      images, masks = images.to(self.device), masks.to(self.device)
      logits = self.model(images)
      CrossEntropy_loss, Dice_loss = self.criterion(logits, masks)
      sum_CrossEntropy_loss += CrossEntropy_loss.item()
      sum_Dice_loss += Dice_loss.item()

      valid = masks != 255
      idx = masks[valid] * self.num_classes + logits.argmax(dim=1)[valid] 
      cm += torch.bincount(idx, minlength=self.num_classes * self.num_classes).reshape(self.num_classes, self.num_classes)

    inter = cm.diag().float()
    union = (cm.sum(0) + cm.sum(1) - cm.diag()).float()
    present = union > 0
    
    average_CrossEntropy_loss = sum_CrossEntropy_loss / number_of_batches
    average_Dice_loss = sum_Dice_loss / number_of_batches
    
    return {
        "ce": average_CrossEntropy_loss,
        "dice": average_Dice_loss,
        "total_loss": average_CrossEntropy_loss + average_Dice_loss,
        "mIoU": (inter[present] / union[present]).mean().item(),
    }

  def fit(self, train_loader, val_loader, epochs):
    for epoch in range(1, epochs + 1):
      train_CE_loss, train_Dice_loss = self.train_one_epoch(train_loader)
      val = self.validate(val_loader)
      self.scheduler.step(val["total_loss"])
            
      learning_rates = [group["lr"] for group in self.optimizer.param_groups]
      decoder_learning_rate = learning_rates[-1]
      has_encoder = len(learning_rates) > 1
      learning_rate_text = f"decoder lr {decoder_learning_rate:.1e}"
      if has_encoder:
        learning_rate_text = f"encoder lr {learning_rates[0]:.1e} | " + learning_rate_text

      print(f"Epoch {epoch}/{epochs} | {learning_rate_text}")
      print(f"  train | loss {train_CE_loss + train_Dice_loss:.4f} (CE {train_CE_loss:.4f} + Dice {train_Dice_loss:.4f})")
      print(f"  val   | loss {val['total_loss']:.4f} (CE {val['ce']:.4f} + Dice {val['dice']:.4f}) | mIoU {val['mIoU']:.4f}")
  
      if val_metrics["total_loss"] < self.best_loss:
        self.best_loss = val_metrics["loss"]
        if self.save_model:
          model = getattr(self.model, "module", self.model)  
          torch.save(model.state_dict(), os.path.join(self.save_dir, "best.pt"))

      
