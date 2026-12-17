import os
import torch


class Trainer:
  def __init__(self, model, criterion, optimizer, scheduler, device, save_dir):
    self.model = model
    self.criterion = criterion
    self.optimizer = optimizer
    self.scheduler = scheduler
    self.device = device
    self.save_dir = save_dir

  def train_one_epoch(self, train_loader):
    self.model.train()
    sum_CrossEntropy_loss = 0.0
    sum_Dice_loss = 0.0
    number_of_batches = len(train_loader)
    
    for i, (input, ground_truth) in enumerate(train_loader):
      input, ground_truth = input.to(self.device), ground_truth.to(self.device)
      self.optimizer.zero_grad()
      output = self.model(input)
      CrossEntropy_loss, Dice_loss = self.criterion(output, ground_truth)
      DiceCE_loss = CrossEntropy_loss + Dice_loss
      DiceCE_loss.backward()
      self.optimizer.step()
      print(f'batch {i} ,total loss = {DiceCE_loss.item()}\n CrossEntropy loss = {CrossEntropy_loss} ,Dice loss = {Dice_loss}\n')
      sum_CrossEntropy_loss += CrossEntropy_loss.item()
      sum_Dice_loss += Dice_loss.item()

    average_CrossEntropy_loss = sum_CrossEntropy_loss / number_of_batches
    average_Dice_loss = sum_Dice_loss / number_of_batches
    
    return average_CrossEntropy_loss, average_Dice_loss    

  @torch.no_grad()
  def evaluate(self, loader):
    self.model.eval()
    sum_CrossEntropy_loss = 0.0
    sum_Dice_loss = 0.0
    number_of_batches = len(val_loader)

    for i, (input, ground_truth) in enumerate(val_loader):
      input, ground_truth = input.to(self.device), ground_truth.to(self.device)
      output = self.model(input)
      CrossEntropy_loss, Dice_loss = self.criterion(output, ground_truth)
      DiceCE_loss = CrossEntropy_loss + Dice_loss
      print(f'EVALUATION :\nbatch {i} ,total loss = {DiceCE_loss.item()}\n CrossEntropy loss = {CrossEntropy_loss} ,Dice loss = {Dice_loss}\n')
      sum_CrossEntropy_loss += CrossEntropy_loss.item()
      sum_Dice_loss += Dice_loss.item()

    average_CrossEntropy_loss = sum_CrossEntropy_loss / number_of_batches
    average_Dice_loss = sum_Dice_loss / number_of_batches
    self.scheduler.step(average_CrossEntropy_loss + average_Dice_loss)
    
    return average_CrossEntropy_loss, average_Dice_loss

  def fit(self, train_loader, val_loader, epochs):
    for epoch in range(1, epochs + 1):
      train_CE_loss, train_Dice_loss = self.train_one_epoch(train_loader)
      val_CE_loss, val_Dice_loss = self.evaluate(val_loader)
      train_total_loss = train_CE_loss + train_Dice_loss
      val_total_loss = val_CE_loss + val_Dice_loss
      print(
          f"Epoch [{epoch}/{epochs}] -\n"
          f" Train total Loss: {train_total_loss:.4f} | Train CrossEntropy Loss: {train_CE_loss:.4f} | Train Dice Loss: {train_Dice_loss:.4f}\n"
          f" Val total Loss: {val_total_loss:.4f} | Val CrossEntropy Loss: {val_CE_loss:.4f} | Val Dice Loss: {val_Dice_loss:.4f}\n"
      )
      model = getattr(self.model, "module", self.model)  # بيشيل غلاف DataParallel
      torch.save(model.state_dict(), os.path.join(self.save_dir, "best.pt"))
      
        
