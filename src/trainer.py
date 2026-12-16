if __name__ == '__main__':

  train_dataset = CombinedSegDataset(voc_ids_path=train_ids_path, sbd_ids_path=sbd_filtered_ids_path, transform=get_train_transform())
  trainLoader = DataLoader(train_dataset, batch_size = 32, shuffle = True, num_workers = 2, pin_memory = True, persistent_workers = True)

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  mymodel = DeepLabV3Plus().to(device)

  criterion = DiceCELoss()

  for param in mymodel.encoder.parameters():
      param.requires_grad = False

  decoder_params = [
      p for name, p in mymodel.named_parameters()
      if p.requires_grad and not name.startswith("encoder.")
  ]

  optimizer = torch.optim.Adam([
      {"params": decoder_params, "lr": 1e-4},
  ])

  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=5
  )

  checkpoint = torch.load('/content/drive/MyDrive/PascalVocSemanticSegmentation/SBDatasetCombined_epoch43Weights.pt')
  mymodel.load_state_dict(checkpoint['model_state_dict'])
  optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
  scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

  num_classes = 21
  mymodel.train()
  num_batches = len(trainLoader)
  for epoch in range(0, 11) :

    sum_loss = 0.0
    sum_loss1 = 0.0
    sum_loss2 = 0.0
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
    for i, (img, seg) in enumerate(trainLoader):

      img, seg = img.to(device), seg.to(device)
      optimizer.zero_grad()

      outputs = mymodel(img)

      loss1, loss2 = criterion(outputs, seg)
      loss = loss1 + loss2

      loss.backward()
      optimizer.step()
      print(f'batch {i} ,total loss = {loss.item()}\n CrossEntropy loss = {loss1} ,Dice loss = {loss2}\n')

      sum_loss += loss.item()
      sum_loss1 += loss1.item()
      sum_loss2 += loss2.item()

      with torch.no_grad():
        pred = outputs.argmax(1)
        mask = seg != 255
        idx = seg[mask] * num_classes + pred[mask]   # row = true, col = pred
        cm += torch.bincount(idx, minlength=num_classes**2).reshape(num_classes, num_classes)


    cm_np = cm.cpu().numpy().astype('float64')
    bg_tp = cm_np[0, 0]
    cm_np[0, 0] = np.nan

    print(f'back ground TP = {bg_tp}')
    fig = px.imshow(
        cm_np,
        x=labels,
        y=labels,
        text_auto='.2f',
        color_continuous_scale='Blues',
        labels=dict(x="Predicted", y="True"),
        title='Train Confusion Matrix'
    )

    fig.update_layout(
        width=850, height=850,
        xaxis=dict(tickangle=-90, tickfont=dict(size=10)),
        yaxis=dict(tickfont=dict(size=10)),
        title_font_size=16
    )
    fig.update_traces(textfont=dict(size=9))
    fig.show()

    report_from_cm(cm, labels)

    average_loss = sum_loss/num_batches
    average_loss1 = sum_loss1/num_batches
    average_loss2 = sum_loss2/num_batches

    scheduler.step(average_loss)
    print('epoch', epoch, ': total loss=', average_loss,'\n CrossEntropy loss =', average_loss1, ',Dice loss =', average_loss2)
    gc.collect()


    save_path = os.path.join(save_dir, f'deeplabv3+_epoch{epoch}Weights.pt')
    torch.save({'model_state_dict': mymodel.state_dict(),'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                }, save_path
    )
