import os

PLATFORM = "kaggle"

def get_env_paths(platform: str = PLATFORM) -> dict:
    if platform == "colab":
        import kagglehub
        voc_path = kagglehub.dataset_download("gopalbhattrai/pascal-voc-2012-dataset")
        sbd_path = kagglehub.dataset_download("anasokda/sbdataset")
        save_dir = "/content/drive/MyDrive/PascalVocSemanticSegmentation"
    elif platform == "kaggle":
        voc_path = "/kaggle/input/datasets/gopalbhattrai/pascal-voc-2012-dataset"
        sbd_path = "/kaggle/input/datasets/anasokda/sbdataset"
        save_dir = "/kaggle/working"
    else:
        raise ValueError(f"Unsupported platform: {platform}")

    os.makedirs(save_dir, exist_ok=True)

    return {
        "voc_path": voc_path,
        "sbd_path": sbd_path,
        "save_dir": save_dir,
        "sbd_ids_path": os.path.join(sbd_path, "dataset", "sbd_all_not_voc_trainval.txt"),
        "voc_ids_path": os.path.join(
            voc_path,
            "VOC2012_train_val",
            "VOC2012_train_val",
            "ImageSets",
            "Segmentation",
            "train.txt",
        ),
        "val_ids_path": os.path.join(
            voc_path,
            "VOC2012_train_val",
            "VOC2012_train_val",
            "ImageSets",
            "Segmentation",
            "val.txt",
        ),
    }
'
