import os

PLATFORM = "kaggle"
GPU_MODE = "multi" 
GPU_INDEX = 0  
NUM_WORKERS = 2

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


def get_device_config(gpu_mode: str = GPU_MODE, gpu_index: int = GPU_INDEX) -> dict:
    if not torch.cuda.is_available():
        return {
            "device": torch.device("cpu"),
            "use_data_parallel": False,
            "device_count": 0,
        }

    device_count = torch.cuda.device_count()

    if gpu_mode == "single":
        safe_index = gpu_index if 0 <= gpu_index < device_count else 0
        return {
            "device": torch.device(f"cuda:{safe_index}"),
            "use_data_parallel": False,
            "device_count": 1,
        }

    if gpu_mode == "multi":
        return {
            "device": torch.device("cuda:0"),
            "use_data_parallel": device_count > 1,
            "device_count": device_count,
        }

    raise ValueError(f"Unsupported gpu_mode: {gpu_mode}")
