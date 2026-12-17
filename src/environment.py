import os
import torch

def get_env_paths(platform: str) -> dict:
    if platform == "colab":
        import kagglehub
        voc_path = kagglehub.dataset_download("gopalbhattrai/pascal-voc-2012-dataset")
        sbd_path = kagglehub.dataset_download("anasokda/sbdataset")
        save_dir = "/content/drive/MyDrive/PascalVocSemanticSegmentation"
        model_dir = kagglehub.model_download("anasokda/deeplabv3-epoch22/pytorch/default/1", path="deeplabv3+_epoch22Weights.pt")
        best_weights = os.path.join(model_dir, "deeplabv3+_epoch22Weights.pt")
    elif platform == "kaggle":
        voc_path = "/kaggle/input/datasets/gopalbhattrai/pascal-voc-2012-dataset"
        sbd_path = "/kaggle/input/datasets/anasokda/sbdataset"
        save_dir = "/kaggle/working/output"
        best_weights = "/kaggle/input/models/anasokda/deeplabv3-epoch22/pytorch/default/1/deeplabv3+_epoch22Weights.pt"
    else:
        raise ValueError(f"Unsupported platform: {platform}")

    os.makedirs(save_dir, exist_ok=True)

    return {
        "best_weights": best_weights,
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


def get_device_config(gpu_mode: str, gpu_index: int) -> dict:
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
