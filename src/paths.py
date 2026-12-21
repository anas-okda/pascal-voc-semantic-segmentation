import sys
import os

CHECKPOINT_NAME = "best.pt"

COLAB_OUTPUT_DIR = "/content/drive/MyDrive/PascalVocSemanticSegmentation/"
KAGGLE_OUTPUT_DIR = "/kaggle/working/"
LOCAL_OUTPUT_DIR = "outputs"


def detect_platform() -> str:
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    if "google.colab" in sys.modules:
        return "colab"
    return "local"


def default_output_dir(platform: str) -> str:
    if platform == "kaggle":
        return KAGGLE_OUTPUT_DIR
    if platform == "colab":
        if not os.path.ismount("/content/drive"):
            print("WARNING: Google Drive is not mounted, files saved to the default output_dir will be lost "
                  "when the session ends. Mount Drive or set `paths.output_dir` in configs.yml.")
        return COLAB_OUTPUT_DIR
    if platform == "local":
        return LOCAL_OUTPUT_DIR
    raise ValueError(f"Unsupported platform: {platform!r} (use auto, kaggle, colab or local)")


def resolve_source(spec: str) -> str:
    """Turn `spec` into a local path.

    - an existing local file/folder is used as is
    - `owner/dataset` is a Kaggle dataset handle
    - `owner/model/framework/variation/version[/file]` is a Kaggle model handle
    kagglehub behaves the same everywhere: inside a Kaggle notebook it attaches the resource and
    returns its /kaggle/input/... path, elsewhere it downloads and caches it.
    """
    if os.path.exists(spec):
        return spec

    parts = spec.strip("/").split("/")
    try:
        import kagglehub
        if len(parts) == 2:
            return kagglehub.dataset_download(spec)
        if len(parts) >= 5:
            file_in_model = "/".join(parts[5:]) or None
            return kagglehub.model_download("/".join(parts[:5]), path=file_in_model)
    except Exception as error:
        raise RuntimeError(f"{spec!r} does not exist locally and the Kaggle download failed: {error}") from error

    raise FileNotFoundError(
        f"{spec!r} is not an existing path and does not look like a Kaggle handle "
        f"(owner/dataset or owner/model/framework/variation/version[/file])."
    )


def find_voc_root(base: str, max_depth: int = 3) -> str:
    """Folder that holds ImageSets/, JPEGImages/ and SegmentationClass/ (the layout differs between VOC uploads)."""
    base = os.path.normpath(base)
    for dirpath, dirnames, _ in os.walk(base):
        if os.path.isfile(os.path.join(dirpath, "ImageSets", "Segmentation", "val.txt")):
            return dirpath
        if dirpath[len(base):].count(os.sep) >= max_depth:
            dirnames.clear()
    raise FileNotFoundError(f"Could not find ImageSets/Segmentation/val.txt under {base}")


def get_paths(configs: dict, need_sbd: bool = True, need_weights: bool = False) -> dict:
    """configs comes from load_configs(), so `paths` and `data` are always filled.

    need_sbd     : False for evaluation, so SBD is not downloaded for nothing.
    need_weights : True for evaluation and for resuming training; weights_path stays None otherwise.
    """
    paths_cfg, data_cfg = configs["paths"], configs["data"]

    platform = paths_cfg["platform"]
    if platform == "auto":
        platform = detect_platform()

    save_dir = paths_cfg["output_dir"] or default_output_dir(platform)
    os.makedirs(save_dir, exist_ok=True)

    voc_root = find_voc_root(resolve_source(data_cfg["voc"]))
    segmentation_sets = os.path.join(voc_root, "ImageSets", "Segmentation")

    result = {
        "platform": platform,
        "save_dir": save_dir,
        "voc_ids_path": os.path.join(segmentation_sets, "train.txt"),
        "val_ids_path": os.path.join(segmentation_sets, "val.txt"),
        "sbd_ids_path": None,
        "weights_path": None,
    }

    if need_sbd:
        sbd_path = resolve_source(data_cfg["sbd"])
        result["sbd_ids_path"] = os.path.join(sbd_path, "dataset", "sbd_all_not_voc_trainval.txt")

    if need_weights:
        spec = paths_cfg["weights"]
        weights_path = resolve_source(spec) if spec else os.path.join(save_dir, CHECKPOINT_NAME)
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        result["weights_path"] = weights_path

    return result
