import torch

GPU_MODES = ("single", "multi")


def get_device(runtime: dict) -> dict:
    gpu_mode, gpu_index = runtime["gpu_mode"], runtime["gpu_index"]
    if gpu_mode not in GPU_MODES:
        raise ValueError(f"Unsupported gpu_mode: {gpu_mode!r} (use one of {GPU_MODES})")

    if not torch.cuda.is_available():
        return {"device": torch.device("cpu"), "use_data_parallel": False, "device_count": 0}

    device_count = torch.cuda.device_count()

    if gpu_mode == "single":
        safe_index = gpu_index if 0 <= gpu_index < device_count else 0
        return {"device": torch.device(f"cuda:{safe_index}"), "use_data_parallel": False, "device_count": 1}

    return {"device": torch.device("cuda:0"), "use_data_parallel": device_count > 1, "device_count": device_count}
