from .deeplabv3plus import DeepLabV3Plus
from .unet import UNet

MODELS = {
    "DeepLabV3Plus": DeepLabV3Plus,
    "UNet": UNet,
}

__all__ = ["UNet", "DeepLabV3Plus", "MODELS"]
