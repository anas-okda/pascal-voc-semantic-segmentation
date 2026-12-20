from .deeplabv3plus import DeepLabV3Plus
from .unet import UNet
from .OldUNet import oldUNet

MODELS = {
    "DeepLabV3Plus": DeepLabV3Plus,
    "UNet": UNet,
    "oldUNet": oldUNet
}

__all__ = ["oldUNet", "UNet", "DeepLabV3Plus", "MODELS"]
