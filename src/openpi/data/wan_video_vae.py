"""Frozen Wan2.1 target codec used by offline video preprocessing."""

from pathlib import Path

import cv2
from diffusers import AutoencoderKLWan
import numpy as np
import torch

from openpi.data.future_video import HEIGHT
from openpi.data.future_video import MOSAIC_CANVASES
from openpi.data.future_video import VAE_ID
from openpi.data.future_video import VAE_REVISION
from openpi.data.future_video import WAN22_VAE_ID
from openpi.data.future_video import WAN22_VAE_REVISION
from openpi.data.future_video import WIDTH
from openpi.data.future_video import FutureVideoLayout
from openpi.data.future_video import video_latent_shape


def resize_frame(rgb: np.ndarray, *, size: tuple[int, int] = (HEIGHT, WIDTH)) -> np.ndarray:
    height, width = rgb.shape[:2]
    target_h, target_w = size
    scale = min(target_h / height, target_w / width)
    new_h, new_w = round(height * scale), round(width * scale)
    image = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    top, left = (target_h - new_h) // 2, (target_w - new_w) // 2
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = image
    return canvas


class FrozenWanVideoVAE:
    def __init__(
        self, device: str = "cuda", *, local_path: Path | None = None, layout: FutureVideoLayout = "wan21_separate"
    ):
        mosaic = layout in MOSAIC_CANVASES
        height, width = MOSAIC_CANVASES.get(layout, (HEIGHT, WIDTH))
        self.frame_shape = height, width, 3
        stride = 16 if mosaic else 8
        self.codec_spatial_shape = height // stride, width // stride
        self.latent_shape = video_latent_shape(layout)
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        model_id = WAN22_VAE_ID if mosaic else VAE_ID
        revision = WAN22_VAE_REVISION if mosaic else VAE_REVISION
        source = {"subfolder": "vae", "revision": revision} if local_path is None else {}
        self.model = (
            AutoencoderKLWan.from_pretrained(local_path or model_id, torch_dtype=self.dtype, **source)
            .eval()
            .requires_grad_(requires_grad=False)
            .to(self.device)
        )
        self.mean = torch.tensor(self.model.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.model.config.latents_std, device=self.device).view(1, -1, 1, 1, 1)

    @torch.inference_mode()
    def encode(self, rgb: np.ndarray) -> np.ndarray:
        """Encode uint8 RGB clips [B, 5, H, W, 3] to packed normalized FP16."""
        if rgb.ndim != 5 or rgb.shape[1:] != (5, *self.frame_shape) or rgb.dtype != np.uint8:
            raise ValueError("Wan expects 5 resized uint8 RGB frames per sample")
        inputs = torch.as_tensor(rgb, device=self.device).permute(0, 4, 1, 2, 3)
        inputs = inputs.to(self.dtype).div_(127.5).sub_(1).contiguous()
        z = (self.model.encode(inputs).latent_dist.mode().float() - self.mean) / self.std
        if z.shape[-2:] != self.codec_spatial_shape:
            raise ValueError(f"Unexpected Wan latent geometry: {z.shape}")
        if z.shape[-2] % 2:
            z = torch.nn.functional.pad(z, (0, 0, 0, 1))
        frames, height, width, features = self.latent_shape
        packed = z.reshape(len(rgb), features // 4, frames, height, 2, width, 2)
        packed = packed.permute(0, 2, 3, 5, 4, 6, 1).reshape(len(rgb), *self.latent_shape)
        return packed.to(dtype=torch.float16, device="cpu").numpy()

    @torch.inference_mode()
    def decode(self, packed: np.ndarray) -> np.ndarray:
        frames, height, width, features = self.latent_shape
        batch = len(packed)
        z = torch.as_tensor(packed, device=self.device, dtype=torch.float32)
        z = z.reshape(batch, frames, height, width, 2, 2, features // 4)
        z = z.permute(0, 6, 1, 2, 4, 3, 5).reshape(batch, features // 4, frames, height * 2, width * 2)
        z = z[..., : self.codec_spatial_shape[0], :]
        rgb = self.model.decode((z * self.std + self.mean).to(self.dtype)).sample.float()
        return rgb.permute(0, 2, 3, 4, 1).add(1).mul(127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
