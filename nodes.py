import os
import torch
import numpy as np
import torch.nn.functional as F
import folder_paths
import comfy.model_management as mm
import comfy.utils

from .config import get_matanyone2_config

# Register model folder
MODELS_DIR = os.path.join(folder_paths.models_dir, "matanyone2")
os.makedirs(MODELS_DIR, exist_ok=True)
folder_paths.add_model_folder_path("matanyone2", MODELS_DIR)

PRETRAIN_URL = "https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth"


class LoadMatAnyone2Model:
    @classmethod
    def INPUT_TYPES(cls):
        checkpoints = folder_paths.get_filename_list("matanyone2")
        if not checkpoints:
            checkpoints = ["matanyone2.pth (auto-download)"]
        return {
            "required": {
                "checkpoint": (checkpoints, {"default": checkpoints[0]}),
            },
        }

    RETURN_TYPES = ("MATANYONE2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "video/matting"

    def load_model(self, checkpoint):
        device = mm.get_torch_device()

        # Resolve checkpoint path
        if "auto-download" in checkpoint:
            ckpt_path = os.path.join(MODELS_DIR, "matanyone2.pth")
            if not os.path.exists(ckpt_path):
                print("[MatAnyone2] Downloading checkpoint...")
                import urllib.request
                urllib.request.urlretrieve(PRETRAIN_URL, ckpt_path)
                print("[MatAnyone2] Download complete.")
        else:
            ckpt_path = folder_paths.get_full_path("matanyone2", checkpoint)

        cfg = get_matanyone2_config(ckpt_path)

        from matanyone2.model.matanyone2 import MatAnyone2
        model = MatAnyone2(cfg, single_object=True).to(device).eval()
        weights = torch.load(ckpt_path, map_location=device)
        model.load_weights(weights)

        print(f"[MatAnyone2] Model loaded on {device}")
        return ({"model": model, "cfg": cfg, "device": device},)


def _video_to_frames(video):
    """Convert ComfyUI VIDEO type to IMAGE frames tensor [B,H,W,C]."""
    components = video.get_components()
    return components.images


def _auto_segment_person(image_bhwc, device):
    """Auto-generate a person mask from the first frame using DeepLabV3.
    image_bhwc: [B,H,W,C] float 0-1. Uses first frame only.
    Returns: numpy uint8 [H,W] mask 0-255.
    """
    from torchvision.models.segmentation import deeplabv3_resnet50
    from torchvision import transforms

    seg_model = deeplabv3_resnet50(pretrained=True).to(device).eval()

    frame = image_bhwc[0]  # [H,W,C]
    h, w = frame.shape[0], frame.shape[1]

    # Normalize for DeepLabV3
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    inp = normalize(frame.permute(2, 0, 1)).unsqueeze(0).to(device)  # [1,3,H,W]

    with torch.no_grad():
        out = seg_model(inp)["out"]  # [1,21,H,W]
        pred = out.argmax(1).squeeze(0)  # [H,W]

    # COCO person class = 15
    person_mask = (pred == 15).float()

    # Clean up segmentation model
    del seg_model

    mask_np = (person_mask.cpu().numpy() * 255).astype(np.uint8)
    return mask_np


class MatAnyone2Run:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_pipe": ("MATANYONE2_MODEL",),
                "warmup_frames": ("INT", {"default": 10, "min": 0, "max": 50, "step": 1}),
                "erode_kernel": ("INT", {"default": 10, "min": 0, "max": 50, "step": 1}),
                "dilate_kernel": ("INT", {"default": 10, "min": 0, "max": 50, "step": 1}),
                "max_size": ("INT", {"default": -1, "min": -1, "max": 4096, "step": 1}),
            },
            "optional": {
                "images": ("IMAGE",),
                "video": ("VIDEO",),
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("MASK", "IMAGE", "IMAGE")
    RETURN_NAMES = ("alpha_mattes", "matte_video", "foreground")
    FUNCTION = "run_matting"
    CATEGORY = "video/matting"

    @torch.inference_mode()
    def run_matting(self, model_pipe, warmup_frames, erode_kernel, dilate_kernel, max_size, images=None, video=None, mask=None):
        from matanyone2.inference.inference_core import InferenceCore
        from matanyone2.utils.inference_utils import gen_dilate, gen_erosion

        # Accept either images or video input
        if images is None and video is not None:
            images = _video_to_frames(video)
        if images is None:
            raise ValueError("Either 'images' or 'video' input is required")

        model = model_pipe["model"]
        cfg = model_pipe["cfg"]
        device = model_pipe["device"]

        # Auto-generate mask if not provided
        if mask is not None:
            mask_np = (mask[0].cpu().numpy() * 255).astype(np.uint8)
        else:
            print("[MatAnyone2] No mask provided — auto-detecting person in first frame...")
            mask_np = _auto_segment_person(images, device)

        # Create fresh processor each run (it accumulates memory state)
        processor = InferenceCore(model, cfg=cfg, device=device)

        n_frames = images.shape[0]
        n_warmup = warmup_frames

        # Convert ComfyUI IMAGE [B,H,W,C] float 0-1 → [B,C,H,W] float 0-1
        frames = images.permute(0, 3, 1, 2).float()  # BCHW

        # Prepend warmup copies of first frame
        if n_warmup > 0:
            warmup = frames[0:1].repeat(n_warmup, 1, 1, 1)
            frames = torch.cat([warmup, frames], dim=0)

        total_len = frames.shape[0]

        # Optional resize
        resized = False
        orig_h, orig_w = frames.shape[2], frames.shape[3]
        if max_size > 0:
            min_side = min(orig_h, orig_w)
            if min_side > max_size:
                new_h = int(orig_h / min_side * max_size)
                new_w = int(orig_w / min_side * max_size)
                frames = F.interpolate(frames, size=(new_h, new_w), mode="area")
                resized = True

        # Erode/dilate the mask
        if dilate_kernel > 0:
            mask_np = gen_dilate(mask_np, dilate_kernel, dilate_kernel)
        if erode_kernel > 0:
            mask_np = gen_erosion(mask_np, erode_kernel, erode_kernel)

        mask_tensor = torch.from_numpy(mask_np).float().to(device)

        if resized:
            mask_tensor = F.interpolate(
                mask_tensor.unsqueeze(0).unsqueeze(0),
                size=(new_h, new_w), mode="nearest"
            )[0, 0]

        # Run inference
        pbar = comfy.utils.ProgressBar(total_len)
        alpha_list = []
        objects = [1]

        for ti in range(total_len):
            image = (frames[ti]).to(device)  # [C,H,W] float 0-1

            if ti == 0:
                # Encode the given mask
                output_prob = processor.step(image, mask_tensor, objects=objects)
                # First frame prediction
                output_prob = processor.step(image, first_frame_pred=True)
            elif ti <= n_warmup:
                output_prob = processor.step(image, first_frame_pred=True)
            else:
                output_prob = processor.step(image)

            # Convert to alpha
            alpha = processor.output_prob_to_mask(output_prob)  # [H,W] float 0-1

            # Only keep non-warmup frames
            if ti >= n_warmup:
                if resized:
                    alpha = F.interpolate(
                        alpha.unsqueeze(0).unsqueeze(0),
                        size=(orig_h, orig_w), mode="bilinear", align_corners=False
                    )[0, 0]
                alpha_list.append(alpha.cpu())

            pbar.update(1)

        # Stack alphas → [B,H,W]
        alpha_mattes = torch.stack(alpha_list, dim=0).clamp(0, 1)

        # Matte video: white on black [B,H,W,3]
        matte_video = alpha_mattes.unsqueeze(-1).repeat(1, 1, 1, 3)

        # Foreground: images * alpha → [B,H,W,C]
        foreground = images * alpha_mattes.unsqueeze(-1)

        return (alpha_mattes, matte_video, foreground)


NODE_CLASS_MAPPINGS = {
    "LoadMatAnyone2Model": LoadMatAnyone2Model,
    "MatAnyone2Run": MatAnyone2Run,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadMatAnyone2Model": "Load MatAnyone2 Model",
    "MatAnyone2Run": "MatAnyone2 Video Matting",
}
