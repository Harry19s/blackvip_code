"""Standalone inference script for BlackVIP (CLIP + Coordinator visual prompting)."""

import argparse
import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from clip import clip
from my_dassl.config import get_cfg_default
from trainers import visual_prompters
from trainers.utils import clip_clipping, load_clip_to_cpu


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def build_inference_cfg(
    backbone: str = "ViT-B/16",
    pt_backbone: str = "vit-mae-base",
    src_dim: int = 1568,
    p_eps: float = 1.0,
    method: str = "coordinator",
):
    """Create a frozen YACS config matching BlackVIP defaults."""
    cfg = get_cfg_default()
    # extend_cfg references args.randomize via module global in train.py only if called;
    # set the fields we need directly after getting default cfg.
    from yacs.config import CfgNode as CN

    cfg.DATASET.SUBSAMPLE_CLASSES = "all"
    cfg.MODEL.BACKBONE.NAME = backbone
    cfg.TRAINER.BLACKVIP = CN()
    cfg.TRAINER.BLACKVIP.METHOD = method
    cfg.TRAINER.BLACKVIP.PT_BACKBONE = pt_backbone
    cfg.TRAINER.BLACKVIP.SRC_DIM = src_dim
    cfg.TRAINER.BLACKVIP.E_OUT_DIM = 0
    cfg.TRAINER.BLACKVIP.P_EPS = p_eps
    cfg.freeze()
    return cfg


def get_preprocess(image_size: int = 224) -> transforms.Compose:
    """Return CLIP-compatible preprocessing transform."""
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


def load_coordinator_weights(coordinator: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    """Load a trained Coordinator decoder checkpoint (my_dassl or raw state_dict)."""
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
    missing, unexpected = coordinator.dec.load_state_dict(cleaned, strict=False)
    print(f"Loaded checkpoint from {ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})")


@torch.no_grad()
def predict_image(
    image_path: str,
    classnames: List[str],
    clip_model: torch.nn.Module,
    coordinator: torch.nn.Module,
    preprocess: transforms.Compose,
    device: torch.device,
    p_eps: float = 1.0,
    template: str = "a photo of a {}.",
    top_k: int = 5,
) -> Tuple[List[Tuple[str, float]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run BlackVIP inference on a single image and return top-k predictions and tensors."""
    pil_img = Image.open(image_path).convert("RGB")
    image_tensor = preprocess(pil_img).unsqueeze(0).to(device)

    prompts_text = [template.format(c.replace("_", " ")) for c in classnames]
    text_tokens = torch.cat([clip.tokenize(p) for p in prompts_text]).to(device)
    text_features = clip_model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    visual_prompt, _ = coordinator(image_tensor)
    prompted_image = clip_clipping(image_tensor + p_eps * visual_prompt)

    image_features = clip_model.encode_image(prompted_image)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    logits = clip_model.logit_scale.exp() * image_features @ text_features.t()
    probs = F.softmax(logits, dim=-1).squeeze(0)

    k = min(top_k, len(classnames))
    top_probs, top_idxs = probs.topk(k)
    results = [(classnames[idx.item()], prob.item()) for idx, prob in zip(top_idxs, top_probs)]
    return results, image_tensor.squeeze(0).cpu(), visual_prompt.squeeze(0).cpu(), prompted_image.squeeze(0).cpu()


def main():
    parser = argparse.ArgumentParser(description="BlackVIP Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to an image file or directory of images")
    parser.add_argument("--classes", type=str, nargs="+", required=True, help="Candidate class names")
    parser.add_argument("--template", type=str, default="a photo of a {}.", help="Text prompt template")
    parser.add_argument("--ckpt", type=str, default="", help="Optional path to trained coordinator checkpoint")
    parser.add_argument("--backbone", type=str, default="ViT-B/16", help="CLIP visual backbone")
    parser.add_argument("--pt-backbone", type=str, default="vit-mae-base", help="Coordinator encoder backbone")
    parser.add_argument("--src-dim", type=int, default=1568, help="Coordinator decoder source dimension")
    parser.add_argument("--p-eps", type=float, default=1.0, help="Visual prompt scale epsilon")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to display")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = build_inference_cfg(
        backbone=args.backbone,
        pt_backbone=args.pt_backbone,
        src_dim=args.src_dim,
        p_eps=args.p_eps,
    )

    clip_model = load_clip_to_cpu(cfg).float().to(device).eval()
    coordinator = visual_prompters.__dict__[cfg.TRAINER.BLACKVIP.METHOD](cfg).to(device).eval()
    if args.ckpt:
        load_coordinator_weights(coordinator, args.ckpt, device)

    preprocess = get_preprocess()
    target = Path(args.image)
    image_paths = (
        sorted([str(p) for p in target.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])
        if target.is_dir()
        else [str(target)]
    )

    for img_path in image_paths:
        results, _, _, _ = predict_image(
            img_path,
            args.classes,
            clip_model,
            coordinator,
            preprocess,
            device,
            p_eps=args.p_eps,
            template=args.template,
            top_k=args.top_k,
        )
        print(f"\nImage: {img_path}")
        for cls_name, prob in results:
            print(f"  {cls_name}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
