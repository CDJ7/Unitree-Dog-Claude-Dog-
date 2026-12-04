"""One place that puts the work on the GPU (NVIDIA RTX 4000 Ada, 12 GB on the lab laptop).

    from gpu import setup_gpu
    device = setup_gpu()                    # "cuda" if PyTorch sees the GPU, else "cpu"
    model.to(device)                        # any torch model
    yolo.predict(img, device=device, quantize=16 if device == "cuda" else None)  # ultralytics: FP16 on the GPU

What runs where:
  * YOLO-World object detection (perception/poi_detector.py): GPU, FP16.
  * TD7 local-driving policy training (APEx-2.0 apex_rl, train_td7.py --device cuda): GPU. One gradient step per
    environment step on 256-wide networks; the environment itself stays on the CPU.
  * PPO with small MLPs (Stable-Baselines3): CPU is as fast (the bottleneck is the environments).
  * Stain colour blobs (OpenCV) and the crime-path reasoning: CPU, they take milliseconds.
"""
import logging
import os

log = logging.getLogger("gpu")


def setup_gpu(prefer="auto", seed=None):
    """Pick the device and turn on the fast-math settings for Ada GPUs. Returns "cuda" or "cpu".
    prefer: "auto" | "cuda" | "cpu" (or set CRIME_DOG_DEVICE)."""
    import torch
    prefer = os.environ.get("CRIME_DOG_DEVICE", prefer)
    if prefer == "cpu" or not torch.cuda.is_available():
        if prefer == "cuda":
            raise RuntimeError("CUDA requested but PyTorch sees no GPU (check `nvidia-smi` and the torch build)")
        log.info("Device: cpu")
        return "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True        # TF32 tensor cores for float32 matmuls (Ampere/Ada)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True               # pick the fastest conv kernels for fixed input sizes
    torch.set_float32_matmul_precision("high")
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    p = torch.cuda.get_device_properties(0)
    log.info("Device: cuda (%s, %.1f GB)", p.name, p.total_memory / 2**30)
    return "cuda"
