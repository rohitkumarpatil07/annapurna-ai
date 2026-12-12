import sys
from pathlib import Path
import torch


def inspect(ckpt_path: str):
    path = Path(ckpt_path)
    if not path.exists():
        print(f"File not found: {path}")
        return

    print(f"Inspecting: {path.name} ({path.stat().st_size / (1024 * 1024):.2f} MB)\n")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    print("Top-level type:", type(ckpt))
    if isinstance(ckpt, dict):
        print("Top-level keys:", list(ckpt.keys()))
        for k in ["classes", "class_names", "idx_to_class", "class_to_idx", "arch", "model_name", "img_size", "epoch", "val_acc"]:
            if k in ckpt:
                print(f"  {k}: {ckpt[k]}")
        state_dict = (
            ckpt.get("model_state_dict")
            or ckpt.get("state_dict")
            or ckpt.get("model")
            or ckpt
        )
    else:
        state_dict = ckpt.state_dict() if hasattr(ckpt, "state_dict") else {}

    if isinstance(state_dict, dict):
        keys = list(state_dict.keys())
        print(f"\nTotal state_dict tensors: {len(keys)}")
        print("First 5 keys:", keys[:5])
        print("Last 5 keys:", keys[-5:])
        for k in reversed(keys):
            tensor = state_dict[k]
            if isinstance(tensor, torch.Tensor) and "weight" in k and tensor.ndim == 2:
                print(f"\nClassifier head detected -> {k}: shape {tuple(tensor.shape)}")
                print(f"  -> Output classes: {tensor.shape[0]}, In features: {tensor.shape[1]}")
                break


if __name__ == "__main__":
    if len(sys.argv) < 2:
        pths = list(Path("weights").glob("*.pth")) + list(Path("weights").glob("*.pt"))
        if not pths:
            print("Usage: python scripts/inspect_checkpoint.py weights/<your_model>.pth")
            sys.exit(1)
        inspect(str(pths[0]))
    else:
        inspect(sys.argv[1])