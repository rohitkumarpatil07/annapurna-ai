import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.config import CROPS_DIR
from app.model_engine import RiceClassifierEngine


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/test_inference.py <path_to_sample_image>")
        sys.exit(1)

    image_path = Path(sys.argv[1])
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        sys.exit(1)

    print("Loading model...")
    engine = RiceClassifierEngine()
    print(f"Loaded checkpoint: {engine.checkpoint_path.name} on {engine.device}")
    print(f"Classes ({len(engine.class_names)}): {engine.class_names}\n")

    t0 = time.perf_counter()
    result = engine.classify_image(image_path, crops_save_dir=CROPS_DIR / "cli_test")
    elapsed = time.perf_counter() - t0

    print(f"Inference completed in {elapsed:.2f}s")
    print(f"Status:   {result['status']}")
    print(f"Grains:   {result['total_grains']}")
    print(f"Dominant: {result['dominant_variety']} ({result['dominant_percentage']}%)")
    print("\nVariety Breakdown:")
    for row in result["breakdown"]:
        print(f"  - {row['variety']}: {row['count']} grains ({row['percentage']}%)")

    low_conf = sum(1 for g in result["grains"] if g["low_confidence"])
    print(f"\nLow-confidence grains: {low_conf}")
    print(f"Saved crops to: {CROPS_DIR / 'cli_test'}")


if __name__ == "__main__":
    main()