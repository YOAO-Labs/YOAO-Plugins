from pathlib import Path
import subprocess
import sys


def test_installed_vendor_runtime(tmp_path, monkeypatch):
    monkeypatch.delenv("DINO_CONFIG_PATH", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    subprocess.run([sys.executable, "-I", Path(__file__).resolve()], cwd=tmp_path, check=True, timeout=60)


if __name__ == "__main__":
    from groundingdino.datasets import transforms
    from groundingdino.util.inference import predict
    from groundingdino.util.slconfig import SLConfig
    from hydra import compose
    from PIL import Image
    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from predictor import DINO_CONFIGS, SAM2_CONFIGS, dino_config_path

    for config, _ in SAM2_CONFIGS.values():
        assert compose(config_name=config).model._target_ == "sam2.modeling.sam2_base.SAM2Base"

    tiny, _ = SAM2_CONFIGS["tiny"]
    assert not SAM2ImagePredictor(build_sam2(tiny, device="cpu")).model.training
    assert not build_sam2_video_predictor(tiny, device="cpu").training

    for variant, (config, _) in DINO_CONFIGS.items():
        args = SLConfig.fromfile(dino_config_path(config))
        assert args.backbone.startswith(f"swin_{variant}_")

    tensor, _ = transforms.ToTensor()(Image.new("RGB", (4, 3)), None)
    assert tensor.shape == (3, 3, 4)
    assert callable(predict)
