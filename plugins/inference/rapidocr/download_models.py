#!/usr/bin/env python3
"""RapidOCR onnx 权重下载器（自包含、幂等、SHA256 校验）。

The RapidOCR plugin uses 13 pinned ONNX weights (det 5 + cls 2 + rec 6)
from RapidOCR v3.9.0's ModelScope repository. The weights are not committed
(see models/.gitignore); this script downloads them to
``models/<version>/<component>/<file>.onnx`` for a Docker bind mount.

组件与变体对应关系（参见本插件 README.md 的「变体（version × size × lang）」一节）：
  det  原子（detection）：v5 mobile/server + v6 tiny/small/medium
  cls  内化共享（方向，语言/版本无关）：mobile/server
  rec  原子（ocr）：通用(中英) v5 mobile/server + v6 tiny/small/medium、英文 v5 mobile

用法：
  python3 download_models.py            # 下载缺失/校验失败的；已存在且校验通过的跳过
  python3 download_models.py --force    # 全部重下
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_DOWNLOAD_TIMEOUT = 60.0

# (版本, 组件, URL, SHA256)。文件名取 URL basename。
MANIFEST: list[tuple[str, str, str, str]] = [
    (
        "PP-OCRv5",
        "det",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx",
        "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    ),
    (
        "PP-OCRv5",
        "det",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_server.onnx",
        "0f8846b1d4bba223a2a2f9d9b44022fbc22cc019051a602b41a7fda9667e4cad",
    ),
    (
        "PP-OCRv5",
        "cls",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx",
        "54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7",
    ),
    (
        "PP-OCRv5",
        "cls",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv5/cls/ch_PP-LCNet_x1_0_textline_ori_cls_server.onnx",
        "7d3c02ef6c7da8ae08b4347cc7695b2081aae68c325d64375724ecf39c99e743",
    ),
    (
        "PP-OCRv5",
        "rec",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx",
        "5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5",
    ),
    (
        "PP-OCRv5",
        "rec",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_server.onnx",
        "e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a",
    ),
    (
        "PP-OCRv5",
        "rec",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx",
        "c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8",
    ),
    (
        "PP-OCRv6",
        "det",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv6/det/PP-OCRv6_det_tiny.onnx",
        "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5",
    ),
    (
        "PP-OCRv6",
        "det",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
        "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    ),
    (
        "PP-OCRv6",
        "det",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx",
        "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
    ),
    (
        "PP-OCRv6",
        "rec",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_tiny.onnx",
        "e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b",
    ),
    (
        "PP-OCRv6",
        "rec",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
        "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    ),
    (
        "PP-OCRv6",
        "rec",
        "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx",
        "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b",
    ),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_asset(
    url: str,
    dest: Path,
    expected_sha256: str,
    *,
    timeout: float = DEFAULT_DOWNLOAD_TIMEOUT,
) -> str:
    """Download one weight into a unique temp file with timeout and atomic publish."""
    if timeout <= 0:
        raise ValueError("download timeout must be positive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".part",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 — 固定可信 ModelScope URL
                while chunk := resp.read(1 << 20):
                    tmp_file.write(chunk)
                    digest.update(chunk)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        got = digest.hexdigest()
        if got != expected_sha256:
            raise ValueError(
                f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {got}"
            )
        os.replace(tmp_path, dest)
        tmp_path = None
        return got
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="下载 RapidOCR onnx 权重")
    ap.add_argument("--force", action="store_true", help="忽略已存在文件，全部重下")
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="模型输出目录")
    ap.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_DOWNLOAD_TIMEOUT,
        help="单文件下载超时（秒）",
    )
    args = ap.parse_args()
    if args.timeout <= 0:
        ap.error("--timeout must be positive")

    ok = skipped = 0
    for ver, comp, url, sha in MANIFEST:
        dest = args.models_dir / ver / comp / url.rsplit("/", 1)[-1]
        if dest.exists() and not args.force:
            if _sha256(dest) == sha:
                print(f"✓ 跳过（已校验）{dest.relative_to(args.models_dir)}")
                skipped += 1
                continue
            print(f"! 校验不符，重下 {dest.relative_to(args.models_dir)}")
        print(f"↓ 下载 {dest.relative_to(args.models_dir)} …", flush=True)
        try:
            download_asset(url, dest, sha, timeout=args.timeout)
        except ValueError as exc:
            print(f"✗ {exc}", file=sys.stderr)
            return 1
        ok += 1

    print(
        f"\n完成：新下 {ok} · 跳过 {skipped} · 共 {len(MANIFEST)} 个权重 → {args.models_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
