# -*- coding: utf-8 -*-
"""
TensorForge 公共工具模块：配置加载、代理配置、路径管理、IoU计算、YOLO/COCO/JSONL 读写、中文绘图支持。
全部文件 I/O 强制使用 UTF-8 编码，确保 Windows / Linux / macOS 跨平台零乱码。
"""
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_proxy(cfg: Dict[str, Any], disable_proxy: bool = False) -> Dict[str, str]:
    """配置官方 HTTP 代理环境变量，并返回 requests 格式 proxies 字典。"""
    if disable_proxy:
        return {}
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or cfg.get("network", {}).get("proxy", "")
    if proxy:
        # 仅在代理主机可达或显式配置时设置，支持本地无代理环境通过 NO_PROXY / --no-proxy 跳过
        os.environ["HTTP_PROXY"] = proxy
        os.environ["HTTPS_PROXY"] = proxy
        os.environ["http_proxy"] = proxy
        os.environ["https_proxy"] = proxy
        return {"http": proxy, "https": proxy}
    return {}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        else:
            # 16C CPU 环境下显式绑定并行计算线程，避免默认线程不足或过度抢占
            n_threads = min(16, max(4, os.cpu_count() or 8))
            torch.set_num_threads(n_threads)
    except Exception:
        pass


def detect_device_and_profile(cfg: Dict[str, Any], requested_profile: Optional[str] = None) -> Tuple[str, str, Dict[str, Any]]:
    """自动检测 CUDA GPU 或 CPU，并返回 (device_str, profile_name, profile_dict)。"""
    has_cuda = False
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False

    if requested_profile and requested_profile in cfg["training"]["profiles"]:
        prof_name = requested_profile
    else:
        prof_name = "gpu_full" if has_cuda else "cpu_standard"

    device = "0" if has_cuda else "cpu"
    return device, prof_name, cfg["training"]["profiles"][prof_name]


def setup_matplotlib_cn() -> None:
    """配置 matplotlib 中文字体，兼容 Windows (微软雅黑/黑体) 与 macOS/Linux。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_image_unicode(path: Path) -> Optional[np.ndarray]:
    """Windows 中文路径安全读取图像。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def write_image_unicode(path: Path, img: np.ndarray, quality: int = 90) -> bool:
    """Windows 中文路径安全保存图像（JPEG 默认质量 90 控制体积）。"""
    ensure_dir(path.parent)
    ext = path.suffix.lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def parse_yolo_label(label_path: Path) -> List[Dict[str, Any]]:
    """解析 YOLO txt 标注 -> [{'cls': int, 'xc': float, 'yc': float, 'w': float, 'h': float}]。"""
    boxes: List[Dict[str, Any]] = []
    if not label_path.exists():
        return boxes
    with open(label_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:5])
                boxes.append({"cls": cls_id, "xc": xc, "yc": yc, "w": w, "h": h})
            except ValueError:
                continue
    return boxes


def write_yolo_label(label_path: Path, boxes: List[Dict[str, Any]]) -> None:
    ensure_dir(label_path.parent)
    with open(label_path, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write(f"{int(b['cls'])} {b['xc']:.6f} {b['yc']:.6f} {b['w']:.6f} {b['h']:.6f}\n")


def yolo_to_xyxy_norm(b: Dict[str, float]) -> Tuple[float, float, float, float]:
    x1 = max(0.0, b["xc"] - b["w"] / 2.0)
    y1 = max(0.0, b["yc"] - b["h"] / 2.0)
    x2 = min(1.0, b["xc"] + b["w"] / 2.0)
    y2 = min(1.0, b["yc"] + b["h"] / 2.0)
    return x1, y1, x2, y2


def xyxy_norm_to_yolo(x1: float, y1: float, x2: float, y2: float, cls_id: int) -> Dict[str, Any]:
    x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
    x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    xc = x1 + w / 2.0
    yc = y1 + h / 2.0
    return {"cls": int(cls_id), "xc": xc, "yc": yc, "w": w, "h": h}


def box_iou_norm(b1: Dict[str, float], b2: Dict[str, float]) -> float:
    ax1, ay1, ax2, ay2 = yolo_to_xyxy_norm(b1)
    bx1, by1, bx2, by2 = yolo_to_xyxy_norm(b2)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0


def compute_image_stats(img_bgr: np.ndarray) -> Dict[str, float]:
    """计算图像基础质量与光照物理指标（亮度均值、对比度标准差、拉普拉斯清晰度）。"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "width": int(w),
        "height": int(h),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "sharpness_lap": round(laplacian_var, 2),
    }


def save_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def export_coco_json(
    records: List[Dict[str, Any]],
    out_path: Path,
    classes_cfg: Dict[int, Dict[str, str]],
    dataset_root: Path,
) -> None:
    """将标准化样本列表导出为标准 COCO JSON 格式，便于第三方工具直接读取。"""
    categories = [
        {"id": int(cid), "name": info["code"], "supercategory": "road_damage", "name_zh": info["name_zh"]}
        for cid, info in sorted(classes_cfg.items(), key=lambda x: int(x[0]))
    ]
    images = []
    annotations = []
    ann_id = 1
    for img_idx, rec in enumerate(records, start=1):
        w, h = int(rec["width"]), int(rec["height"])
        rel_path = rec["image_rel_path"]
        images.append(
            {
                "id": img_idx,
                "sample_id": rec["sample_id"],
                "file_name": rel_path,
                "width": w,
                "height": h,
                "source": rec["source"],
                "split": rec["split"],
                "batch_id": rec.get("batch_id", "RAW_ORIG"),
                "is_hard": rec.get("is_hard", False),
            }
        )
        for b in rec.get("boxes", []):
            x1, y1, x2, y2 = yolo_to_xyxy_norm(b)
            bx, by = x1 * w, y1 * h
            bw, bh = (x2 - x1) * w, (y2 - y1) * h
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": int(b["cls"]),
                    "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {
        "info": {
            "description": "TensorForge Urban Road Damage High-Quality Dataset",
            "version": "v1.0.0",
            "license": "CC-BY-SA-4.0 (derived from IEEE BigData RDD2022)",
        },
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    save_json(out_path, coco)
