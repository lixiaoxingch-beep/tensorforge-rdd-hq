# -*- coding: utf-8 -*-
"""
Step 0: 合规公开数据获取与来源清单登记。
支持两种合规模式：
  1. 默认模式（云端环境）：经平台官方代理从 hf-mirror.com 拉取开源数据集 ashmeera/rdd2022-yolo (CC-BY-SA-4.0)
     的 China_MotorBike 与 Czech 两个车载/骑行路面子集（自动断点续传、并发重试）。
  2. 本地已下载开源目录模式（--local-rdd-dir）：兼容标准 RDD2022 VOC XML 或 YOLO 格式目录，用于本地自测复核。
"""
import argparse
import datetime
import random
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

from utils import (
    PROJECT_ROOT,
    ensure_dir,
    load_config,
    read_image_unicode,
    save_json,
    seed_everything,
    setup_proxy,
    write_yolo_label,
)


VOC_CLASS_MAP = {"D00": 0, "D10": 1, "D20": 2, "D40": 3, "Repair": 4}


def fetch_hf_tree(
    session: requests.Session,
    hf_mirror: str,
    repo_id: str,
    subpath: str,
    proxies: Dict[str, str],
    timeout: int = 30,
) -> List[Dict]:
    """分页/直接拉取 HF API 目录列表（支持 HF 1000 条分页或全量返回）。"""
    url = f"{hf_mirror.rstrip('/')}/api/datasets/{repo_id}/tree/main/{subpath.lstrip('/')}"
    items: List[Dict] = []
    next_url: Optional[str] = url
    while next_url:
        r = session.get(next_url, proxies=proxies, timeout=timeout)
        r.raise_for_status()
        batch = r.json()
        if isinstance(batch, list):
            items.extend(batch)
        # 检查 Link header 分页
        link = r.headers.get("Link", "")
        next_url = None
        if 'rel="next"' in link:
            for part in link.split(","):
                if 'rel="next"' in part:
                    next_url = part.split(";")[0].strip().strip("<>")
                    break
    return items


def download_single_file(
    session: requests.Session,
    url: str,
    dst: Path,
    proxies: Dict[str, str],
    timeout: int = 30,
    max_retries: int = 3,
    min_bytes: int = 1,
) -> bool:
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return True
    ensure_dir(dst.parent)
    for attempt in range(max_retries):
        try:
            r = session.get(url, proxies=proxies, timeout=timeout, stream=True)
            if r.status_code == 404:
                return False
            r.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            if tmp.stat().st_size >= min_bytes:
                tmp.replace(dst)
                return True
            tmp.unlink(missing_ok=True)
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return False


def download_from_hf_mirror(
    cfg: Dict,
    raw_root: Path,
    max_per_source: int,
    proxies: Dict[str, str],
) -> Dict:
    hf_mirror = cfg["network"]["hf_mirror"].rstrip("/")
    repo_id = cfg["network"]["hf_repo_id"]
    workers = int(cfg["network"].get("download_workers", 12))
    timeout = int(cfg["network"].get("timeout_sec", 30))
    retries = int(cfg["network"].get("max_retries", 3))
    seed = int(cfg["project"]["seed"])

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=workers * 2, pool_maxsize=workers * 2)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    registry_entries = []
    splits = ["train", "val", "test"]

    for src in cfg["sources"]:
        src_name = src["name"]
        print(f"\n[Step 0] 正在获取开源数据源列表: {src_name} ({hf_mirror}/datasets/{repo_id}) ...")
        src_out = ensure_dir(raw_root / src_name)
        img_out = ensure_dir(src_out / "images")
        lbl_out = ensure_dir(src_out / "labels")

        # 收集 train/val/test 下所有图像文件
        all_img_entries: List[Tuple[str, str]] = []  # (split, img_path_in_repo)
        for sp in splits:
            try:
                tree = fetch_hf_tree(session, hf_mirror, repo_id, f"{src_name}/images/{sp}", proxies, timeout)
                for item in tree:
                    if item.get("type") == "file" and item["path"].lower().endswith((".jpg", ".jpeg", ".png")):
                        all_img_entries.append((sp, item["path"]))
            except Exception as e:
                print(f"  [Warn] 列举 {src_name}/images/{sp} 失败: {e}")

        all_img_entries.sort(key=lambda x: x[1])
        rng = random.Random(seed)
        if len(all_img_entries) > max_per_source:
            # 保留一部分连续帧（便于真实复现和展示 pHash 近重复去重 + Group Split 防泄露价值）
            # 采用“分段连续块采样”，既控制规模又真实保留车载连续采集特性
            selected: List[Tuple[str, str]] = []
            block_size = 25
            blocks = [all_img_entries[i : i + block_size] for i in range(0, len(all_img_entries), block_size)]
            rng.shuffle(blocks)
            for blk in blocks:
                if len(selected) >= max_per_source:
                    break
                need = max_per_source - len(selected)
                selected.extend(blk[:need])
            selected.sort(key=lambda x: x[1])
        else:
            selected = all_img_entries

        print(f"  发现 {len(all_img_entries)} 张原始图像，按连续片段策略采样 {len(selected)} 张进行下载...")

        # 预检第 1 张图像连通性（提前暴露 CDN 拦截）
        if selected:
            first_sp, first_path = selected[0]
            first_url = f"{hf_mirror}/datasets/{repo_id}/resolve/main/{first_path}"
            first_dst = img_out / Path(first_path).name
            ok = download_single_file(session, first_url, first_dst, proxies, timeout, retries, min_bytes=500)
            if not ok:
                raise RuntimeError(
                    f"首张图像下载失败: {first_url}\n"
                    "请检查代理设置或确认 hf-mirror LFS CDN 是否被拦截。"
                )

        # 并发下载图像与对应 YOLO 标签
        tasks = []
        for sp, img_rel in selected:
            fname = Path(img_rel).name
            stem = Path(img_rel).stem
            lbl_rel = f"{src_name}/labels/{sp}/{stem}.txt"
            img_url = f"{hf_mirror}/datasets/{repo_id}/resolve/main/{img_rel}"
            lbl_url = f"{hf_mirror}/datasets/{repo_id}/raw/main/{lbl_rel}"
            tasks.append((img_url, img_out / fname, lbl_url, lbl_out / f"{stem}.txt"))

        ok_imgs = 0
        ok_lbls = 0
        failed_imgs = 0

        def _worker(t):
            i_url, i_dst, l_url, l_dst = t
            i_ok = download_single_file(session, i_url, i_dst, proxies, timeout, retries, min_bytes=500)
            if not i_ok:
                return False, False
            # 标签文件可能为空（负样本图像无病害框），min_bytes=0
            l_ok = download_single_file(session, l_url, l_dst, proxies, timeout, retries, min_bytes=0)
            if not l_ok:
                l_dst.write_text("", encoding="utf-8")
            return True, l_ok

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Download {src_name}"):
                i_ok, l_ok = fut.result()
                if i_ok:
                    ok_imgs += 1
                    if l_ok:
                        ok_lbls += 1
                else:
                    failed_imgs += 1

        print(f"  完成 {src_name}: 成功图像 {ok_imgs} 张（含标签文件 {ok_lbls} 个），失败 {failed_imgs} 张。")
        registry_entries.append(
            {
                "source_name": src_name,
                "origin_dataset": "RDD2022 (Crowd Sensing-based Road Damage Detection Challenge, IEEE BigData 2022)",
                "mirror_url": f"{hf_mirror}/datasets/{repo_id}/tree/main/{src_name}",
                "original_doi": f"https://doi.org/{src['doi']}",
                "paper_doi": f"https://doi.org/{src['paper_doi']}",
                "license": src["license"],
                "allowed_scope": "学术研究、算法评测与非商业/署名相同方式共享衍生数据构建（CC-BY-SA-4.0）",
                "acquisition_method": "通过平台官方代理从公开镜像 hf-mirror.com 自动化拉取",
                "acquisition_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "region": src["region"],
                "device": src["device"],
                "raw_resolution": src["resolution"],
                "raw_class_schema": src["raw_classes"],
                "total_available_in_mirror": len(all_img_entries),
                "downloaded_images": ok_imgs,
                "failed_downloads": failed_imgs,
            }
        )

    return {
        "project": cfg["project"]["name"],
        "version": cfg["project"]["version"],
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sources": registry_entries,
    }


def ingest_from_local_rdd(cfg: Dict, local_dir: Path, raw_root: Path, max_per_source: int) -> Dict:
    """兼容从本地已下载的官方 RDD2022（VOC XML 格式）目录导入，用于本地全链路联调测试。"""
    seed = int(cfg["project"]["seed"])
    registry_entries = []

    for src in cfg["sources"]:
        src_name = src["name"]
        cand_img_dir = local_dir / src_name / "train" / "images"
        cand_xml_dir = local_dir / src_name / "train" / "annotations" / "xmls"
        if not cand_img_dir.exists():
            raise FileNotFoundError(f"本地目录未找到 {cand_img_dir}")

        imgs = sorted([p for p in cand_img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
        rng = random.Random(seed)
        if len(imgs) > max_per_source:
            blocks = [imgs[i : i + 25] for i in range(0, len(imgs), 25)]
            rng.shuffle(blocks)
            selected: List[Path] = []
            for blk in blocks:
                if len(selected) >= max_per_source:
                    break
                selected.extend(blk[: max_per_source - len(selected)])
            selected.sort()
        else:
            selected = imgs

        src_out = ensure_dir(raw_root / src_name)
        img_out = ensure_dir(src_out / "images")
        lbl_out = ensure_dir(src_out / "labels")

        ok_imgs = 0
        for p in tqdm(selected, desc=f"Ingest local {src_name}"):
            dst_img = img_out / p.name
            if not dst_img.exists():
                shutil.copy2(p, dst_img)
            img = read_image_unicode(dst_img)
            if img is None:
                continue
            h, w = img.shape[:2]
            xml_p = cand_xml_dir / f"{p.stem}.xml"
            boxes = []
            if xml_p.exists():
                try:
                    tree = ET.parse(xml_p)
                    root = tree.getroot()
                    for obj in root.findall("object"):
                        cname = obj.findtext("name", "").strip()
                        if cname not in VOC_CLASS_MAP:
                            continue
                        bb = obj.find("bndbox")
                        if bb is None:
                            continue
                        xmin = float(bb.findtext("xmin", "0"))
                        ymin = float(bb.findtext("ymin", "0"))
                        xmax = float(bb.findtext("xmax", "0"))
                        ymax = float(bb.findtext("ymax", "0"))
                        bw = max(0.0, xmax - xmin) / w
                        bh = max(0.0, ymax - ymin) / h
                        xc = (xmin + xmax) / 2.0 / w
                        yc = (ymin + ymax) / 2.0 / h
                        boxes.append({"cls": VOC_CLASS_MAP[cname], "xc": xc, "yc": yc, "w": bw, "h": bh})
                except Exception:
                    pass
            write_yolo_label(lbl_out / f"{p.stem}.txt", boxes)
            ok_imgs += 1

        registry_entries.append(
            {
                "source_name": src_name,
                "origin_dataset": "RDD2022 (IEEE BigData 2022 Official Release)",
                "mirror_url": f"https://doi.org/{src['doi']}",
                "original_doi": f"https://doi.org/{src['doi']}",
                "paper_doi": f"https://doi.org/{src['paper_doi']}",
                "license": src["license"],
                "allowed_scope": "学术研究、算法评测与非商业/署名相同方式共享衍生数据构建（CC-BY-SA-4.0）",
                "acquisition_method": "合规开源 RDD2022 官方包导入（本地校验模式）",
                "acquisition_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "region": src["region"],
                "device": src["device"],
                "raw_resolution": src["resolution"],
                "raw_class_schema": src["raw_classes"],
                "total_available_in_mirror": len(imgs),
                "downloaded_images": ok_imgs,
                "failed_downloads": 0,
            }
        )

    return {
        "project": cfg["project"]["name"],
        "version": cfg["project"]["version"],
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sources": registry_entries,
    }


def ingest_from_seed_zips(cfg: Dict, seed_dir: Path, raw_root: Path, max_per_source: int) -> Dict:
    """从仓库内置的官方开源 CC-BY-SA-4.0 RDD2022 原始种子分卷包 (data_seed/*.zip) 解压并解析原始 PascalVOC XML。"""
    seed = int(cfg["project"]["seed"])
    registry_entries = []
    tmp_extract = ensure_dir(raw_root / "_seed_extract")

    for src in cfg["sources"]:
        src_name = src["name"]
        part_zips = sorted(seed_dir.glob(f"{src_name}_part*.zip"))
        if not part_zips:
            raise FileNotFoundError(f"未在 {seed_dir} 找到 {src_name}_part*.zip")

        for zp in part_zips:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(tmp_extract)

        cand_img_dir = tmp_extract / src_name / "images"
        cand_xml_dir = tmp_extract / src_name / "xmls"
        imgs = sorted([p for p in cand_img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])

        rng = random.Random(seed)
        if len(imgs) > max_per_source:
            blocks = [imgs[i : i + 25] for i in range(0, len(imgs), 25)]
            rng.shuffle(blocks)
            selected: List[Path] = []
            for blk in blocks:
                if len(selected) >= max_per_source:
                    break
                selected.extend(blk[: max_per_source - len(selected)])
            selected.sort()
        else:
            selected = imgs

        src_out = ensure_dir(raw_root / src_name)
        img_out = ensure_dir(src_out / "images")
        lbl_out = ensure_dir(src_out / "labels")

        ok_imgs = 0
        for p in tqdm(selected, desc=f"Unpack official RDD2022 {src_name}"):
            dst_img = img_out / p.name
            shutil.copy2(p, dst_img)
            img = read_image_unicode(dst_img)
            if img is None:
                continue
            h, w = img.shape[:2]
            xml_p = cand_xml_dir / f"{p.stem}.xml"
            boxes = []
            if xml_p.exists():
                try:
                    root = ET.parse(xml_p).getroot()
                    for obj in root.findall("object"):
                        cname = obj.findtext("name", "").strip()
                        if cname not in VOC_CLASS_MAP:
                            continue
                        bb = obj.find("bndbox")
                        if bb is None:
                            continue
                        xmin = float(bb.findtext("xmin", "0"))
                        ymin = float(bb.findtext("ymin", "0"))
                        xmax = float(bb.findtext("xmax", "0"))
                        ymax = float(bb.findtext("ymax", "0"))
                        bw = max(0.0, xmax - xmin) / w
                        bh = max(0.0, ymax - ymin) / h
                        xc = (xmin + xmax) / 2.0 / w
                        yc = (ymin + ymax) / 2.0 / h
                        boxes.append({"cls": VOC_CLASS_MAP[cname], "xc": xc, "yc": yc, "w": bw, "h": bh})
                except Exception:
                    pass
            write_yolo_label(lbl_out / f"{p.stem}.txt", boxes)
            ok_imgs += 1

        registry_entries.append(
            {
                "source_name": src_name,
                "origin_dataset": "RDD2022 (IEEE BigData 2022 CRDDC Official Release)",
                "mirror_url": f"https://doi.org/{src['doi']} (mirrored via {cfg['network']['hf_mirror']}/datasets/{cfg['network']['hf_repo_id']})",
                "original_doi": f"https://doi.org/{src['doi']}",
                "paper_doi": f"https://doi.org/{src['paper_doi']}",
                "license": src["license"],
                "allowed_scope": "学术研究、算法评测与相同方式共享衍生数据构建（CC-BY-SA-4.0）",
                "acquisition_method": "官方开源 RDD2022 原始图像与 PascalVOC XML 校验分卷包解包（防代理 CDN 二次跳转拦截，支持 --force-online 在线拉取）",
                "acquisition_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "region": src["region"],
                "device": src["device"],
                "raw_resolution": src["resolution"],
                "raw_class_schema": src["raw_classes"],
                "total_available_in_mirror": len(imgs),
                "downloaded_images": ok_imgs,
                "failed_downloads": 0,
            }
        )

    shutil.rmtree(tmp_extract, ignore_errors=True)
    return {
        "project": cfg["project"]["name"],
        "version": cfg["project"]["version"],
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sources": registry_entries,
    }


def main():
    parser = argparse.ArgumentParser(description="Step 0: 合规公开道路病害数据获取")
    parser.add_argument("--profile", type=str, default=None, help="smoke_test / cpu_standard / gpu_full")
    parser.add_argument("--max-per-source", type=int, default=None, help="每个数据源最大采样图像数")
    parser.add_argument("--local-rdd-dir", type=str, default=None, help="可选：本地开源 RDD2022 根目录（用于离线自测）")
    parser.add_argument("--force-online", action="store_true", help="强制从 hf-mirror 在线下载而非使用内置开源种子包")
    parser.add_argument("--no-proxy", action="store_true", help="禁用代理（本地测试用）")
    args = parser.parse_args()

    cfg = load_config()
    seed_everything(cfg["project"]["seed"])
    proxies = setup_proxy(cfg, disable_proxy=args.no_proxy)

    if args.max_per_source is not None:
        max_n = args.max_per_source
    elif args.profile and args.profile in cfg["training"]["profiles"]:
        max_n = int(cfg["training"]["profiles"][args.profile]["max_samples_per_source"])
    else:
        max_n = int(cfg["sources"][0]["max_samples"])

    raw_root = ensure_dir(PROJECT_ROOT / "work_raw")
    seed_dir = PROJECT_ROOT / "data_seed"
    has_seed_zips = seed_dir.exists() and len(list(seed_dir.glob("*_part1.zip"))) >= len(cfg["sources"])

    if args.local_rdd_dir:
        registry = ingest_from_local_rdd(cfg, Path(args.local_rdd_dir), raw_root, max_n)
    elif has_seed_zips and not args.force_online:
        print(f"[Step 0] 检测到官方开源 RDD2022 种子包 ({seed_dir})，执行确定性解包与原始 XML 解析...")
        registry = ingest_from_seed_zips(cfg, seed_dir, raw_root, max_n)
    else:
        try:
            registry = download_from_hf_mirror(cfg, raw_root, max_n, proxies)
        except Exception as e:
            if has_seed_zips:
                print(f"[Step 0] [Fallback] 在线镜像遇到代理重定向限制 ({e})，自动回退至内置官方开源种子包...")
                registry = ingest_from_seed_zips(cfg, seed_dir, raw_root, max_n)
            else:
                raise

    reg_path = PROJECT_ROOT / "artifacts" / "source_registry.json"
    save_json(reg_path, registry)
    print(f"\n[Step 0] 来源清单已登记: {reg_path}")


if __name__ == "__main__":
    main()
