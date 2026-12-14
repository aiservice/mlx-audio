#!/usr/bin/env python3
"""Network/CMS audiobook generator built on audiobook_core."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import requests

from cms_utils import get_book_by_id
from onedrive_paths import OneDrivePaths
from audiobook_core import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TEXT,
    BookItem,
    add_common_arguments,
    apply_voice_mode,
    clean_text_for_split,
    generate_audiobook,
    log,
    print_voices,
    read_cached_chapter,
    prepare_video_cover,
    sanitize_filename,
    strip_html,
)


CATALOG_URL = "http://admin.moujishu.com/files/book/scripts/{audio_url}/catalog.js"
CHAPTER_URL = "http://admin.moujishu.com/api/book/getChapter"
CHAPTER_CRYPT_KEY = "_WYLQWHY_TO_CMS"


def java_sha1prng_key(seed: str) -> bytes:
    first = hashlib.sha1(seed.encode("utf-8")).digest()
    return hashlib.sha1(first).digest()[:16]


def encrypt_chapter_id(chapter_id: str) -> str:
    payload = json.dumps(
        {"i": str(chapter_id)}, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    key_hex = java_sha1prng_key(CHAPTER_CRYPT_KEY).hex()
    try:
        proc = subprocess.run(
            ["openssl", "enc", "-aes-128-ecb", "-K", key_hex, "-nosalt"],
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "需要 openssl 来加密章节 ID；也可以改用本地缓存章节文本，不用 --fetch"
        ) from exc
    return proc.stdout.hex().upper()


def resolve_book_meta(args: argparse.Namespace, book_id: str) -> dict[str, str]:
    if args.demo:
        return {
            "book_name": "演示书籍",
            "audio_url": args.audio_url or "",
        }

    try:
        data = get_book_by_id(book_id)
        return {
            "book_name": str(data.get("bookName") or data.get("book_name") or book_id),
            "audio_url": str(data.get("customerUrl") or data.get("customer_url") or ""),
        }
    except Exception as exc:
        log(f"[warn] getBook 读取失败: {exc}")
        log("[warn] 回退为 book_name=book_id, audio_url 为空")
        return {"book_name": book_id, "audio_url": ""}


def parse_catalog(raw: str) -> list[dict[str, Any]]:
    text = raw.strip()
    if "chapterList" in text:
        match = re.search(r"var\s+chapterList\s*=\s*", text)
        if match:
            text = text[match.end() :]
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("无法从 catalog.js 中解析 chapterList JSON")
        text = text[start : end + 1]

    data = json.loads(text)
    volumes = data.get("bookVolumeList") or []
    if not isinstance(volumes, list):
        raise ValueError("catalog 中 bookVolumeList 不是数组")
    return volumes


def save_catalog_cache(cache_dir: Path, volumes: list[dict[str, Any]]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "catalog.txt").write_text(
        json.dumps({"bookVolumeList": volumes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_demo_cache(cache_dir: Path) -> None:
    catalog = {
        "customer_url": "",
        "bookVolumeList": [
            {
                "volume_name": "",
                "volume_words": len(DEFAULT_TEXT),
                "bookChapterList": [{"id": "demo-001", "chapter_name": "演示章节"}],
            }
        ],
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "catalog.txt").write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (cache_dir / "demo-001.txt").write_text(DEFAULT_TEXT, encoding="utf-8")


def load_catalog(
    args: argparse.Namespace, book_id: str, cache_dir: Path, audio_url: str
) -> list[dict[str, Any]]:
    if args.demo:
        write_demo_cache(cache_dir)
        return parse_catalog((cache_dir / "catalog.txt").read_text(encoding="utf-8"))

    if args.catalog:
        catalog_path = Path(args.catalog)
        if not catalog_path.exists():
            raise FileNotFoundError(f"catalog 不存在: {catalog_path}")
        volumes = parse_catalog(catalog_path.read_text(encoding="utf-8"))
        save_catalog_cache(cache_dir, volumes)
        return volumes

    cached = cache_dir / "catalog.txt"
    if cached.exists():
        log(f"使用缓存目录: {cached}")
        return parse_catalog(cached.read_text(encoding="utf-8"))

    if not audio_url:
        raise SystemExit(
            "缺少目录来源。请用 --catalog 指定 catalog.js/txt，"
            "或确认 getBook 返回了 customerUrl，或先放好 catalog.txt 缓存。"
        )

    url = CATALOG_URL.format(audio_url=audio_url)
    log(f"拉取目录: {url}")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    volumes = parse_catalog(response.text)
    save_catalog_cache(cache_dir, volumes)
    return volumes


def build_items(volumes: list[dict[str, Any]]) -> list[BookItem]:
    chapter_count = sum(len(v.get("bookChapterList") or []) for v in volumes)
    if chapter_count == 0:
        raise SystemExit("目录里没有章节")

    chapter_length = len(str(chapter_count))
    multiple_volume = len(volumes) > 1
    items: list[BookItem] = []

    for volume in volumes:
        chapters = volume.get("bookChapterList") or []
        index = 1
        volume_name = str(volume.get("volume_name") or "")
        prefix = (
            f"{sanitize_filename(volume_name)}_"
            if multiple_volume and volume_name
            else ""
        )
        for chapter in chapters:
            chapter_id = str(chapter.get("id") or "").strip()
            source_name = str(chapter.get("chapter_name") or "未命名章节").strip()
            if chapter_id.isdigit() and int(chapter_id) < 10000:
                index = int(chapter_id)
            output_name = f"{prefix}{index:0{chapter_length}d}.{sanitize_filename(source_name)}"
            items.append(BookItem(chapter_id, source_name, output_name, index))
            index += 1

    return items


def load_chapter_text(item: BookItem, cache_dir: Path, fetch: bool) -> str:
    cached = cache_dir / f"{item.chapter_id}.txt"
    if cached.exists():
        return cached.read_text(encoding="utf-8").strip()

    if not fetch:
        raise FileNotFoundError(
            f"缺少章节文本: {cached}。把文本放到该文件，或加 --fetch 从接口拉取。"
        )

    encrypted_id = encrypt_chapter_id(item.chapter_id)
    response = requests.post(CHAPTER_URL, data={"chapter_id": encrypted_id}, timeout=30)
    response.raise_for_status()

    text = clean_text_for_split(strip_html(response.text))
    if not text:
        raise RuntimeError(f"章节内容为空: {item.source_name}")

    if text.startswith(item.source_name):
        text = item.source_name + "：" + text[len(item.source_name) :]
    else:
        text = item.source_name + "：" + text

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached.write_text(text, encoding="utf-8")
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地 Qwen3-TTS 有声书生成（CMS 网络版）")
    parser.add_argument("--demo", action="store_true", help="用内置示例文本跑完整流程")
    parser.add_argument("--book-id", default=None, help="书籍 ID；--demo 时可用默认值")
    parser.add_argument(
        "--audio-url",
        default=None,
        help="catalog.js 的目录标识；默认从 getBook 的 customerUrl 读取",
    )
    parser.add_argument("--catalog", default=None, help="本地 catalog.js 或 catalog.txt 路径")
    parser.add_argument("--fetch", action="store_true", help="允许从接口拉取章节文本")
    add_common_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_voices:
        print_voices()
        return

    apply_voice_mode(args)

    book_id = args.book_id or ("demo" if args.demo else None)
    if not book_id:
        raise SystemExit("请提供 --book-id，或使用 --demo")

    image_path = prepare_video_cover(args, book_id)

    book_meta = resolve_book_meta(args, book_id)
    book_name = book_meta["book_name"]
    audio_url = args.audio_url or book_meta["audio_url"]

    cache_dir = Path(args.cache_dir) / book_id
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = OneDrivePaths.get_root() / book_id
    output_dir.mkdir(parents=True, exist_ok=True)

    volumes = load_catalog(args, book_id, cache_dir, audio_url)
    items = build_items(volumes)

    log(f"book_id:     {book_id}")

    def chapter_loader(item: BookItem) -> str:
        return load_chapter_text(item, cache_dir, args.fetch)

    generate_audiobook(
        items,
        args,
        cache_dir,
        output_dir,
        book_name,
        chapter_loader,
        image_path,
    )


if __name__ == "__main__":
    main()
