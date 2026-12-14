#!/usr/bin/env python3
"""Generate an audiobook from a local EPUB file without network access."""

from __future__ import annotations

import argparse
import html
import json
import posixpath
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urldefrag
from xml.etree import ElementTree as ET

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audiobook_core import (
    DEFAULT_OUTPUT_DIR,
    BookItem,
    add_common_arguments,
    apply_voice_mode,
    clean_text_for_split,
    generate_audiobook,
    log,
    prepare_video_cover,
    print_voices,
    read_cached_chapter,
    sanitize_filename,
)

from onedrive_paths import OneDrivePaths


@dataclass
class EpubChapter:
    title: str
    text: str
    href: str
    chapter_id: str
    output_name: str


class _EpubTextExtractor(HTMLParser):
    """Extract readable text and likely chapter title from XHTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self.skip_depth = 0
        self.title_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.skip_depth += 1
        elif tag in {"h1", "h2", "h3", "title"}:
            if not self.skip_depth and not self.title_depth:
                self.title_depth += 1
                self.parts.append("\n")
        elif tag in {"p", "br", "div", "li", "blockquote"}:
            if not self.skip_depth:
                self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag in {"h1", "h2", "h3", "title"} and self.title_depth:
            self.title_depth -= 1
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        self.parts.append(data)
        if self.title_depth:
            self.title_parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)

    def title(self) -> str:
        return "".join(self.title_parts).strip()


def normalize_href(href: str) -> str:
    href = urldefrag(unquote(href))[0]
    return posixpath.normpath(href).lstrip("./")


def resolve_href(opf_path: str, href: str) -> str:
    base = posixpath.dirname(opf_path)
    return normalize_href(posixpath.join(base, href))


def find_root_opf(archive: zipfile.ZipFile) -> str:
    names = set(archive.namelist())
    if "META-INF/container.xml" in names:
        root = ET.fromstring(archive.read("META-INF/container.xml"))
        for node in root.iter():
            if node.tag.endswith("rootfile"):
                full_path = node.get("full-path")
                if full_path:
                    return normalize_href(full_path)
    for name in names:
        if name.lower().endswith(".opf"):
            return normalize_href(name)
    raise RuntimeError("EPUB 里找不到 OPF 文件")


def parse_toc_entries(
    archive: zipfile.ZipFile, nav_path: str | None
) -> list[tuple[str, str]]:
    """Return ordered (resolved_href, title) entries from EPUB TOC."""
    result: list[tuple[str, str]] = []
    if not nav_path or nav_path not in archive.namelist():
        return result

    raw = archive.read(nav_path).decode("utf-8", errors="ignore")
    if nav_path.lower().endswith(".ncx"):
        root = ET.fromstring(raw)
        for nav_point in root.iter():
            if not nav_point.tag.endswith("navPoint"):
                continue
            label = ""
            src = ""
            for child in nav_point.iter():
                if child.tag.endswith("text") and not label:
                    label = (child.text or "").strip()
                if child.tag.endswith("content") and not src:
                    src = child.get("src", "")
            if label and src:
                resolved = normalize_href(posixpath.join(posixpath.dirname(nav_path), src))
                result.append((resolved, label))
        return result

    pattern = re.compile(r"<a\b[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", re.S | re.I)
    for href, inner in pattern.findall(raw):
        title = re.sub(r"<[^>]+>", "", inner)
        title = html.unescape(title).strip()
        if not title:
            continue
        resolved = normalize_href(posixpath.join(posixpath.dirname(nav_path), href))
        result.append((resolved, title))
    return result


def parse_nav_map(archive: zipfile.ZipFile, nav_path: str | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for href, title in parse_toc_entries(archive, nav_path):
        result.setdefault(href, title)
    return result


def extract_text(raw: str) -> tuple[str, str]:
    parser = _EpubTextExtractor()
    parser.feed(raw)
    text = clean_text_for_split(parser.text())
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return parser.title(), text


def clean_chapter_title(title: str, book_title: str = "") -> str:
    value = (title or "").strip()
    if not value:
        return ""

    if book_title:
        while value.startswith(book_title) and value.endswith(book_title):
            inner = value[len(book_title) : -len(book_title)].strip(" -_—:：")
            if not inner:
                break
            value = inner

    length = len(value)
    if length % 2 == 0 and value[: length // 2] == value[length // 2 :]:
        value = value[: length // 2]

    for token in ("目录", "封面", "版权"):
        if value.endswith(token * 2):
            value = value[: -len(token)]

    return value.strip()


def is_front_matter(title: str) -> bool:
    normalized = re.sub(r"\s+", "", title.strip().lower())
    if not normalized:
        return True
    keywords = (
        "封面", "扉页", "版权", "目录", "内容简介", "内容提要", "献词", "前言", "序言",
        "cover", "titlepage", "copyright", "contents", "tableofcontents",
    )
    return any(keyword in normalized for keyword in keywords)


def load_epub(epub_path: Path, include_front_matter: bool) -> tuple[dict[str, Any], list[EpubChapter], Path | None]:
    with zipfile.ZipFile(epub_path) as archive:
        names = set(archive.namelist())
        opf_path = find_root_opf(archive)
        opf_raw = archive.read(opf_path).decode("utf-8", errors="ignore")
        opf_root = ET.fromstring(opf_raw)

        dc_ns = "{http://purl.org/dc/elements/1.1/}"
        title_node = opf_root.find(f".//{dc_ns}title")
        creator_node = opf_root.find(f".//{dc_ns}creator")
        language_node = opf_root.find(f".//{dc_ns}language")

        metadata = {
            "title": (title_node.text or "").strip() if title_node is not None else "",
            "author": (creator_node.text or "").strip() if creator_node is not None else "",
            "language": (language_node.text or "").strip() if language_node is not None else "",
            "opf_path": opf_path,
        }

        manifest: dict[str, dict[str, str]] = {}
        for item in opf_root.iter():
            if not item.tag.endswith("item"):
                continue
            item_id = item.get("id")
            if not item_id:
                continue
            manifest[item_id] = {
                "href": item.get("href", ""),
                "media_type": item.get("media-type", ""),
                "properties": item.get("properties", ""),
            }

        nav_path: str | None = None
        ncx_path: str | None = None
        cover_path: str | None = None

        for item_id, item in manifest.items():
            href = resolve_href(opf_path, item["href"])
            props = item["properties"].lower()
            media = item["media_type"].lower()
            if "nav" in props:
                nav_path = href
            if media == "application/x-dtbncx+xml" or href.lower().endswith(".ncx"):
                ncx_path = href
            if "cover-image" in props or item_id.lower() == "cover":
                cover_path = href

        toc_entries = parse_toc_entries(archive, nav_path) or parse_toc_entries(archive, ncx_path)
        toc_map: dict[str, str] = {}
        for href, toc_title in toc_entries:
            toc_map.setdefault(href, toc_title)

        spine_ids: list[str] = []
        for node in opf_root.iter():
            if node.tag.endswith("itemref"):
                idref = node.get("idref")
                if idref:
                    spine_ids.append(idref)

        collected: list[tuple[str, str, str]] = []
        seen_hrefs: set[str] = set()
        book_title = metadata.get("title") or epub_path.stem

        def add_chapter(href: str, raw_title: str, fallback_index: int | None = None) -> None:
            if href in seen_hrefs:
                return
            seen_hrefs.add(href)

            if href in {nav_path, ncx_path, cover_path}:
                return
            if href not in names:
                return
            if not href.lower().endswith((".html", ".xhtml", ".htm")):
                return

            raw = archive.read(href).decode("utf-8", errors="ignore")
            heading_title, body_text = extract_text(raw)
            chapter_title = clean_chapter_title(
                raw_title or heading_title or Path(href).stem,
                book_title,
            )
            if fallback_index is not None and not chapter_title:
                chapter_title = f"第{fallback_index}章"

            if not include_front_matter and is_front_matter(chapter_title):
                return
            if not any(ch.isalnum() for ch in body_text):
                return

            if body_text.startswith(chapter_title):
                body_text = chapter_title + "：" + body_text[len(chapter_title) :].lstrip("：: \n")
            else:
                body_text = chapter_title + "：" + body_text

            collected.append((chapter_title, body_text, href))

        # TOC is authoritative: if the user edited the TOC, follow it exactly.
        for href, toc_title in toc_entries:
            add_chapter(href, toc_title)

        # Fallback for EPUBs without a usable TOC.
        if not collected:
            for index, item_id in enumerate(spine_ids, 1):
                item = manifest.get(item_id)
                if not item:
                    continue
                href = resolve_href(opf_path, item["href"])
                media = item["media_type"].lower()
                props = item["properties"].lower()
                if "scripted" in props:
                    continue
                if media and "html" not in media and "xhtml" not in media:
                    continue
                add_chapter(href, toc_map.get(href, ""), index)

        if not collected:
            raise RuntimeError("EPUB 里没有可用的正文章节")

        width = len(str(len(collected)))
        chapters: list[EpubChapter] = []
        for index, (chapter_title, body_text, href) in enumerate(collected, 1):
            chapter_id = f"epub-{index:04d}"
            output_name = f"{index:0{width}d}.{sanitize_filename(chapter_title)}"
            chapters.append(
                EpubChapter(chapter_title, body_text, href, chapter_id, output_name)
            )

        return metadata, chapters, None


def resolve_epub_path(value: str) -> Path:
    """Bare filenames are looked up under the OneDrive root."""
    epub_path = Path(value).expanduser()
    if not epub_path.is_absolute() and epub_path.parent == Path("."):
        epub_path = OneDrivePaths.get_root() / epub_path.name

    if not epub_path.exists():
        root = OneDrivePaths.get_root()
        raise SystemExit(
            f"找不到 EPUB: {epub_path}。"
            f"只传文件名时会先在 {root} 下查找；也可以传完整路径。"
        )
    return epub_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地 EPUB 有声书生成（无需联网）")
    parser.add_argument(
        "--epub",
        required=True,
        help="EPUB 文件名或路径；只传文件名时从 OneDrive 根目录查找",
    )
    parser.add_argument("--book-id", default=None, help="书籍 ID；默认取书名或文件名")
    parser.add_argument("--book-name", default=None, help="书名；默认取 EPUB metadata")
    parser.add_argument(
        "--include-front-matter",
        action="store_true",
        help="保留封面/目录/版权页等前置内容",
    )
    parser.add_argument(
        "--list-chapters",
        action="store_true",
        help="只列出章节，不生成音频",
    )
    add_common_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_voices:
        print_voices()
        return

    apply_voice_mode(args)

    epub_path = resolve_epub_path(args.epub)

    metadata, chapters, cover_file = load_epub(epub_path, args.include_front_matter)

    book_name = args.book_name or metadata["title"] or epub_path.stem
    book_id = args.book_id or sanitize_filename(epub_path.stem) or sanitize_filename(book_name)

    items = [
        BookItem(chapter.chapter_id, chapter.title, chapter.output_name, index)
        for index, chapter in enumerate(chapters, 1)
    ]

    if args.list_chapters:
        print(f"book_name: {book_name}")
        print(f"chapters:  {len(items)}")
        for item, chapter in zip(items, chapters):
            print(f"  {item.output_name}  <- {chapter.href}")
        return

    image_path = prepare_video_cover(args, book_id)

    cache_dir = Path(args.cache_dir) / book_id
    cache_dir.mkdir(parents=True, exist_ok=True)

    (cache_dir / "book.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (cache_dir / "catalog.txt").write_text(
        json.dumps(
            {
                "bookVolumeList": [
                    {
                        "volume_name": "",
                        "bookChapterList": [
                            {"id": item.chapter_id, "chapter_name": item.source_name}
                            for item in items
                        ],
                    }
                ]
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for chapter in chapters:
        (cache_dir / f"{chapter.chapter_id}.txt").write_text(
            chapter.text, encoding="utf-8"
        )

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = OneDrivePaths.get_root() / book_id
    output_dir.mkdir(parents=True, exist_ok=True)

    log(f"epub:        {epub_path.resolve()}")
    log(f"book_id:     {book_id}")
    log(f"author:      {metadata.get('author') or '-'}")
    log(f"language:    {metadata.get('language') or '-'}")

    def chapter_loader(item: BookItem) -> str:
        return read_cached_chapter(item, cache_dir)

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
