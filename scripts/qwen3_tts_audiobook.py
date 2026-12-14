#!/usr/bin/env python3
"""Port of AudioGenUtils.genBookMedia to local Qwen3-TTS.

Uses the same synthesis path as examples/qwen3_tts_audiobook_benchmark.py:
load_model(...) + model.generate(...) + soundfile.write(...).

This is intentionally a small, single-voice version:
- no platform/voice switching
- one WAV part per sentence, one SRT entry per sentence
- one chapter WAV/SRT/MP4 per chapter
- optional full WAV/SRT/MP4 for the whole book

Typical use:
    python qwen3_tts_audiobook.py --demo
    python qwen3_tts_audiobook.py --book-id 21868 --fetch
    python qwen3_tts_audiobook.py --book-id 21868 --catalog /path/catalog.js
    python qwen3_tts_audiobook.py --book-id 21868 --video --combine
    python qwen3_tts_audiobook.py --book-id 21868 --clone --video --combine

bookName / infoSource / customerUrl are loaded via cms_utils.get_book_by_id.

Chapter text cache layout (same idea as the Java version):
    cache/<book-id>/catalog.txt
    cache/<book-id>/<chapter-id>.txt
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for path in (REPO_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import requests
import soundfile as sf
from huggingface_hub import snapshot_download

from mlx_audio.tts.utils import load_model

from cms_utils import get_book_by_id
from onedrive_paths import OneDrivePaths


DEFAULT_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
DEFAULT_CLONE_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
DEFAULT_INSTRUCT = "一位沉稳的中文男声，语速适中，适合有声书朗读"
DEFAULT_LANG_CODE = "chinese"
DEFAULT_CACHE_DIR = REPO_ROOT / "cache"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"
DEFAULT_CLONE_DIR = REPO_ROOT / "clone"
DEFAULT_REF_AUDIO = DEFAULT_CLONE_DIR / "qwen3_audiobook_male.wav"
VOICE_ALIASES = {
    "male": "qwen3_audiobook_male",
    "female": "qwen3_audiobook_female",
}
VOICE_PREFIXES = ("nan_", "nv_")
DEFAULT_FPS = 15
DEFAULT_VIDEO_SIZE = "1920x1080"
DEFAULT_FONT = "FZKai-Z03S"
DEFAULT_FONT_SIZE = 19
DEFAULT_WATERMARK = "石头解说"
WATERMARK_SPEED_PERCENT = 30
BUNDLED_FONT_DIR = REPO_ROOT / "assets" / "fonts"
BUNDLED_FONT_FILE = BUNDLED_FONT_DIR / "FZKTJW.ttf"
DEFAULT_TEXT = (
    "在烧焦的土地上，一棵枯木孤零零的站在道路边上，"
    "枯木之上的乌鸦，侧着头，幽幽的注视着前方。"
)
DEFAULT_REF_TEXT = DEFAULT_TEXT

CATALOG_URL = "http://admin.moujishu.com/files/book/scripts/{audio_url}/catalog.js"
CHAPTER_URL = "http://admin.moujishu.com/api/book/getChapter"
CHAPTER_CRYPT_KEY = "_WYLQWHY_TO_CMS"
MAIN_SPLIT_PUNCTUATION = set("。！？；.!?…")
SECONDARY_SPLIT_PUNCTUATION = set("，,、")

BAN_QUAN = (
    "本书内容来自{appName}由《石头解说》录制整理，感谢您的收听和支持！"
    "今天我们开始来阅读《{book}》这本书。"
)
INVALID_CHARS = re.compile(r'[\\/:*?"<>|]')


@dataclass
class BookItem:
    chapter_id: str
    source_name: str
    output_name: str
    index: int


@dataclass
class SubtitleEntry:
    start_ms: int
    end_ms: int
    text: str


class _TextExtractor(HTMLParser):
    """Minimal Jsoup-style text extraction without extra dependencies."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.skip_depth += 1
        elif tag == "img":
            self.parts.append("[图片]")
        elif tag in {"p", "br", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag in {"p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


def log(message: str) -> None:
    print(message, flush=True)


def clean_spaces(text: str) -> str:
    return re.sub(r"[\u3000 ]+", "", text).strip()


def clean_text_for_split(text: str) -> str:
    # Keep single spaces so English/mixed text stays readable in subtitles.
    return re.sub(r"[\u3000 ]+", " ", text).strip()


def strip_html(raw: str) -> str:
    parser = _TextExtractor()
    parser.feed(raw)
    return html.unescape(parser.text())


def sanitize_filename(name: str) -> str:
    return INVALID_CHARS.sub("", name).strip()


def java_sha1prng_key(seed: str) -> bytes:
    """Equivalent of the Java SHA1PRNG seed used by AudioGenUtils/CmsUtils."""
    first = hashlib.sha1(seed.encode("utf-8")).digest()
    return hashlib.sha1(first).digest()[:16]


def encrypt_chapter_id(chapter_id: str) -> str:
    """Port of CmsUtils.encryptBookChapter (AES/ECB/PKCS5Padding, upper hex)."""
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


def app_name_from_info_source(info_source: str) -> str:
    """Same mapping as AudioGenUtils.genBook."""
    if info_source == "1":
        return "爱神阅读"
    if info_source == "2":
        return "搜笔趣阁"
    return "飞库文学网"


def resolve_book_meta(args: argparse.Namespace, book_id: str) -> dict[str, str]:
    if args.demo:
        return {
            "book_name": "演示书籍",
            "audio_url": args.audio_url or "",
            "info_source": "1",
        }

    try:
        data = get_book_by_id(book_id)
        return {
            "book_name": str(data.get("bookName") or data.get("book_name") or book_id),
            "audio_url": str(data.get("customerUrl") or data.get("customer_url") or ""),
            "info_source": str(data.get("infoSource") or data.get("info_source") or ""),
        }
    except Exception as exc:
        log(f"[warn] getBook 读取失败: {exc}")
        log("[warn] 回退为 book_name=book_id, app_name=爱神阅读, audio_url 为空")
        return {
            "book_name": book_id,
            "audio_url": "",
            "info_source": "1",
        }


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
    """Write the normalized catalog to the project cache directory."""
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
                "bookChapterList": [
                    {"id": "demo-001", "chapter_name": "演示章节"}
                ],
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
        prefix = f"{sanitize_filename(volume_name)}_" if multiple_volume and volume_name else ""

        for chapter in chapters:
            chapter_id = str(chapter.get("id") or "").strip()
            source_name = str(chapter.get("chapter_name") or "未命名章节").strip()
            if chapter_id.isdigit() and int(chapter_id) < 10000:
                index = int(chapter_id)

            output_name = (
                f"{prefix}{index:0{chapter_length}d}.{sanitize_filename(source_name)}"
            )
            items.append(BookItem(chapter_id, source_name, output_name, index))
            index += 1

    return items


def load_chapter_text(
    item: BookItem, cache_dir: Path, fetch: bool
) -> str:
    cached = cache_dir / f"{item.chapter_id}.txt"
    if cached.exists():
        return cached.read_text(encoding="utf-8").strip()

    if not fetch:
        raise FileNotFoundError(
            f"缺少章节文本: {cached}。把文本放到该文件，或加 --fetch 从接口拉取。"
        )

    encrypted_id = encrypt_chapter_id(item.chapter_id)
    response = requests.post(
        CHAPTER_URL, data={"chapter_id": encrypted_id}, timeout=30
    )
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


def split_sentences(text: str, max_chars: int, min_chars: int = 10) -> list[str]:
    """Port/improve Java SentenceSplitter: short subtitle-friendly chunks.

    Preserves punctuation and single spaces. Paired quotes/brackets are kept
    together and short fragments are merged instead of dropped.
    """
    if max_chars <= 0:
        return [text.strip()] if text.strip() else []

    open_to_close = {"“": "”", "《": "》", "『": "』", "【": "】", "（": "）", "(": ")"}
    closing_punctuation = set("，。！？；：、,.!?;:》」』）】”’)")
    opening_punctuation = set("《“『【（“")

    def has_content(value: str) -> bool:
        return any(ch.isalnum() for ch in value)

    def split_by_chars(value: str, chars: set[str]) -> list[str]:
        result: list[str] = []
        buffer = ""
        stack: list[str] = []
        for ch in value:
            buffer += ch
            if ch in open_to_close:
                stack.append(open_to_close[ch])
            elif stack and ch == stack[-1]:
                stack.pop()
            elif ch in chars and not stack:
                result.append(buffer)
                buffer = ""
        if buffer:
            result.append(buffer)
        return result

    def hard_split(value: str, limit: int) -> list[str]:
        count = (len(value) + limit - 1) // limit
        base = len(value) // count
        extra = len(value) % count
        chunks: list[str] = []
        start = 0
        for i in range(count):
            size = base + (1 if i < extra else 0)
            chunks.append(value[start : start + size])
            start += size
        return chunks

    def split_long_sentence(value: str) -> list[str]:
        parts = split_by_chars(value, set("，,、"))
        result: list[str] = []
        for part in parts:
            if len(part) <= max_chars:
                result.append(part)
            else:
                result.extend(hard_split(part, max_chars))
        return result

    raw_units: list[str] = []
    pending_punctuation = ""

    def append_unit(unit: str) -> None:
        nonlocal pending_punctuation
        unit = unit.strip()
        if not unit:
            return

        if not has_content(unit):
            if raw_units:
                raw_units[-1] += unit
            else:
                pending_punctuation += unit
            return

        if pending_punctuation:
            unit = pending_punctuation + unit
            pending_punctuation = ""

        if len(unit) <= max_chars:
            raw_units.append(unit)
        else:
            for part in split_long_sentence(unit):
                append_unit(part)

    for paragraph in re.split(r"\n+", text):
        paragraph = clean_text_for_split(paragraph)
        if not paragraph:
            continue
        for sentence in split_by_chars(paragraph, MAIN_SPLIT_PUNCTUATION):
            append_unit(sentence)

    if pending_punctuation:
        if raw_units:
            raw_units[-1] += pending_punctuation
        else:
            raw_units.append(pending_punctuation)

    chunks: list[str] = []
    buffer = ""
    for unit in raw_units:
        if not buffer:
            buffer = unit
        elif len(buffer) + len(unit) <= max_chars:
            buffer += unit
        else:
            chunks.append(buffer)
            buffer = unit

        if len(buffer) >= min_chars:
            chunks.append(buffer)
            buffer = ""

    if buffer:
        if (
            chunks
            and len(buffer) < min_chars
            and len(chunks[-1]) + len(buffer) <= max_chars + min_chars
        ):
            chunks[-1] += buffer
        else:
            chunks.append(buffer)

    for index in range(1, len(chunks)):
        while chunks[index] and chunks[index][0] in closing_punctuation:
            ch = chunks[index][0]
            chunks[index] = chunks[index][1:]
            chunks[index - 1] += ch
    for index in range(len(chunks) - 1):
        while chunks[index] and chunks[index][-1] in opening_punctuation and chunks[index + 1]:
            ch = chunks[index][-1]
            chunks[index] = chunks[index][:-1]
            chunks[index + 1] = ch + chunks[index + 1]

    return [chunk for chunk in chunks if chunk]


def synthesize(
    model: Any, text: str, args: argparse.Namespace
) -> tuple[int, np.ndarray, float]:
    started = time.perf_counter()
    results = list(
        model.generate(
            text=text,
            voice=None,
            instruct=args.instruct,
            lang_code=args.lang_code,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
        )
    )
    elapsed = time.perf_counter() - started
    if not results:
        raise RuntimeError("模型没有生成音频")

    sample_rate = results[0].sample_rate
    audio_chunks = [np.asarray(result.audio) for result in results]
    audio = audio_chunks[0] if len(audio_chunks) == 1 else np.concatenate(audio_chunks)
    return sample_rate, audio, elapsed


def clean_subtitle_text(text: str) -> str:
    return re.sub(
        r"^[.?!:;~,：。！；？，、]+|[.?!:;~,：。！；？，、]+$", "", text
    ).strip()


def srt_time(milliseconds: int) -> str:
    ms = max(0, int(milliseconds))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def build_srt_entries(
    sentences: list[str], audios: list[np.ndarray], sample_rate: int
) -> list[SubtitleEntry]:
    entries: list[SubtitleEntry] = []
    cursor_ms = 0
    for sentence, audio in zip(sentences, audios):
        duration_ms = int(round(audio.shape[0] / float(sample_rate) * 1000))
        entries.append(
            SubtitleEntry(cursor_ms, cursor_ms + duration_ms, clean_subtitle_text(sentence))
        )
        cursor_ms += duration_ms
    return entries


def write_srt(path: Path, entries: list[SubtitleEntry]) -> None:
    lines: list[str] = []
    for index, entry in enumerate(entries, 1):
        lines.append(str(index))
        lines.append(f"{srt_time(entry.start_ms)} --> {srt_time(entry.end_ms)}")
        lines.append(entry.text)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def shift_entries(entries: list[SubtitleEntry], offset_ms: int) -> list[SubtitleEntry]:
    return [
        SubtitleEntry(e.start_ms + offset_ms, e.end_ms + offset_ms, e.text)
        for e in entries
    ]


def short_preview(text: str, limit: int = 24) -> str:
    compact = " ".join(text.split())
    return compact[:limit] + ("..." if len(compact) > limit else "")


def resolve_model_path(model: str) -> str | Path:
    """Prefer an already cached Hugging Face snapshot to avoid network stalls."""
    local_path = Path(model).expanduser()
    if local_path.exists():
        return local_path

    try:
        cached_path = snapshot_download(model, local_files_only=True)
        log(f"model cache: {cached_path}")
        return Path(cached_path)
    except Exception:
        log("model cache: not found, falling back to online model id")
        return model


def available_voices() -> dict[str, Path]:
    """Expose male/female plus nan_* and nv_* WAV clone voices."""
    voices: dict[str, Path] = {}
    for name, stem in VOICE_ALIASES.items():
        wav_path = DEFAULT_CLONE_DIR / f"{stem}.wav"
        if wav_path.exists():
            voices[name] = wav_path

    if DEFAULT_CLONE_DIR.exists():
        for path in DEFAULT_CLONE_DIR.iterdir():
            if not path.is_file() or path.suffix.lower() != ".wav":
                continue
            if path.stem.startswith(VOICE_PREFIXES):
                voices[path.stem] = path
    return voices


def resolve_voice(voice: str) -> Path:
    """Resolve a supported voice name (male/female)."""
    name = voice.strip().lower()
    voices = available_voices()
    if name in voices:
        return voices[name]

    available = ", ".join(sorted(voices))
    raise SystemExit(f"找不到音色 {voice!r}。可用音色: {available}")


def print_voices() -> None:
    voices = available_voices()
    if not voices:
        print(f"No clone voices found in {DEFAULT_CLONE_DIR}")
        return

    print("可用音色：")
    for name in sorted(voices):
        print(f"  {name:<16} -> {voices[name].name}")


def parts_cache_signature(sentences: list[str], args: argparse.Namespace) -> str:
    payload = {
        "model": args.model,
        "clone": bool(args.clone),
        "ref_audio": args.ref_audio,
        "ref_text": args.ref_text,
        "instruct": args.instruct,
        "lang_code": args.lang_code,
        "max_chars": args.max_chars,
        "min_chars": args.min_chars,
        "sentences": sentences,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_or_generate_parts(
    model: Any,
    sentences: list[str],
    parts_dir: Path,
    args: argparse.Namespace,
    chapter_index: int | None = None,
    chapter_total: int | None = None,
) -> tuple[list[np.ndarray], int, float]:
    parts_dir.mkdir(parents=True, exist_ok=True)
    audios: list[np.ndarray] = []
    sample_rate = 0
    generation_seconds = 0.0

    if chapter_index is not None and chapter_total is not None:
        prefix = f"[chapter {chapter_index}/{chapter_total}]"
    else:
        prefix = "[chapter ?/?]"

    total_parts = len(sentences)
    manifest_path = parts_dir / "parts_manifest.json"
    expected_signature = parts_cache_signature(sentences, args)
    reuse_cache = False

    if not args.overwrite and manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
        required_parts_exist = all(
            (parts_dir / f"{index:04d}.wav").exists()
            for index in range(1, total_parts + 1)
        )
        reuse_cache = (
            manifest.get("signature") == expected_signature and required_parts_exist
        )
        if not reuse_cache:
            log(f"{prefix}[cache] parts 缓存不匹配，重新生成全部 {total_parts} 个分句音频")
    elif not args.overwrite and any(parts_dir.glob("*.wav")):
        log(f"{prefix}[cache] 未找到 parts 缓存清单，重新生成全部 {total_parts} 个分句音频")

    if not reuse_cache:
        for stale_part in parts_dir.glob("*.wav"):
            stale_part.unlink()

    for index, sentence in enumerate(sentences, 1):
        part_path = parts_dir / f"{index:04d}.wav"
        if reuse_cache:
            data, sr = sf.read(part_path, dtype="float32")
            audio = np.asarray(data)
            audio_seconds = audio.shape[0] / float(sr)
            log(
                f"{prefix}[part {index}/{total_parts}] reuse | "
                f"audio {audio_seconds:.2f}s | {short_preview(sentence)}"
            )
        else:
            sr, audio, elapsed = synthesize(model, sentence, args)
            generation_seconds += elapsed
            sf.write(part_path, audio, sr)
            audio_seconds = audio.shape[0] / float(sr)
            log(
                f"{prefix}[part {index}/{total_parts}] gen {elapsed:.2f}s | "
                f"audio {audio_seconds:.2f}s | {short_preview(sentence)}"
            )

        if sample_rate and sr != sample_rate:
            raise RuntimeError(f"分句音频采样率不一致: {sr} != {sample_rate}")
        sample_rate = sr
        audios.append(audio)

    manifest_path.write_text(
        json.dumps(
            {
                "signature": expected_signature,
                "parts": total_parts,
                "model": args.model,
                "clone": bool(args.clone),
                "ref_audio": args.ref_audio,
                "ref_text": args.ref_text,
                "sentences": sentences,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return audios, sample_rate, generation_seconds


def escape_filter_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def resolve_image_path(args: argparse.Namespace, book_id: str) -> Path | None:
    """Java-compatible default: <OneDrive>/<book-id>.jpg."""
    if args.image:
        image_path = Path(args.image).expanduser()
        if not image_path.exists():
            log(f"[warn] --image 不存在: {image_path}; 使用纯色背景")
            return None
        return image_path

    onedrive_dir = OneDrivePaths.get_root()
    image_path = onedrive_dir / f"{book_id}.jpg"
    if image_path.exists():
        return image_path

    log(f"[warn] 默认封面不存在: {image_path}; 使用纯色背景")
    return None


def escape_drawtext_text(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


def build_watermark_filter(watermark_text: str, width: int, height: int) -> str:
    """Java-style slow moving semi-transparent watermark."""
    if not watermark_text:
        return ""

    if width == 1280 and height == 720:
        font_size = 25
    elif width in (3840, 2160) or height in (3840, 2160):
        font_size = 60
    else:
        font_size = 40

    start_x = random.randint(0, max(0, width - 1))
    start_y = random.randint(0, max(0, height // 2 - 1))
    speed_x = max(1, random.randint(1, 50) * WATERMARK_SPEED_PERCENT // 100)
    speed_y = max(1, random.randint(1, 50) * WATERMARK_SPEED_PERCENT // 100)

    font_option = ""
    if BUNDLED_FONT_FILE.exists():
        font_option = f"fontfile='{escape_filter_path(BUNDLED_FONT_FILE)}':"

    return (
        f"drawtext=text='{escape_drawtext_text(watermark_text)}':"
        f"{font_option}fontcolor=0xFFFFFF80:fontsize={font_size}:"
        "borderw=1:bordercolor=0xFFFFFF80:"
        f"x='mod(t*{speed_x}+{start_x}+tw,{width}+tw)-tw':"
        f"y='mod(t*{speed_y}+{start_y}+th,{height}+th)-th'"
    )


def render_video(
    audio_path: Path,
    srt_path: Path,
    video_path: Path,
    image_path: Path | None,
    video_size: str,
    font: str,
    font_size: int,
    fps: int,
    watermark_text: str,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，无法合成 MP4")

    try:
        width, height = (int(part) for part in video_size.lower().split("x"))
    except Exception as exc:
        raise ValueError(f"--video-size 格式应为 1280x720，当前是 {video_size!r}") from exc

    font_dir = BUNDLED_FONT_DIR if BUNDLED_FONT_DIR.exists() else None
    font_dir_option = (
        f":fontsdir='{escape_filter_path(font_dir)}'" if font_dir else ""
    )
    subtitle_filter = (
        f"subtitles='{escape_filter_path(srt_path)}'{font_dir_option}:"
        f"force_style='Fontname={font},Fontsize={font_size},PrimaryColour=&HFFFFFF,"
        "BackColour=&HFF000000,OutlineColour=&H40454c,Outline=1'"
    )
    filters = [
        f"scale={width}:{height}:force_original_aspect_ratio=decrease",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        subtitle_filter,
    ]
    watermark_filter = build_watermark_filter(watermark_text, width, height)
    if watermark_filter:
        filters.append(watermark_filter)
    video_filter = ",".join(filters)

    command = [ffmpeg, "-y", "-hide_banner", "-stats"]
    if image_path and image_path.exists():
        command += ["-loop", "1", "-framerate", str(fps), "-i", str(image_path)]
    else:
        command += [
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x101010:s={width}x{height}:r={fps}",
        ]
    command += [
        "-i",
        str(audio_path),
        "-vf",
        video_filter,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-tune",
        "stillimage",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(video_path),
    ]

    log(f"[ffmpeg] command: {shlex.join(command)}")
    proc = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        bufsize=1,
    )

    error_lines: list[str] = []
    assert proc.stderr is not None
    for raw_line in proc.stderr:
        line = raw_line.rstrip()
        if not line:
            continue
        if "frame=" in line and "time=" in line:
            print(f"\r[ffmpeg] {line}", end="", flush=True)
        else:
            error_lines.append(line)
    print("", flush=True)

    return_code = proc.wait()
    if return_code != 0:
        raise RuntimeError("\n".join(error_lines[-80:]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地 Qwen3-TTS 有声书生成（单音色）")
    parser.add_argument("--demo", action="store_true", help="用内置示例文本跑完整流程")
    parser.add_argument("--book-id", default=None, help="书籍 ID；--demo 时可用默认值")
    parser.add_argument(
        "--audio-url",
        default=None,
        help="catalog.js 的目录标识；默认从 getBook 的 customerUrl 读取",
    )
    parser.add_argument("--catalog", default=None, help="本地 catalog.js 或 catalog.txt 路径")
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help="缓存根目录，默认项目根目录下的 cache/，实际使用 <cache-dir>/<book-id>/",
    )
    parser.add_argument("--output-dir", default=None, help="输出目录")
    parser.add_argument("--start", type=int, default=1, help="从第几章开始（从 1 计）")
    parser.add_argument("--limit", type=int, default=0, help="最多生成几章；0 表示全部")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有音频")
    parser.add_argument(
        "--combine",
        action="store_true",
        help="额外输出 full.wav/full.srt；配合 --video 输出 full.mp4",
    )
    parser.add_argument("--fetch", action="store_true", help="允许从接口拉取章节文本")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Qwen3-TTS 模型；--clone 时默认切换到 Base-8bit",
    )
    parser.add_argument(
        "--clone",
        action="store_true",
        help="使用参考音频克隆声音；默认参考 clone/qwen3_audiobook_male.wav",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="克隆音色名：male/female 或 nan_*、nv_*；自定义声音请用 --ref-audio",
    )
    parser.add_argument(
        "--list-voices",
        action="store_true",
        help="列出 clone/ 目录里的可用音色",
    )
    parser.add_argument("--ref-audio", default=None, help="克隆用参考音频路径")
    parser.add_argument(
        "--ref-text",
        default=None,
        help="参考音频对应文本；不传时 WAV 模板默认用 benchmark 固定文本",
    )
    parser.add_argument("--instruct", default=DEFAULT_INSTRUCT, help="固定音色描述")
    parser.add_argument("--lang-code", default=DEFAULT_LANG_CODE, help="语言代码")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=30,
        help="每条字幕最大字符数，Java 原逻辑约 30；0 表示整章作为一句",
    )
    parser.add_argument("--video", action="store_true", help="合成带字幕 MP4")
    parser.add_argument(
        "--image",
        default=None,
        help="视频封面图片；默认按平台找 OneDrive/<book-id>.jpg，找不到用纯色背景",
    )
    parser.add_argument("--video-size", default=DEFAULT_VIDEO_SIZE, help="视频尺寸，默认为 1920x1080，格式如 1920x1080")
    parser.add_argument(
        "--font",
        default=DEFAULT_FONT,
        help="字幕字体，默认使用项目内 assets/fonts/FZKTJW.ttf",
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=DEFAULT_FONT_SIZE,
        help="字幕字号，默认 19，与 Java 版本一致",
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="视频帧率")
    parser.add_argument(
        "--watermark",
        default=DEFAULT_WATERMARK,
        help="移动水印文字；传空字符串可关闭水印",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=10,
        help="短于该值的字幕块并入相邻块，避免丢字；Java 原逻辑约 10",
    )
    return parser.parse_args()


def main() -> None:
    run_started = time.perf_counter()
    args = parse_args()

    if args.list_voices:
        print_voices()
        return

    book_id = args.book_id or ("demo" if args.demo else None)
    if not book_id:
        raise SystemExit("请提供 --book-id，或使用 --demo")

    if args.voice and args.ref_audio:
        raise SystemExit("--voice 和 --ref-audio 不要同时使用；选一个即可")

    if args.voice or args.ref_audio:
        args.clone = True

    if args.clone:
        if args.model == DEFAULT_MODEL:
            args.model = DEFAULT_CLONE_MODEL
        if args.voice:
            args.ref_audio = str(resolve_voice(args.voice))
        else:
            args.ref_audio = args.ref_audio or str(DEFAULT_REF_AUDIO)
        args.ref_text = args.ref_text or DEFAULT_REF_TEXT
        args.instruct = None
        if not Path(args.ref_audio).exists():
            raise SystemExit(f"参考音频不存在: {args.ref_audio}")
    else:
        args.ref_audio = None
        args.ref_text = None

    book_meta = resolve_book_meta(args, book_id)
    book_name = book_meta["book_name"]
    app_name = app_name_from_info_source(book_meta["info_source"])
    audio_url = args.audio_url or book_meta["audio_url"]
    cache_dir = Path(args.cache_dir) / book_id
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = DEFAULT_OUTPUT_DIR / book_id
    output_dir.mkdir(parents=True, exist_ok=True)

    volumes = load_catalog(args, book_id, cache_dir, audio_url)
    items = build_items(volumes)

    if args.start < 1:
        raise SystemExit("--start 必须 >= 1")
    selected = items[args.start - 1 :]
    if args.limit > 0:
        selected = selected[: args.limit]
    if not selected:
        raise SystemExit("没有需要生成的章节")

    log(f"book_id:     {book_id}")
    log(f"book_name:   {book_name}")
    log(f"app_name:    {app_name}")
    log(f"audio_url:   {audio_url or '(local catalog)'}")
    log(f"chapters:    {len(selected)} / {len(items)}")
    log(f"model:       {args.model}")
    log(f"voice_mode:  {"clone" if args.clone else "voicedesign"}")
    log(f"voice:       {args.voice or ("default" if args.clone else "-")}")
    if args.clone:
        log(f"ref_audio:   {args.ref_audio}")
        log(f"ref_text:    {args.ref_text}")
    else:
        log(f"instruct:    {args.instruct}")
    image_path = resolve_image_path(args, book_id)
    log(f"output_dir:  {output_dir.resolve()}")
    log(f"image:       {image_path.resolve() if image_path else '(solid color)'}")

    model_path = resolve_model_path(args.model)
    model_load_started = time.perf_counter()
    model = load_model(model_path)
    log(f"model load:  {time.perf_counter() - model_load_started:.3f}s")

    combined: list[np.ndarray] = []
    combined_entries: list[SubtitleEntry] = []
    combined_sr: int | None = None
    combined_offset_ms = 0
    succeeded = 0
    failed = 0
    total_parts = 0
    total_generation_seconds = 0.0
    total_audio_seconds = 0.0

    for chapter_index, item in enumerate(selected, 1):
        try:
            output_path = output_dir / f"{item.output_name}.wav"
            text = load_chapter_text(item, cache_dir, args.fetch)
            if item.index == 1:
                prefix = BAN_QUAN.format(appName=app_name, book=book_name)
                if not text.startswith(prefix):
                    text = prefix + text

            sentences = split_sentences(text, args.max_chars, args.min_chars)
            if not sentences:
                raise RuntimeError("章节文本为空")

            log(
                f"[chapter {chapter_index}/{len(selected)}] start | "
                f"{item.output_name} | {len(sentences)} parts"
            )
            parts_dir = output_dir / "parts" / item.output_name
            audios, sample_rate, generation_seconds = load_or_generate_parts(
                model, sentences, parts_dir, args, chapter_index, len(selected)
            )
            audio = audios[0] if len(audios) == 1 else np.concatenate(audios)
            sf.write(output_path, audio, sample_rate)

            entries = build_srt_entries(sentences, audios, sample_rate)
            srt_path = output_dir / f"{item.output_name}.srt"
            write_srt(srt_path, entries)

            if args.video:
                video_path = output_dir / f"{item.output_name}.mp4"
                render_video(
                    output_path,
                    srt_path,
                    video_path,
                    image_path,
                    args.video_size,
                    args.font,
                    args.font_size,
                    args.fps,
                    args.watermark,
                )

            duration_seconds = audio.shape[0] / float(sample_rate)
            speedup = (
                duration_seconds / generation_seconds if generation_seconds > 0 else 0.0
            )
            total_parts += len(sentences)
            total_generation_seconds += generation_seconds
            total_audio_seconds += duration_seconds

            log(
                f"[chapter {chapter_index}/{len(selected)}] done | "
                f"{output_path.name} | {len(sentences)} parts | "
                f"{duration_seconds:.1f}s audio | gen {generation_seconds:.1f}s | "
                f"{speedup:.2f}x | progress {succeeded + 1}/{len(selected)}"
            )

            succeeded += 1
            if args.combine:
                if combined_sr and sample_rate != combined_sr:
                    raise RuntimeError(f"章节采样率不一致: {sample_rate} != {combined_sr}")
                combined_sr = sample_rate
                combined.append(audio)
                combined_entries.extend(shift_entries(entries, combined_offset_ms))
                combined_offset_ms += int(round(duration_seconds * 1000))
        except Exception as exc:
            failed += 1
            log(
                f"[chapter {chapter_index}/{len(selected)}][error] "
                f"{item.output_name}: {exc}"
            )

    if args.combine and combined:
        if combined_sr is None:
            raise RuntimeError("没有可合并的音频")
        full_audio = combined[0] if len(combined) == 1 else np.concatenate(combined)
        full_path = output_dir / "full.wav"
        sf.write(full_path, full_audio, combined_sr)

        full_srt_path = output_dir / "full.srt"
        write_srt(full_srt_path, combined_entries)
        log(f"[combined] {full_path.resolve()}")
        log(f"[combined] {full_srt_path.resolve()}")

        if args.video:
            full_video_path = output_dir / "full.mp4"
            render_video(
                full_path,
                full_srt_path,
                full_video_path,
                image_path,
                args.video_size,
                args.font,
                args.font_size,
                args.fps,
                args.watermark,
            )
            log(f"[combined] {full_video_path.resolve()}")

    total_elapsed = time.perf_counter() - run_started
    log(
        f"[total] chapters {succeeded}/{len(selected)} | failed {failed} | "
        f"parts {total_parts} | audio {total_audio_seconds:.1f}s | "
        f"gen {total_generation_seconds:.1f}s | elapsed {total_elapsed:.1f}s"
    )
    log(f"完成: 成功 {succeeded} 章，失败 {failed} 章")


if __name__ == "__main__":
    main()
