#!/usr/bin/env python3
"""Qwen3-TTS 有声书片段朗读测试，并统计运行耗时。

默认使用 VoiceDesign 8bit 模型和中文沉稳男声描述，朗读固定文本。
可用 --female 切换到中文女声模板，也可切换 CustomVoice、Base 克隆等模式。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download

from mlx_audio.tts.utils import load_model


DEFAULT_TEXT = (
    "在烧焦的土地上，一棵枯木孤零零的站在道路边上，"
    "枯木之上的乌鸦，侧着头，幽幽的注视着前方。"
)

DEFAULT_INSTRUCT = "一位沉稳的中文男声，语速适中，适合有声书朗读"
DEFAULT_INSTRUCT_FEMALE = "一位温柔清晰的中文女声，语速适中，适合有声书朗读"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLONE_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
DEFAULT_CLONE_DIR = REPO_ROOT / "clone"
DEFAULT_CLONE_OUTPUT_DIR = REPO_ROOT / "outputs" / "clone_tests"
CLONE_VOICES = {
    "male": "qwen3_audiobook_male.wav",
    "female": "qwen3_audiobook_female.wav",
}
CLONE_VOICE_PREFIXES = ("nan_", "nv_")

FEMALE_TXT = (
    "秋天最幸福的事情莫过于闻到栗子飘香啦！今天给大家分享最地道的糖炒栗子做法，"
    "外壳金黄酥脆，果肉绵密香甜。想要学习的小伙伴们赶快来看看吧，教你们几个关键步骤。"
)
FEMALE_TXT2 = (
    "亲爱的小伙伴们，今天给大家分享一款超级好用的护手霜呢！清新淡雅的香味，"
    "质地特别滋润但一点都不油腻哦。我自己用了一个月，手变得又嫩又滑，真的很推荐给大家呢！"
)
MALE_TXT = (
    "本书内容来自飞库文学网由《石头解说》录制整理，感谢您的收听和支持！"
    "今天我们开始来阅读《康熙的红票》这本书。"
)
MALE_TXT_NAN_CHENGWEN = (
    "婚姻不是爱情的坟墓，而是老我的坟墓。每一次的指责、争吵、暴跳如雷，"
    "都是老我在作祟。也在提醒我们，要与爱的源头连接。爱,不是找一个完美的人，"
    "而是接纳另一个不完美的人。既然如此，夫妻不再是两个人，乃是一体。"
)
MALE_TXT1 = (
    "本集内容来自国家博物馆档案，由大叔声音为您解说整理。今天我们来了解明朝永乐年间的青花瓷器。"
    "这批瓷器高度在30至45厘米之间，釉色莹润，纹饰精美，是永乐时期最具代表性的官窑作品。"
)
MALE_TXT2 = (
    "各位朋友们好，给大家推荐这款商务旅行箱，采用航空级铝镁合金材质，超强防撞能力。"
    "内部多层收纳设计，出差携带文件和衣物都很方便。配备智能指纹锁，安全又省心。想了解更多可以私信咨询。"
)
MALE_TXT3 = (
    "那老者缓缓走上前来，手中拂尘轻摇，只见堂内众人纷纷起身行礼。他微微点头，"
    "目光扫过在座诸位，随即开口道：“诸位莫要多礼，今日难得相聚，且听老夫一言。”众人连忙入座。"
)
MALE_TXT_CZ = (
    "看似简单的设计背后，是对极致的无限追求。全新一代锤子手机，采用航空级钛合金边框，"
    "纳米级陶瓷后盖，每一处细节都经过千锤百炼。当科技与艺术相遇，才能成就如此精妙的作品。"
)
MALE_TXT4 = (
    "“每一寸土地都在新生，每一个乡镇都在破茧！” 这里是《镇能量》—— 看黄土高坡如何变身“金苹果之乡”，"
    "听窑洞人家讲述“幸福来敲门”的故事， 跟新农人一起直播带货，把延安小米卖向全国！"
    "镇能量，带你打卡延安的乡村振兴 政策落地，不再是文件里的文字；"
    "乡村蝶变，就在你指尖的屏幕上！ 联系我们，让你的故事成为下一个百万点击的‘镇能量’"
)
MALE_TXT5 = (
    "在这片广袤的大地上，每一处山川都诉说着悠久的历史，每一道河流都承载着深厚的文化。"
    "让我们一起探索这片土地上的璀璨文明，感受先人们留下的智慧与传承。"
)

CLONE_REF_TEXTS = {
    "nv3.mp3": FEMALE_TXT,
    "nv2.mp3": FEMALE_TXT2,
    "nan1.mp3": MALE_TXT1,
    "nan2.mp3": MALE_TXT2,
    "nan3.mp3": MALE_TXT3,
    "nan4.mp3": MALE_TXT4,
    "nan5.mp3": MALE_TXT5,
    "chuizi.mp3": MALE_TXT_CZ,
    "nan_chengwen.mp3": MALE_TXT_NAN_CHENGWEN,
    "nan_shuqing.mp3": MALE_TXT,
    "nan_gaoxiaodaye.mp3": MALE_TXT,
    "nan_wenrun.mp3": MALE_TXT,
    "nv_wennuan.mp3": MALE_TXT,
    "nv_dashen.mp3": MALE_TXT,
    "nv_wenrou.mp3": MALE_TXT,
    "qwen3_audiobook_male.wav": DEFAULT_TEXT,
}


def resolve_model_path(model: str) -> str | Path:
    local_path = Path(model).expanduser()
    if local_path.exists():
        return local_path
    try:
        cached_path = snapshot_download(model, local_files_only=True)
        print(f"model cache: {cached_path}", flush=True)
        return Path(cached_path)
    except Exception:
        print("model cache: not found, falling back to online model id", flush=True)
        return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen3-TTS audiobook benchmark on Apple Silicon."
    )
    parser.add_argument(
        "--model",
        default="mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit",
        help="Model repo id or local path.",
    )
    parser.add_argument(
        "--text",
        default=DEFAULT_TEXT,
        help="Text to synthesize.",
    )
    parser.add_argument(
        "--instruct",
        default=DEFAULT_INSTRUCT,
        help="Voice description for VoiceDesign, or style instruction for CustomVoice 1.7B.",
    )
    parser.add_argument(
        "--female",
        action="store_true",
        help="Use the built-in Chinese female VoiceDesign template.",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Preset speaker name for CustomVoice models, e.g. Vivian, Serena, Uncle_Fu.",
    )
    parser.add_argument(
        "--ref-audio",
        default=None,
        help="Reference audio for Base model voice cloning.",
    )
    parser.add_argument(
        "--ref-text",
        default=None,
        help="Exact transcript of --ref-audio.",
    )
    parser.add_argument(
        "--lang-code",
        default="chinese",
        help="Language code passed to the model.",
    )
    parser.add_argument(
        "--output",
        default="outputs/qwen3_audiobook_male.wav",
        help="Output WAV path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print timings as JSON.",
    )
    parser.add_argument(
        "--clone-all",
        action="store_true",
        help="Clone the supported male/female WAV voices and write one test WAV per voice.",
    )
    parser.add_argument(
        "--clone-dir",
        default=str(DEFAULT_CLONE_DIR),
        help="Directory containing clone reference audios.",
    )
    parser.add_argument(
        "--clone-output-dir",
        default=str(DEFAULT_CLONE_OUTPUT_DIR),
        help="Output directory for clone-all test WAVs.",
    )
    parser.add_argument(
        "--clone-limit",
        type=int,
        default=0,
        help="Only test the first N clone audios; 0 means all.",
    )
    return parser.parse_args()


def synthesize_one(
    model,
    text: str,
    output_path: Path,
    ref_audio: str | None,
    ref_text: str | None,
    lang_code: str,
) -> dict:
    started = time.perf_counter()
    results = list(
        model.generate(
            text=text,
            voice=None,
            instruct=None,
            lang_code=lang_code,
            ref_audio=ref_audio,
            ref_text=ref_text,
        )
    )
    generation_seconds = time.perf_counter() - started
    if not results:
        raise RuntimeError("No audio generated.")

    sample_rate = results[0].sample_rate
    audio_chunks = [np.asarray(result.audio) for result in results]
    audio = audio_chunks[0] if len(audio_chunks) == 1 else np.concatenate(audio_chunks)

    save_started = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, audio, sample_rate)
    save_seconds = time.perf_counter() - save_started

    audio_duration = float(audio.shape[0]) / float(sample_rate)
    return {
        "output": str(output_path.resolve()),
        "sample_rate": sample_rate,
        "audio_duration_seconds": round(audio_duration, 3),
        "generation_seconds": round(generation_seconds, 3),
        "save_seconds": round(save_seconds, 3),
        "speedup_vs_realtime": round(
            audio_duration / generation_seconds if generation_seconds > 0 else 0.0, 3
        ),
    }


def run_clone_all(args: argparse.Namespace) -> None:
    clone_dir = Path(args.clone_dir).expanduser()
    output_dir = Path(args.clone_output_dir).expanduser()
    audio_files: list[Path] = []
    seen_names: set[str] = set()
    for name in ("male", "female"):
        path = clone_dir / CLONE_VOICES[name]
        if path.exists():
            audio_files.append(path)
            seen_names.add(path.name)

    if clone_dir.exists():
        for path in clone_dir.iterdir():
            if not path.is_file() or path.suffix.lower() != ".wav":
                continue
            if path.name in seen_names:
                continue
            if path.stem.startswith(CLONE_VOICE_PREFIXES):
                audio_files.append(path)
                seen_names.add(path.name)
    if not audio_files:
        raise SystemExit(f"No clone audios found in {clone_dir}")
    if args.clone_limit > 0:
        audio_files = audio_files[: args.clone_limit]

    model_id = DEFAULT_CLONE_MODEL if args.model == (
        "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"
    ) else args.model
    model_path = resolve_model_path(model_id)

    load_started = time.perf_counter()
    model = load_model(model_path)
    load_seconds = time.perf_counter() - load_started

    print(f"clone dir:  {clone_dir.resolve()}")
    print(f"output dir: {output_dir.resolve()}")
    print(f"model:      {model_id}")
    print(f"model load: {load_seconds:.3f}s")
    print(f"voices:     {len(audio_files)}")
    print()

    all_stats = []
    for index, ref_audio in enumerate(audio_files, 1):
        output_path = output_dir / f"{ref_audio.stem}.wav"
        if ref_audio.suffix.lower() == ".wav":
            # clone_tests WAVs were generated from DEFAULT_TEXT, so keep prompts unified.
            ref_text = DEFAULT_TEXT
        else:
            ref_text = CLONE_REF_TEXTS.get(ref_audio.name.lower())
        mode = "icl" if ref_text else "speaker"
        print(
            f"[{index}/{len(audio_files)}] {ref_audio.name} -> {output_path.name} "
            f"[{mode}]",
            flush=True,
        )
        try:
            stats = synthesize_one(
                model,
                args.text,
                output_path,
                str(ref_audio),
                ref_text,
                args.lang_code,
            )
            stats["voice"] = ref_audio.stem
            stats["ref_audio"] = str(ref_audio.resolve())
            all_stats.append(stats)
            print(
                f"  gen {stats['generation_seconds']:.3f}s | "
                f"audio {stats['audio_duration_seconds']:.3f}s | "
                f"speedup {stats['speedup_vs_realtime']:.2f}x",
                flush=True,
            )
        except Exception as exc:
            print(f"  ERROR: {exc}", flush=True)

    if args.json:
        print(json.dumps(all_stats, ensure_ascii=False, indent=2))
    else:
        print()
        print(f"Done: {len(all_stats)}/{len(audio_files)} generated.")


def main() -> None:
    args = parse_args()

    if args.female and args.instruct == DEFAULT_INSTRUCT:
        args.instruct = DEFAULT_INSTRUCT_FEMALE
    if args.female and args.output == "outputs/qwen3_audiobook_male.wav":
        args.output = "outputs/qwen3_audiobook_female.wav"

    if args.clone_all:
        run_clone_all(args)
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_path = resolve_model_path(args.model)

    t0 = time.perf_counter()
    model = load_model(model_path)
    load_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    results = list(
        model.generate(
            text=args.text,
            voice=args.voice,
            instruct=args.instruct,
            lang_code=args.lang_code,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
        )
    )
    generation_seconds = time.perf_counter() - t1

    if not results:
        raise RuntimeError("No audio generated.")

    sample_rate = results[0].sample_rate
    audio_chunks = [np.asarray(result.audio) for result in results]
    audio = audio_chunks[0] if len(audio_chunks) == 1 else np.concatenate(audio_chunks)

    t2 = time.perf_counter()
    sf.write(output_path, audio, sample_rate)
    save_seconds = time.perf_counter() - t2

    total_seconds = time.perf_counter() - t0
    audio_duration = float(audio.shape[0]) / float(sample_rate)
    speedup = audio_duration / generation_seconds if generation_seconds > 0 else 0.0

    peak_memory = sum(
        float(result.peak_memory_usage or 0.0)
        for result in results
        if result.peak_memory_usage
    )

    stats = {
        "model": args.model,
        "output": str(output_path.resolve()),
        "sample_rate": sample_rate,
        "audio_duration_seconds": round(audio_duration, 3),
        "model_load_seconds": round(load_seconds, 3),
        "generation_seconds": round(generation_seconds, 3),
        "save_seconds": round(save_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "speedup_vs_realtime": round(speedup, 3),
        "peak_memory_gb": round(peak_memory, 3) if peak_memory else None,
    }

    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    print("Text:")
    print(args.text)
    print()
    print("Result:")
    print(f"  output:              {stats['output']}")
    print(f"  sample_rate:         {stats['sample_rate']} Hz")
    print(f"  audio_duration:      {stats['audio_duration_seconds']:.3f} s")
    print(f"  model_load:          {stats['model_load_seconds']:.3f} s")
    print(f"  generation:          {stats['generation_seconds']:.3f} s")
    print(f"  save:                {stats['save_seconds']:.3f} s")
    print(f"  total:               {stats['total_seconds']:.3f} s")
    print(f"  speedup vs realtime: {stats['speedup_vs_realtime']:.3f}x")
    if stats["peak_memory_gb"] is not None:
        print(f"  peak_memory:         {stats['peak_memory_gb']:.3f} GB")


if __name__ == "__main__":
    main()
