#!/usr/bin/env python3
"""Qwen3-TTS 有声书片段朗读测试，并统计运行耗时。

默认使用 VoiceDesign 8bit 模型和中文沉稳男声描述，朗读固定文本。
可通过命令行参数切换 CustomVoice、Base 克隆等模式。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from mlx_audio.tts.utils import load_model


DEFAULT_TEXT = (
    "在烧焦的土地上，一棵枯木孤零零的站在道路边上，"
    "枯木之上的乌鸦，侧着头，幽幽的注视着前方。"
)

DEFAULT_INSTRUCT = "一位沉稳的中文男声，语速适中，适合有声书朗读"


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
        default="outputs/qwen3_audiobook_benchmark.wav",
        help="Output WAV path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print timings as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    model = load_model(args.model)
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
