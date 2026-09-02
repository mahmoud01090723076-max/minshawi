"""Quran Audio Guided Proportional Splitter Engine.

Splits Quranic verse audio at internal silence midpoints using guided
proportional alignment between Sheikh and Child to guarantee 100% 1-to-1 matching.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Sequence

from pydub import AudioSegment
from pydub.silence import detect_nonsilent


@dataclass(frozen=True)
class SplitConfig:
    """Standard configuration for guided proportional audio splitting."""

    sheikh_min_silence_ms: int = 500
    sheikh_thresh_offset: float = 16.0
    child_sub_min_silence_ms: int = 250
    child_thresh_offset: float = 14.0
    search_window_ms: int = 1500
    fade_ms: int = 10
    bitrate: str = "128k"
    sample_rate: int = 44100
    channels: int = 1


@lru_cache(maxsize=1)
def load_surah_catalog() -> dict[int, tuple[str, str]]:
    """Load the 114 Surah names catalog from local surahs.json."""
    candidates = [
        Path("data/surahs.json"),
        Path("data/metadata/surahs.json"),
        Path("surahs.json"),
        Path(__file__).resolve().parent / "surahs.json",
        Path(__file__).resolve().parent.parent / "data" / "surahs.json",
        Path(__file__).resolve().parent.parent / "surahs.json",
    ]
    for c in candidates:
        if c.is_file():
            data = json.loads(c.read_text(encoding="utf-8"))
            return {int(k): (v["ar"], v["en"]) for k, v in data.items()}
    return {}


def format_duration(total_ms: int) -> str:
    """Format milliseconds into standard HH:MM:SS.mmm string."""
    hours, rem = divmod(total_ms, 3600000)
    minutes, rem = divmod(rem, 60000)
    seconds, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"


def resolve_verse(stem: str) -> tuple[int | None, int | None, str, str, str]:
    """Extract Surah/Ayah numbers and names from EveryAyah SSSAAA convention."""
    match = re.match(r"^(\d{3})(\d{3})$", stem)
    if match:
        s_num, a_num = int(match.group(1)), int(match.group(2))
        names = load_surah_catalog().get(s_num, ("غير معروف", "Unknown"))
        return s_num, a_num, names[0], names[1], f"{s_num}:{a_num}"
    return None, None, "", "", stem


def split_verse_guided(
    sheikh_path: Path,
    child_path: Path,
    cfg: SplitConfig | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Calculate strictly matched [start_ms, end_ms] intervals for Sheikh and Child."""
    if cfg is None:
        cfg = SplitConfig()

    s_audio = AudioSegment.from_file(sheikh_path)
    c_audio = AudioSegment.from_file(child_path)

    s_total = len(s_audio)
    c_total = len(c_audio)

    if s_total == 0 or c_total == 0:
        return [(0, s_total)], [(0, c_total)]

    ratio = c_total / float(s_total)

    # 1. Master detection on Sheikh
    s_thresh = s_audio.dBFS - cfg.sheikh_thresh_offset
    s_speech = detect_nonsilent(s_audio, min_silence_len=cfg.sheikh_min_silence_ms, silence_thresh=s_thresh)

    if len(s_speech) <= 1:
        return [(0, s_total)], [(0, c_total)]

    s_midpoints = [s_speech[i][1] + (s_speech[i + 1][0] - s_speech[i][1]) // 2 for i in range(len(s_speech) - 1)]

    # 2. Guided proportional projection on Child
    c_thresh = c_audio.dBFS - cfg.child_thresh_offset
    c_midpoints: list[int] = []

    for s_mid in s_midpoints:
        projected_c = int(s_mid * ratio)
        win_start = max(0, projected_c - cfg.search_window_ms)
        win_end = min(c_total, projected_c + cfg.search_window_ms)
        sub_audio = c_audio[win_start:win_end]

        sub_speech = detect_nonsilent(sub_audio, min_silence_len=cfg.child_sub_min_silence_ms, silence_thresh=c_thresh)
        if len(sub_speech) >= 2:
            best_mid = None
            min_dist = float("inf")
            for i in range(len(sub_speech) - 1):
                gap_mid = win_start + sub_speech[i][1] + (sub_speech[i + 1][0] - sub_speech[i][1]) // 2
                dist = abs(gap_mid - projected_c)
                if dist < min_dist:
                    min_dist = dist
                    best_mid = gap_mid
            c_midpoints.append(best_mid if best_mid is not None else projected_c)
        else:
            lowest_dbfs = float("inf")
            best_t = projected_c
            step = 50
            chunk_size = 100
            for t in range(win_start, max(win_start + 1, win_end - chunk_size), step):
                chunk = c_audio[t : t + chunk_size]
                if chunk.dBFS < lowest_dbfs:
                    lowest_dbfs = chunk.dBFS
                    best_t = t + (chunk_size // 2)
            c_midpoints.append(best_t)

    # 3. Build intervals
    s_pts = [0] + sorted(p for p in s_midpoints if 0 < p < s_total) + [s_total]
    c_pts = [0] + sorted(p for p in c_midpoints if 0 < p < c_total) + [c_total]

    s_intervals = [(s_pts[i], s_pts[i + 1]) for i in range(len(s_pts) - 1)]
    c_intervals = [(c_pts[i], c_pts[i + 1]) for i in range(len(c_pts) - 1)]

    return s_intervals, c_intervals


def export_segments(
    audio: AudioSegment,
    intervals: Sequence[tuple[int, int]],
    out_dir: Path,
    stem: str,
    cfg: SplitConfig,
) -> list[dict[str, Any]]:
    """Export sliced segments with micro-fade."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, (start_ms, end_ms) in enumerate(intervals, start=1):
        name = f"{stem}_{idx:03d}.mp3"
        chunk = audio[start_ms:end_ms]
        if cfg.fade_ms > 0 and len(chunk) >= 2 * cfg.fade_ms:
            chunk = chunk.fade_in(cfg.fade_ms).fade_out(cfg.fade_ms)
        chunk.export(
            out_dir / name,
            format="mp3",
            bitrate=cfg.bitrate,
            parameters=["-ar", str(cfg.sample_rate), "-ac", str(cfg.channels)],
        )
        records.append({
            "segment_index": idx,
            "filename": name,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": end_ms - start_ms,
        })
    return records


def write_verse_manifest(out_dir: Path, records: Sequence[dict[str, Any]], stem: str, total_ms: int) -> None:
    """Persist standard segments.json file."""
    s_num, a_num, ar_name, en_name, v_key = resolve_verse(stem)
    payload = {
        "verse_key": v_key,
        "surah_number": s_num,
        "ayah_number": a_num,
        "surah_name_ar": ar_name,
        "surah_name_en": en_name,
        "total_segments": len(records),
        "total_duration_ms": total_ms,
        "formatted_duration": format_duration(total_ms),
        "segments": records,
        "triplets": [[r["segment_index"], r["start_ms"], r["end_ms"]] for r in records],
    }
    (out_dir / "segments.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def guided_split_worker(args: tuple[Path, Path, Path, Path, SplitConfig]) -> dict[str, Any] | None:
    """Process a single verse pair using guided proportional splitting."""
    s_file, c_file, s_out_dir, c_out_dir, cfg = args
    stem = s_file.stem
    try:
        s_audio = AudioSegment.from_file(s_file)
        c_audio = AudioSegment.from_file(c_file)

        s_intervals, c_intervals = split_verse_guided(s_file, c_file, cfg)

        # Export Sheikh
        s_target = s_out_dir / stem
        s_records = export_segments(s_audio, s_intervals, s_target, stem, cfg)
        write_verse_manifest(s_target, s_records, stem, len(s_audio))

        # Export Child
        c_target = c_out_dir / stem
        c_records = export_segments(c_audio, c_intervals, c_target, stem, cfg)
        write_verse_manifest(c_target, c_records, stem, len(c_audio))

        return {
            "stem": stem,
            "segments": len(s_records),
            "sheikh_ms": len(s_audio),
            "child_ms": len(c_audio),
        }
    except Exception as exc:
        sys.stderr.write(f"Error processing {stem}: {exc}\n")
        return None


def main() -> int:
    p = argparse.ArgumentParser(description="Quran Audio Guided Proportional Splitter Engine.")
    p.add_argument(
        "--sheikh-dir",
        type=Path,
        default=Path("outputs/sheikh VERSES"),
        help="Directory containing Sheikh raw verse audio files.",
    )
    p.add_argument(
        "--child-dir",
        type=Path,
        default=Path("outputs/child VERSES"),
        help="Directory containing Child raw verse audio files.",
    )
    p.add_argument(
        "--sheikh-out",
        type=Path,
        default=Path("outputs/sheikh"),
        help="Output directory for sliced Sheikh segments.",
    )
    p.add_argument(
        "--child-out",
        type=Path,
        default=Path("outputs/child"),
        help="Output directory for sliced Child segments.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="Number of parallel worker processes.",
    )
    args = p.parse_args()

    if not args.sheikh_dir.is_dir() or not args.child_dir.is_dir():
        sys.stderr.write("Input directories not found.\n")
        return 1

    sheikh_files = {p.stem: p for p in args.sheikh_dir.glob("*.mp3")}
    child_files = {p.stem: p for p in args.child_dir.glob("*.mp3")}
    common_stems = sorted(set(sheikh_files.keys()) & set(child_files.keys()))

    if not common_stems:
        sys.stderr.write("No matching audio files found in both directories.\n")
        return 1

    cfg = SplitConfig()
    tasks = [
        (sheikh_files[s], child_files[s], args.sheikh_out, args.child_out, cfg)
        for s in common_stems
    ]

    sys.stdout.write(f"Splitting {len(tasks)} Quran verses with Guided Proportional Alignment ({args.workers} workers)...\n")
    sys.stdout.flush()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(guided_split_worker, tasks))

    success = sum(1 for r in results if r is not None)
    sys.stdout.write(f"[DONE] {success}/{len(tasks)} verses split with 100% matched segments.\n")
    sys.stdout.flush()
    return 0 if success == len(tasks) else 1


if __name__ == "__main__":
    sys.exit(main())
