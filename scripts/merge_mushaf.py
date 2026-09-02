"""Quran Audio Interleaved Teacher-Student Merger (Ultra-Clean Parallel Engine).

Merges two segmented recitations into a unified pedagogical recitation (المصحف المعلم)
segment by segment, reading Surah info from surahs.json.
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
import sqlite3
import sys
from typing import Any, Sequence

from pydub import AudioSegment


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


@dataclass(frozen=True)
class MergeConfig:
    """Configuration for teacher-student audio merging."""

    workers: int = 4
    bitrate: str = "128k"
    sample_rate: int = 44100
    channels: int = 1


def format_duration(total_ms: int) -> str:
    """Format milliseconds into standard HH:MM:SS.mmm string."""
    hours, rem = divmod(total_ms, 3600000)
    minutes, rem = divmod(rem, 60000)
    seconds, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"


def resolve_surah_info(stem: str) -> tuple[int | None, int | None, str, str]:
    """Parse Surah and Ayah numbers from EveryAyah SSSAAA convention."""
    match = re.match(r"^(\d{3})(\d{3})$", stem)
    if match:
        s_num, a_num = int(match.group(1)), int(match.group(2))
        names = load_surah_catalog().get(s_num, ("غير معروف", "Unknown"))
        return s_num, a_num, names[0], names[1]
    return None, None, "", ""


def build_interleaved_audio(
    teacher_files: Sequence[Path], student_files: Sequence[Path], cfg: MergeConfig
) -> tuple[AudioSegment, list[dict[str, Any]]]:
    """Concatenate teacher and student audio chunks into an interleaved pedagogical recitation."""
    combined = AudioSegment.silent(duration=0, frame_rate=cfg.sample_rate).set_channels(cfg.channels)
    events: list[dict[str, Any]] = []

    # Case 1: Exact 1-to-1 matching segments (99.05% of the Quran)
    if len(teacher_files) == len(student_files):
        for idx, (t_file, s_file) in enumerate(zip(teacher_files, student_files), start=1):
            # Teacher turn
            t_audio = AudioSegment.from_file(t_file)
            t_start = len(combined)
            combined += t_audio
            events.append({"speaker": "teacher", "segment_index": idx, "start_ms": t_start, "end_ms": len(combined), "duration_ms": len(combined) - t_start})

            # Student turn
            s_audio = AudioSegment.from_file(s_file)
            s_start = len(combined)
            combined += s_audio
            events.append({"speaker": "student", "segment_index": idx, "start_ms": s_start, "end_ms": len(combined), "duration_ms": len(combined) - s_start})

    # Case 2: Unequal pause counts (complete fallback ensuring 0% audio loss)
    else:
        for idx, t_file in enumerate(teacher_files, start=1):
            t_audio = AudioSegment.from_file(t_file)
            t_start = len(combined)
            combined += t_audio
            events.append({"speaker": "teacher", "segment_index": idx, "start_ms": t_start, "end_ms": len(combined), "duration_ms": len(combined) - t_start})

        for idx, s_file in enumerate(student_files, start=1):
            s_audio = AudioSegment.from_file(s_file)
            s_start = len(combined)
            combined += s_audio
            events.append({"speaker": "student", "segment_index": idx, "start_ms": s_start, "end_ms": len(combined), "duration_ms": len(combined) - s_start})

    return combined, events


def merge_verse_worker(args: tuple[Path, Path, Path, MergeConfig]) -> dict[str, Any] | None:
    """Process and merge teacher and student segments for a single verse."""
    t_vdir, s_vdir, out_base, cfg = args
    stem = t_vdir.name

    t_files = sorted(p for p in t_vdir.iterdir() if p.is_file() and p.suffix.lower() == ".mp3")
    s_files = sorted(p for p in s_vdir.iterdir() if p.is_file() and p.suffix.lower() == ".mp3")

    if not t_files or not s_files:
        sys.stderr.write(f"Missing segments in {stem}\n")
        return None

    try:
        combined, events = build_interleaved_audio(t_files, s_files, cfg)
        target_dir = out_base / stem
        target_dir.mkdir(parents=True, exist_ok=True)

        combined.export(target_dir / f"{stem}.mp3", format="mp3", bitrate=cfg.bitrate, parameters=["-ar", str(cfg.sample_rate), "-ac", str(cfg.channels)])

        s_num, a_num, ar_name, en_name = resolve_surah_info(stem)
        manifest = {
            "verse_key": f"{s_num}:{a_num}" if s_num else stem,
            "surah_number": s_num, "ayah_number": a_num,
            "surah_name_ar": ar_name, "surah_name_en": en_name,
            "total_duration_ms": len(combined), "formatted_duration": format_duration(len(combined)),
            "events": events,
        }
        (target_dir / "interleaved_segments.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.stdout.write(f"[MERGED] {stem}: {len(events)} turns -> {target_dir.name}/\n")
        return {"stem": stem, "surah": s_num, "ayah": a_num, "surah_ar": ar_name, "total_ms": len(combined), "events": len(events)}
    except Exception as exc:
        sys.stderr.write(f"Error merging {stem}: {exc}\n")
        return None


def build_master_db(out_dir: Path, records: Sequence[dict[str, Any]]) -> None:
    """Build unified master SQLite database for the interleaved teacher-student recitation."""
    db_path = out_dir / "interleaved_mushaf.db"
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS verses (verse_key TEXT PRIMARY KEY, surah INTEGER, ayah INTEGER, surah_ar TEXT, duration_ms INTEGER, events_count INTEGER)")
    c.execute("DELETE FROM verses")
    for r in records:
        c.execute("INSERT INTO verses VALUES (?, ?, ?, ?, ?, ?)", (r["stem"], r["surah"], r["ayah"], r["surah_ar"], r["total_ms"], r["events"]))
    conn.commit()
    conn.close()


def main() -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description="Merge teacher and student recitations into an interleaved Mushaf.")
    p.add_argument("--teacher-dir", type=Path, required=True, help="Teacher segments folder.")
    p.add_argument("--student-dir", type=Path, required=True, help="Student segments folder.")
    p.add_argument("--output-dir", type=Path, default=Path("Minshawy_Teacher_128kbps"), help="Output folder.")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1), help="Worker count.")
    args = p.parse_args()

    if not args.teacher_dir.is_dir() or not args.student_dir.is_dir():
        sys.stderr.write("Teacher or Student directory does not exist.\n")
        return 1

    cfg = MergeConfig(workers=args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t_sub = {p.name: p for p in args.teacher_dir.iterdir() if p.is_dir() and p.resolve() != args.output_dir.resolve()}
    s_sub = {p.name: p for p in args.student_dir.iterdir() if p.is_dir() and p.resolve() != args.output_dir.resolve()}
    common = sorted(set(t_sub.keys()) & set(s_sub.keys()))

    if not common:
        sys.stderr.write("No matching verse subdirectories found.\n")
        return 1

    tasks = [(t_sub[k], s_sub[k], args.output_dir, cfg) for k in common]

    with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
        results = [r for r in ex.map(merge_verse_worker, tasks) if r]

    if results:
        build_master_db(args.output_dir, results)

    sys.stdout.write(f"\nMerging complete: {len(results)}/{len(tasks)} verses generated.\n")
    return 0 if len(results) == len(tasks) else 1


if __name__ == "__main__":
    sys.exit(main())
