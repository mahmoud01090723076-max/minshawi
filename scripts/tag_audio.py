"""Quran Audio QuranTech-Compliant ID3v2 Tagging Engine.

Applies high-speed in-place ID3v2 metadata tagging for Quran audio files
without re-encoding audio data, following the QuranTech architectural standard.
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
from typing import Sequence

from mutagen.id3 import (
    COMM,
    ID3,
    ID3NoHeaderError,
    TALB,
    TCOM,
    TCON,
    TDRC,
    TIT2,
    TPOS,
    TPE1,
    TPE2,
    TRCK,
)


@lru_cache(maxsize=1)
def load_surah_catalog() -> dict[int, str]:
    """Load the 114 Surah names catalog."""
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
            return {int(k): v["ar"] for k, v in data.items()}
    return {}


@lru_cache(maxsize=1)
def load_surah_ayah_counts() -> dict[int, int]:
    """Load total ayah count per Surah from verified Quran texts."""
    candidates = [
        Path("data/assets/quran_uthmani.json"),
        Path("data/metadata/quran_uthmani.json"),
        Path("assets/quran_uthmani.json"),
        Path(__file__).resolve().parent.parent / "data/assets/quran_uthmani.json",
        Path(__file__).resolve().parent.parent / "assets/quran_uthmani.json",
    ]
    for c in candidates:
        if c.is_file():
            try:
                data = json.loads(c.read_text(encoding="utf-8"))
                counts: dict[int, int] = {}
                for stem in data.keys():
                    match = re.match(r"^(\d{3})(\d{3})$", stem)
                    if match:
                        s, a = int(match.group(1)), int(match.group(2))
                        counts[s] = max(counts.get(s, 0), a)
                if counts:
                    return counts
            except Exception:
                pass

    # Standard Hafs fallback counts
    standard_counts = {
        1: 7, 2: 286, 3: 200, 4: 176, 5: 120, 6: 165, 7: 206, 8: 75, 9: 129, 10: 109,
        11: 123, 12: 111, 13: 43, 14: 52, 15: 99, 16: 128, 17: 111, 18: 110, 19: 98, 20: 135,
        21: 112, 22: 78, 23: 118, 24: 64, 25: 77, 26: 227, 27: 93, 28: 88, 29: 69, 30: 60,
        31: 34, 32: 30, 33: 73, 34: 54, 35: 45, 36: 83, 37: 182, 38: 88, 39: 75, 40: 85,
        41: 54, 42: 53, 43: 89, 44: 59, 45: 37, 46: 35, 47: 38, 48: 29, 49: 18, 50: 45,
        51: 60, 52: 49, 53: 62, 54: 55, 55: 78, 56: 96, 57: 29, 58: 22, 59: 24, 60: 13,
        61: 14, 62: 11, 63: 11, 64: 18, 65: 12, 66: 12, 67: 30, 68: 52, 69: 52, 70: 44,
        71: 28, 72: 28, 73: 20, 74: 56, 75: 40, 76: 31, 77: 50, 78: 40, 79: 46, 80: 42,
        81: 29, 82: 19, 83: 36, 84: 25, 85: 22, 86: 17, 87: 19, 88: 26, 89: 30, 90: 20,
        91: 15, 92: 21, 93: 11, 94: 8, 95: 8, 96: 19, 97: 5, 98: 8, 99: 8, 100: 11,
        101: 11, 102: 8, 103: 3, 104: 9, 105: 5, 106: 4, 107: 7, 108: 3, 109: 6, 110: 3,
        111: 5, 112: 4, 113: 5, 114: 6
    }
    return standard_counts


@dataclass(frozen=True)
class TagConfig:
    """Configuration settings for QuranTech-compliant ID3 metadata."""

    artist: str = "محمد صديق المنشاوي وترديد الأطفال"
    album_artist: str = "محمد صديق المنشاوي وترديد الأطفال"
    album: str = "المصحف المعلم (الختمة الثانية 1965م)"
    riwayah: str = "حفص عن عاصم من طريق الشاطبية"
    genre: str = "القرآن الكريم / Quran"
    year: str = "2026"
    comment: str = "المصحف المعلم التفاعلي المدمج للشيخ محمد صديق المنشاوي وترديد الأطفال - تسجيلات الإذاعة المصرية النادرة (1385هـ / 1965م)"
    workers: int = 4


def parse_track_info(stem: str) -> tuple[str, str, str]:
    """Parse stem into Title, Track/Total, and Disc/Total."""
    surah_catalog = load_surah_catalog()
    ayah_counts = load_surah_ayah_counts()

    # Match part segment SSSAAA_PPP
    m_part = re.match(r"^(\d{3})(\d{3})_(\d{3})$", stem)
    if m_part:
        s_num, a_num, p_num = int(m_part.group(1)), int(m_part.group(2)), int(m_part.group(3))
        s_name = surah_catalog.get(s_num, f"سورة {s_num}")
        total_a = ayah_counts.get(s_num, a_num)
        title = f"سورة {s_name}: الآية {a_num} (مقطع {p_num:02d})"
        track = f"{a_num}/{total_a}"
        disc = f"{s_num}/114"
        return title, track, disc

    # Match full ayah SSSAAA
    m_ayah = re.match(r"^(\d{3})(\d{3})$", stem)
    if m_ayah:
        s_num, a_num = int(m_ayah.group(1)), int(m_ayah.group(2))
        s_name = surah_catalog.get(s_num, f"سورة {s_num}")
        total_a = ayah_counts.get(s_num, a_num)
        title = f"سورة {s_name}: الآية {a_num}"
        track = f"{a_num}/{total_a}"
        disc = f"{s_num}/114"
        return title, track, disc

    return stem, "1/1", "1/114"


def apply_id3_tags(file_path: Path, config: TagConfig) -> bool:
    """Inject QuranTech-compliant ID3v2 tags directly into an MP3 file."""
    try:
        try:
            tags = ID3(file_path)
        except ID3NoHeaderError:
            tags = ID3()

        title, track_no, disc_no = parse_track_info(file_path.stem)

        # Apply standardized ID3v2.4 frames with UTF-8 encoding (encoding=3)
        tags["TIT2"] = TIT2(encoding=3, text=title)
        tags["TPE1"] = TPE1(encoding=3, text=config.artist)
        tags["TPE2"] = TPE2(encoding=3, text=config.album_artist)
        tags["TALB"] = TALB(encoding=3, text=config.album)
        tags["TCOM"] = TCOM(encoding=3, text=config.riwayah)
        tags["TCON"] = TCON(encoding=3, text=config.genre)
        tags["TDRC"] = TDRC(encoding=3, text=config.year)
        tags["TRCK"] = TRCK(encoding=3, text=track_no)
        tags["TPOS"] = TPOS(encoding=3, text=disc_no)
        tags["COMM"] = COMM(encoding=3, lang="ara", desc="", text=[config.comment])

        tags.save(file_path, v2_version=4)
        return True
    except Exception as exc:
        sys.stderr.write(f"Error tagging {file_path.name}: {exc}\n")
        return False


def tag_worker(args: tuple[Path, TagConfig]) -> bool:
    """Parallel worker for tagging a single file."""
    file_path, config = args
    return apply_id3_tags(file_path, config)


def main() -> int:
    p = argparse.ArgumentParser(description="Quran Audio QuranTech ID3 Tagging Engine.")
    p.add_argument(
        "target",
        type=Path,
        nargs="?",
        default=Path("outputs/teacher_student_mushaf"),
        help="Path to MP3 file or folder (default: outputs/teacher_student_mushaf).",
    )
    p.add_argument("--artist", type=str, default="محمد صديق المنشاوي وترديد الأطفال", help="Lead artist.")
    p.add_argument("--album-artist", type=str, default="محمد صديق المنشاوي وترديد الأطفال", help="Album artist.")
    p.add_argument("--album", type=str, default="المصحف المعلم (الختمة الثانية 1965م)", help="Album name.")
    p.add_argument("--riwayah", type=str, default="حفص عن عاصم من طريق الشاطبية", help="Riwayah/Transmission.")
    p.add_argument("--year", type=str, default="2026", help="Year.")
    p.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1), help="Parallel workers.")
    args = p.parse_args()

    if args.target.is_file() and args.target.suffix.lower() == ".mp3":
        files = [args.target]
    elif args.target.is_dir():
        files = sorted(args.target.rglob("*.mp3"))
    else:
        files = []

    if not files:
        sys.stderr.write(f"No MP3 files found in: {args.target}\n")
        return 1

    cfg = TagConfig(
        artist=args.artist,
        album_artist=args.album_artist,
        album=args.album,
        riwayah=args.riwayah,
        year=args.year,
        workers=args.workers,
    )

    sys.stdout.write(f"Applying QuranTech ID3v2 tags to {len(files)} MP3 files using {cfg.workers} workers...\n")
    sys.stdout.flush()

    tasks = [(f, cfg) for f in files]
    with ProcessPoolExecutor(max_workers=cfg.workers) as ex:
        results = list(ex.map(tag_worker, tasks))
        success = sum(1 for r in results if r)

    sys.stdout.write(f"[TAGGED] {success}/{len(files)} MP3 files tagged successfully.\n")
    sys.stdout.flush()
    return 0 if success == len(files) else 1


if __name__ == "__main__":
    sys.exit(main())
