#!/usr/bin/env python3
"""Migrate legacy Spark X3 text GGUFs to the upstream KV source map.

    python scripts/convert_spark3_gguf.py model.gguf --outfile model-new.gguf
    python scripts/convert_spark3_gguf.py models/ --outdir models/kv_source_map

Only GGUF metadata changes. No HF checkpoint, PyTorch or requantization is needed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))

import gguf
from gguf.scripts.gguf_new_metadata import copy_with_new_metadata, get_field_data


SOURCE = "spark3.attention.kv_source_layer"
SOURCE_MAP = gguf.Keys.Attention.KV_SOURCE_MAP.format(arch="spark3")
SWA_SECTIONS = "spark3.rope.dimension_sections_swa"
INTERLEAVED = "spark3.rope.interleaved"
INTERLEAVED_SWA = "spark3.rope.interleaved_swa"
LEGACY_KEYS = (SOURCE, SWA_SECTIONS, INTERLEAVED, INTERLEAVED_SWA)


def source_map(reader: gguf.GGUFReader) -> list[int] | None:
    source = get_field_data(reader, SOURCE)
    if source is None or source == -1:
        return None

    layers = get_field_data(reader, "spark3.block_count")
    swa = get_field_data(reader, "spark3.attention.sliding_window_pattern")
    if not isinstance(swa, list) or len(swa) != layers or any(v not in (0, 1) for v in swa):
        raise ValueError("expected one sliding-window flag per layer")
    if type(source) is not int or not 0 <= source < layers or swa[source]:
        raise ValueError(f"invalid CED source layer {source}")

    mapping = [source if i > source and not window else i for i, window in enumerate(swa)]
    existing = get_field_data(reader, SOURCE_MAP)
    if existing is not None and existing != mapping:
        raise ValueError("the existing KV source map conflicts with the legacy CED source")
    return mapping


def check_rope(reader: gguf.GGUFReader) -> None:
    # Only drop settings that the Spark3 graph can reconstruct from standard keys.
    mrope = any(get_field_data(reader, "spark3.rope.dimension_sections") or [])
    for key in (INTERLEAVED, INTERLEAVED_SWA):
        if key in reader.fields and get_field_data(reader, key) != mrope:
            raise ValueError(f"unsupported {key} for this RoPE configuration")
    sections = get_field_data(reader, SWA_SECTIONS)
    if sections is not None:
        dims = get_field_data(reader, "spark3.rope.dimension_count_swa")
        if mrope and (not isinstance(dims, int) or dims <= 0 or dims % 2):
            raise ValueError("invalid SWA rotary dimension")
        pairs = dims // 2 if mrope else 0
        if sections != [(pairs + 2) // 3, (pairs + 1) // 3, pairs // 3, 0]:
            raise ValueError(f"cannot reproduce SWA RoPE sections {sections}")


def convert(src: Path, dst: Path, *, dry_run: bool = False) -> None:
    reader = gguf.GGUFReader(src)
    if get_field_data(reader, gguf.Keys.General.ARCHITECTURE) != "spark3":
        print(f"Skipping {src} (not a Spark3 text model)")
        return
    if not any(key in reader.fields for key in LEGACY_KEYS):
        print(f"Skipping {src} (no legacy metadata)")
        return
    if (get_field_data(reader, gguf.Keys.Split.LLM_KV_SPLIT_COUNT) or 1) > 1:
        raise ValueError("merge GGUF shards before conversion")
    mapping = source_map(reader)
    check_rope(reader)
    if dst.exists():
        raise FileExistsError(f"output already exists: {dst}")
    print(f"{src} -> {dst} ({len(reader.tensors)} tensors)", flush=True)
    if dry_run:
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete file and never replace a pre-existing model.
    with TemporaryDirectory(dir=dst.parent) as tmp:
        path = Path(tmp) / "converted.gguf"
        writer = gguf.GGUFWriter(path, "spark3", endianess=reader.endianess)
        writer.data_alignment = int(reader.alignment)
        try:
            if mapping is not None and SOURCE_MAP not in reader.fields:
                writer.add_kv_source_map(mapping)
            copy_with_new_metadata(reader, writer, {}, LEGACY_KEYS)
        finally:
            writer.close()
        dst.hardlink_to(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="GGUF file or directory of GGUF files")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--outfile", type=Path, help="destination for one input file")
    output.add_argument("--outdir", type=Path, help="output directory (default: kv_source_map under the input directory)")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs without writing files")
    args = parser.parse_args()
    batch = args.input.is_dir()
    if batch and args.outfile:
        parser.error("--outfile requires a single input file")
    files = sorted(args.input.glob("*.gguf")) if batch else [args.input]
    if not files:
        parser.error("no GGUF files found")
    failed = False
    for src in files:
        dst = args.outfile or (args.outdir or src.parent / "kv_source_map") / src.name
        if batch and dst.exists() and dst != src:
            print(f"Skipping {src} (output already exists: {dst})")
            continue
        try:
            convert(src, dst, dry_run=args.dry_run)
        except (OSError, ValueError) as exc:
            print(f"{src}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
