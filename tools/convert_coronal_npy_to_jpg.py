"""Create reviewable JPG previews from 3D coronal NumPy volumes.

The source arrays are never modified. By default, one middle slice is exported
per volume. Use --all-slices only when a complete lossy JPG export is required.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def display_slice(array: np.ndarray) -> Image.Image:
    values = np.asarray(array, dtype=np.float32)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("slice contains no finite pixels")
    low, high = np.percentile(finite, (1, 99))
    if high <= low:
        low, high = float(finite.min()), float(finite.max())
    if high <= low:
        pixels = np.zeros(values.shape, dtype=np.uint8)
    else:
        pixels = np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="L")


def contact_sheet(entries: list[tuple[str, Image.Image]], destination: Path) -> None:
    tile_w, tile_h, label_h, columns = 256, 256, 28, 4
    rows = (len(entries) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_w, rows * (tile_h + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(entries):
        x = (index % columns) * tile_w
        y = (index // columns) * (tile_h + label_h)
        canvas.paste(image.convert("RGB"), (x, y))
        draw.text((x + 8, y + tile_h + 6), label, fill=(12, 42, 67))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, quality=92, subsampling=0)


def convert(source: Path, output: Path, all_slices: bool, sheet_count: int) -> dict[str, int]:
    files = sorted(source.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {source}")
    preview_dir = output / ("all_slices" if all_slices else "middle_slices")
    preview_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    sheet_entries: list[tuple[str, Image.Image]] = []
    selected_for_sheet = set(np.linspace(0, len(files) - 1, min(sheet_count, len(files)), dtype=int))
    exported = 0
    for file_index, path in enumerate(files):
        volume = np.load(path, mmap_mode="r", allow_pickle=False)
        if volume.ndim != 3:
            raise ValueError(f"{path.name}: expected 3D array, got {volume.shape}")
        indices = range(volume.shape[0]) if all_slices else [volume.shape[0] // 2]
        middle_name = ""
        middle_image = None
        for slice_index in indices:
            image = display_slice(volume[slice_index])
            name = f"{path.stem}_slice_{slice_index:03d}.jpg"
            image.save(preview_dir / name, quality=95, subsampling=0)
            exported += 1
            if slice_index == volume.shape[0] // 2:
                middle_name, middle_image = name, image
        if file_index in selected_for_sheet:
            if middle_image is None:
                middle_image = display_slice(volume[volume.shape[0] // 2])
            sheet_entries.append((f"{path.name} · slice {volume.shape[0] // 2}", middle_image))
        manifest_rows.append({
            "source_file": str(path),
            "shape": "x".join(map(str, volume.shape)),
            "dtype": str(volume.dtype),
            "middle_slice_index": volume.shape[0] // 2,
            "middle_jpg": str(preview_dir / middle_name) if middle_name else "",
            "minimum": int(volume.min()),
            "maximum": int(volume.max()),
        })
    with (output / "conversion_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    contact_sheet(sheet_entries, output / "coronal_middle_slice_contact_sheet.jpg")
    return {"volumes": len(files), "jpgs": exported, "contact_sheet_items": len(sheet_entries)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--all-slices", action="store_true")
    parser.add_argument("--contact-sheet-count", type=int, default=12)
    args = parser.parse_args()
    print(convert(args.source, args.output, args.all_slices, args.contact_sheet_count))


if __name__ == "__main__":
    main()
