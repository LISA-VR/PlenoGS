"""Scale COLMAP text model units.

This script edits COLMAP text-model files in-place:
- images.txt: scales the camera translation (TX, TY, TZ)
- points3D.txt: scales the 3D point coordinates (X, Y, Z)

Typical use-cases:
- meters -> millimeters: multiply by 1000
- millimeters -> meters: divide by 1000

The script creates a backup next to each file by default.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Iterable, Sequence, Tuple


def _split_line_ending(line: str) -> Tuple[str, str]:
	if line.endswith("\r\n"):
		return line[:-2], "\r\n"
	if line.endswith("\n"):
		return line[:-1], "\n"
	if line.endswith("\r"):
		return line[:-1], "\r"
	return line, ""


def _format_float(value: float) -> str:
	# Avoid -0 in output.
	if value == 0.0:
		return "0"
	if abs(value) < 1e-15:
		return "0"
	return f"{value:.17g}"


def _maybe_create_backup(path: Path, backup_suffix: str) -> None:
	if not backup_suffix:
		return

	backup_path = Path(f"{path}{backup_suffix}")
	if backup_path.exists():
		# Keep the first backup; don't overwrite it silently.
		return

	shutil.copy2(path, backup_path)


def _read_lines(path: Path) -> list[str]:
	# newline='' preserves original line endings when reading.
	with path.open("r", encoding="utf-8", newline="") as f:
		return f.readlines()


def _write_lines(path: Path, lines: Iterable[str]) -> None:
	with path.open("w", encoding="utf-8", newline="") as f:
		for line in lines:
			f.write(line)


def _scale_images_txt_lines(lines: Sequence[str], factor: float) -> list[str]:
	out: list[str] = []
	i = 0
	while i < len(lines):
		line = lines[i]
		content, ending = _split_line_ending(line)
		stripped = content.strip()

		if stripped == "" or stripped.startswith("#"):
			out.append(line)
			i += 1
			continue

		# COLMAP images.txt spec (per image, two lines):
		# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
		parts = content.split(maxsplit=9)
		if len(parts) < 9:
			raise ValueError(
				f"Unexpected images.txt format at line {i + 1}: expected at least 9 columns, got {len(parts)}"
			)

		try:
			parts[5] = _format_float(float(parts[5]) * factor)
			parts[6] = _format_float(float(parts[6]) * factor)
			parts[7] = _format_float(float(parts[7]) * factor)
		except ValueError as exc:
			raise ValueError(f"Failed to parse translation at images.txt line {i + 1}") from exc

		out.append(" ".join(parts) + ending)

		# Next line is POINTS2D; copy it verbatim.
		if i + 1 >= len(lines):
			raise ValueError(
				f"images.txt ended unexpectedly after an image line at {i + 1}; expected a POINTS2D line"
			)
		out.append(lines[i + 1])
		i += 2

	return out


def _scale_points3d_txt_lines(lines: Sequence[str], factor: float) -> list[str]:
	out: list[str] = []
	for idx, line in enumerate(lines):
		content, ending = _split_line_ending(line)
		stripped = content.strip()

		if stripped == "" or stripped.startswith("#"):
			out.append(line)
			continue

		# COLMAP points3D.txt spec:
		# POINT3D_ID X Y Z R G B ERROR TRACK...
		parts = content.split()
		if len(parts) < 8:
			raise ValueError(
				f"Unexpected points3D.txt format at line {idx + 1}: expected at least 8 columns, got {len(parts)}"
			)

		try:
			parts[1] = _format_float(float(parts[1]) * factor)
			parts[2] = _format_float(float(parts[2]) * factor)
			parts[3] = _format_float(float(parts[3]) * factor)
		except ValueError as exc:
			raise ValueError(f"Failed to parse XYZ at points3D.txt line {idx + 1}") from exc

		out.append(" ".join(parts) + ending)

	return out


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=(
			"Scale COLMAP text-model units by editing images.txt and points3D.txt in-place. "
			"Use --m2mm to multiply by 1000, or --mm2m to divide by 1000."
		)
	)
	parser.add_argument("images_txt", type=Path, help="Path to COLMAP images.txt")
	parser.add_argument("points3d_txt", type=Path, help="Path to COLMAP points3D.txt")
	mode = parser.add_mutually_exclusive_group(required=True)
	mode.add_argument("--m2mm", action="store_true", help="Multiply translations/XYZ by 1000")
	mode.add_argument("--mm2m", action="store_true", help="Divide translations/XYZ by 1000")
	parser.add_argument(
		"--backup-suffix",
		default=".bak",
		help=(
			"Backup suffix to create before overwriting (default: .bak). "
			"Set to an empty string to disable backups. If the backup file already exists, it is kept."
		),
	)
	return parser.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> int:
	args = _parse_args(sys.argv[1:] if argv is None else argv)

	if args.m2mm:
		factor = 1000.0
	else:
		factor = 1.0 / 1000.0

	images_path: Path = args.images_txt
	points_path: Path = args.points3d_txt

	if not images_path.exists():
		print(f"error: images.txt not found: {images_path}", file=sys.stderr)
		return 2
	if not points_path.exists():
		print(f"error: points3D.txt not found: {points_path}", file=sys.stderr)
		return 2

	_maybe_create_backup(images_path, args.backup_suffix)
	_maybe_create_backup(points_path, args.backup_suffix)

	images_lines = _read_lines(images_path)
	points_lines = _read_lines(points_path)

	scaled_images = _scale_images_txt_lines(images_lines, factor=factor)
	scaled_points = _scale_points3d_txt_lines(points_lines, factor=factor)

	_write_lines(images_path, scaled_images)
	_write_lines(points_path, scaled_points)

	return 0


if __name__ == "__main__":
	raise SystemExit(main())
