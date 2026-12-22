import argparse
import os
from pathlib import Path
import random


def parse_point_line(line: str):
	parts = line.strip().split()
	if not parts:
		return None
	# Expect at least: id, x, y, z, r, g, b, error
	if len(parts) < 8:
		raise ValueError(f"Malformed points3D line (expected >=8 tokens): {line}")
	pid = int(parts[0])
	x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
	r, g, b = int(parts[4]), int(parts[5]), int(parts[6])
	error = float(parts[7])
	tracks = parts[8:]  # variable length pairs (IMAGE_ID, POINT2D_IDX)
	return pid, x, y, z, r, g, b, error, tracks


def format_point_line(pid: int, x: float, y: float, z: float, r: int, g: int, b: int, error: float, tracks):
	base = f"{pid} {x} {y} {z} {r} {g} {b} {error}"
	if tracks:
		return base + " " + " ".join(map(str, tracks))
	return base


def augment_points(
	input_path: Path,
	output_path: Path,
	times: int,
	sigma: float,
	copy_tracks: bool,
	seed: int | None,
):
	if seed is not None:
		random.seed(seed)

	with input_path.open("r", encoding="utf-8") as f:
		lines = f.readlines()

	header_lines = []
	data_lines = []
	for line in lines:
		if not line.strip():
			continue
		if line.lstrip().startswith("#"):
			header_lines.append(line.rstrip("\n"))
		else:
			data_lines.append(line.rstrip("\n"))

	# Parse points and track max id
	points = []
	max_pid = 0
	for dl in data_lines:
		parsed = parse_point_line(dl)
		if parsed is None:
			continue
		pid, x, y, z, r, g, b, error, tracks = parsed
		points.append(parsed)
		max_pid = max(max_pid, pid)

	original_count = len(points)
	added_lines = []

	new_pid = max_pid + 1
	for pid, x, y, z, r, g, b, error, tracks in points:
		for _ in range(times):
			nx = x + random.gauss(0.0, sigma)
			ny = y + random.gauss(0.0, sigma)
			nz = z + random.gauss(0.0, sigma)
			new_tracks = tracks if copy_tracks and tracks else []
			added_lines.append(
				format_point_line(new_pid, nx, ny, nz, r, g, b, error, new_tracks)
			)
			new_pid += 1

	# Update or append the header with number of points
	updated_header = []
	num_line_idx = None
	for i, hl in enumerate(header_lines):
		lower = hl.lower()
		if lower.startswith("#") and "number of points:" in lower:
			num_line_idx = i
			break

	total_points = original_count + len(added_lines)
	num_line_text = f"# Number of points: {total_points}"

	if num_line_idx is not None:
		header_lines[num_line_idx] = num_line_text
		updated_header = header_lines
	else:
		updated_header = header_lines + [num_line_text]

	# Compose output
	out_lines = [h + "\n" for h in updated_header]
	out_lines += [dl + "\n" for dl in data_lines]
	out_lines += [al + "\n" for al in added_lines]

	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", encoding="utf-8") as f:
		f.writelines(out_lines)


def main():
	parser = argparse.ArgumentParser(
		description="Augment COLMAP points3D.txt by duplicating points with small noise"
	)
	default_input = Path(__file__).parent / "points3DOLD.txt"
	parser.add_argument(
		"--input",
		type=Path,
		default=default_input,
		help="Path to points3D.txt (default: same folder as this script)",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=Path(__file__).parent / "points3D.txt",
		help="Output file path (default: points3D.txt in same folder)",
	)
	parser.add_argument(
		"--times",
		type=int,
		default=1,
		help="Number of duplicates per original point",
	)
	parser.add_argument(
		"--sigma",
		type=float,
		default=0.01,
		help="Gaussian noise stddev for XYZ (units of coordinate space)",
	)
	parser.add_argument(
		"--copy-tracks",
		action="store_true",
		help="Copy TRACK entries to duplicates (may not be desirable for COLMAP)",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=None,
		help="Random seed for reproducibility",
	)

	args = parser.parse_args()

	if args.times < 1:
		raise SystemExit("--times must be >= 1")
	if args.sigma <= 0:
		raise SystemExit("--sigma must be > 0")

	augment_points(
		input_path=args.input,
		output_path=args.output,
		times=args.times,
		sigma=args.sigma,
		copy_tracks=args.copy_tracks,
		seed=args.seed,
	)

	print(
		f"Augmentation complete. Wrote: {args.output} (times={args.times}, sigma={args.sigma}, copy_tracks={args.copy_tracks})"
	)


if __name__ == "__main__":
	main()

