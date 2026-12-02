import argparse
import gc
import json
import os
import subprocess
import time
import matplotlib.pyplot as plt
from solver import SaltFingerSolver


def render_frame_png(salinity, solver, frame_idx, total_frames, out_png):
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
    fig.patch.set_facecolor("#000000")
    ax.set_facecolor("#000000")

    ax.imshow(
        salinity.T,
        cmap="coolwarm",
        origin="lower",
        extent=[0.0, solver.Lx, 0.0, solver.Lz],
        aspect="equal",
        vmin=-0.5,
        vmax=0.5,
    )
    ax.set_title(
        f"Salt Fingers (CuPy) - Frame {frame_idx + 1}/{total_frames} (t={solver.sim_time:.4f})",
        fontsize=13,
        color="white",
        pad=10,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, facecolor=fig.get_facecolor(), edgecolor="none", dpi=100)
    plt.close(fig)
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="Isolated salt finger GPU test runner")
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--substeps", type=int, default=30)
    parser.add_argument("--output-dir", type=str, default="assets")
    args = parser.parse_args()

    print("=== ISOLATED SALT FINGER TEST RUNNER ===", flush=True)
    solver = SaltFingerSolver()

    work_frames = os.path.join(args.output_dir, "_tmp_frames")
    os.makedirs(work_frames, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    mp4_path = os.path.join(args.output_dir, "salt_finger_simulation.mp4")
    meta_path = os.path.join(args.output_dir, "simulation_meta.json")

    t_start = time.time()
    for frame in range(args.frames):
        t0 = time.time()
        salinity = solver.advance_frame(substeps=args.substeps if frame > 0 else 0)
        png_file = os.path.join(work_frames, f"frame_{frame:04d}.png")
        render_frame_png(salinity, solver, frame, args.frames, png_file)
        print(
            f"[PROGRESS] Frame {frame + 1}/{args.frames} in {time.time() - t0:.2f}s "
            f"(steps={solver.step_count}, t={solver.sim_time:.4f})",
            flush=True,
        )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            "30",
            "-i",
            os.path.join(work_frames, "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-b:v",
            "10M",
            mp4_path,
        ],
        check=True,
    )

    meta = {
        "frames": args.frames,
        "substeps_per_frame": args.substeps,
        "total_steps": solver.step_count,
        "sim_time": solver.sim_time,
        "domain": {"Nx": solver.Nx, "Nz": solver.Nz, "Lx": solver.Lx, "Lz": solver.Lz},
        "video_file": os.path.basename(mp4_path),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    total_sec = time.time() - t_start
    print(f"[SUCCESS] Wrote {mp4_path} and {meta_path} in {total_sec:.2f}s", flush=True)


if __name__ == "__main__":
    main()
