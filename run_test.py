#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import subprocess
import time
import numpy as np
import cupy as cp
from matplotlib import cm


GPU_TIERS = {
    "T4":   {"nx": 512,  "ny": 512,  "frames": 180, "dtype": "float32", "nu": 1.2e-4, "kappa_T": 1.2e-4, "kappa_S": 1.2e-5, "dt": 1.5e-4, "steps_per_frame": 12},
    "L4":   {"nx": 1024, "ny": 1024, "frames": 300, "dtype": "float32", "nu": 6.0e-5, "kappa_T": 6.0e-5, "kappa_S": 6.0e-6, "dt": 8.0e-5, "steps_per_frame": 16},
    "G4":   {"nx": 1536, "ny": 1536, "frames": 360, "dtype": "float32", "nu": 3.5e-5, "kappa_T": 3.5e-5, "kappa_S": 3.5e-6, "dt": 5.5e-5, "steps_per_frame": 18},
    "A100": {"nx": 2048, "ny": 2048, "frames": 450, "dtype": "float64", "nu": 2.5e-5, "kappa_T": 2.5e-5, "kappa_S": 2.5e-6, "dt": 4.0e-5, "steps_per_frame": 22},
}


def detect_gpu_tier():
    props = cp.cuda.runtime.getDeviceProperties(0)
    raw_name = props["name"].decode("utf-8") if isinstance(props["name"], bytes) else str(props["name"])
    upper = raw_name.upper()
    for tier in ("A100", "G4", "L4", "T4"):
        if tier in upper:
            return tier, raw_name
    return "T4", raw_name


def main():
    parser = argparse.ArgumentParser(description="GPU-adaptive 2D double-diffusive salt-finger simulation")
    parser.add_argument("--tier", choices=["AUTO", "T4", "L4", "G4", "A100"], default="AUTO")
    parser.add_argument("--frames", type=int, default=None, help="Override frame count")
    parser.add_argument("--out-dir", type=str, default="assets")
    args = parser.parse_args()

    detected_tier, gpu_name = detect_gpu_tier()
    tier = detected_tier if args.tier == "AUTO" else args.tier
    cfg = dict(GPU_TIERS[tier])
    if args.frames is not None:
        cfg["frames"] = args.frames

    nx, ny = cfg["nx"], cfg["ny"]
    dtype = cp.float64 if cfg["dtype"] == "float64" else cp.float32
    nu = dtype(cfg["nu"])
    kappa_T = dtype(cfg["kappa_T"])
    kappa_S = dtype(cfg["kappa_S"])
    dt = dtype(cfg["dt"])
    g_alpha = dtype(1.4)
    g_beta = dtype(1.0)

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_dir = os.path.join(args.out_dir, f"_tmp_frames_{tier}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    # 2D periodic domain [0, 1] x [0, 1] with top/bottom sponge layers to prevent wrap-around leakage
    x = cp.linspace(0.0, 1.0, nx, endpoint=False, dtype=dtype)
    y = cp.linspace(0.0, 1.0, ny, endpoint=False, dtype=dtype)
    X, Y = cp.meshgrid(x, y, indexing="xy")

    kx = (2.0 * np.pi * cp.fft.fftfreq(nx, d=1.0 / nx)).astype(dtype)
    ky = (2.0 * np.pi * cp.fft.fftfreq(ny, d=1.0 / ny)).astype(dtype)
    KX, KY = cp.meshgrid(kx, ky, indexing="xy")
    K2 = KX**2 + KY**2
    inv_K2 = cp.where(K2 > 0, 1.0 / K2, 0.0).astype(dtype)

    # 2/3 dealiasing mask
    kmax_x = (2.0 * np.pi * nx / 2.0) * (2.0 / 3.0)
    kmax_y = (2.0 * np.pi * ny / 2.0) * (2.0 / 3.0)
    dealias = ((cp.abs(KX) < kmax_x) & (cp.abs(KY) < kmax_y)).astype(dtype)

    # Sharp interface at y = 0.5: warm/salty top (1.0), cold/fresh bottom (0.0)
    interface_width = dtype(0.004)
    base_profile = dtype(0.5) * (dtype(1.0) + cp.tanh((Y - dtype(0.5)) / interface_width))

    # Multi-mode perturbation strictly localized to the interface (zero noise in bulk layers)
    rng = cp.random.default_rng(42)
    envelope = cp.exp(-((Y - dtype(0.5)) / dtype(0.008)) ** 2).astype(dtype)
    pert = cp.zeros_like(X)
    for m in range(18, 56):
        phase = dtype(rng.uniform(0.0, 2.0 * np.pi))
        amp = dtype(rng.uniform(0.5, 1.0))
        pert += amp * cp.sin(dtype(2.0 * np.pi * m) * X + phase)
    pert = dtype(0.018) * (pert / cp.max(cp.abs(pert))) * envelope

    T = cp.clip(base_profile + pert, 0.0, 1.0).astype(dtype)
    S = cp.clip(base_profile + dtype(1.15) * pert, 0.0, 1.0).astype(dtype)
    omega = cp.zeros((ny, nx), dtype=dtype)

    # Sponge damping near y=0 and y=1 so fluid stays quiescent at top/bottom walls
    sponge = (
        dtype(40.0)
        * (
            cp.exp(-((Y / dtype(0.04)) ** 2))
            + cp.exp(-(((dtype(1.0) - Y) / dtype(0.04)) ** 2))
        )
    ).astype(dtype)

    # Exact integrating-factor diffusion multipliers
    exp_nu = cp.exp(-nu * K2 * dt).astype(dtype)
    exp_T = cp.exp(-kappa_T * K2 * dt).astype(dtype)
    exp_S = cp.exp(-kappa_S * K2 * dt).astype(dtype)

    def rhs(om_hat, T_hat, S_hat):
        psi_hat = om_hat * inv_K2
        u = cp.fft.ifft2(1j * KY * psi_hat).real
        v = cp.fft.ifft2(-1j * KX * psi_hat).real

        om_x = cp.fft.ifft2(1j * KX * om_hat).real
        om_y = cp.fft.ifft2(1j * KY * om_hat).real
        T_x = cp.fft.ifft2(1j * KX * T_hat).real
        T_y = cp.fft.ifft2(1j * KY * T_hat).real
        S_x = cp.fft.ifft2(1j * KX * S_hat).real
        S_y = cp.fft.ifft2(1j * KY * S_hat).real

        om = cp.fft.ifft2(om_hat).real
        T_phys = cp.fft.ifft2(T_hat).real
        S_phys = cp.fft.ifft2(S_hat).real

        # Buoyancy torque: d/dx(g*alpha*T - g*beta*S)
        buoy_x = g_alpha * T_x - g_beta * S_x

        nl_om = cp.fft.fft2(-(u * om_x + v * om_y) + buoy_x - sponge * om) * dealias
        nl_T = cp.fft.fft2(-(u * T_x + v * T_y) - sponge * (T_phys - base_profile)) * dealias
        nl_S = cp.fft.fft2(-(u * S_x + v * S_y) - sponge * (S_phys - base_profile)) * dealias
        return nl_om, nl_T, nl_S

    om_hat = cp.fft.fft2(omega) * dealias
    T_hat = cp.fft.fft2(T) * dealias
    S_hat = cp.fft.fft2(S) * dealias

    render_size = min(1080, ny)
    stride = max(1, ny // render_size)
    cmap = cm.get_cmap("coolwarm")

    t_sim = 0.0
    step_count = 0
    t0 = time.time()

    print(f"=== SALT FINGER SIMULATION | TIER={tier} ({gpu_name}) | GRID={nx}x{ny} | DTYPE={cfg['dtype']} | FRAMES={cfg['frames']} ===")

    for frame_idx in range(1, cfg["frames"] + 1):
        f_start = time.time()
        if frame_idx > 1:
            for _ in range(cfg["steps_per_frame"]):
                k1_om, k1_T, k1_S = rhs(om_hat, T_hat, S_hat)
                om_1 = (om_hat + dt * k1_om) * exp_nu
                T_1 = (T_hat + dt * k1_T) * exp_T
                S_1 = (S_hat + dt * k1_S) * exp_S

                k2_om, k2_T, k2_S = rhs(om_1, T_1, S_1)
                om_hat = (om_hat * exp_nu + dtype(0.5) * dt * (k1_om * exp_nu + k2_om)) * dealias
                T_hat = (T_hat * exp_T + dtype(0.5) * dt * (k1_T * exp_T + k2_T)) * dealias
                S_hat = (S_hat * exp_S + dtype(0.5) * dt * (k1_S * exp_S + k2_S)) * dealias

                t_sim += float(dt)
                step_count += 1

        S_vis = cp.clip(cp.fft.ifft2(S_hat).real[::stride, ::stride], 0.0, 1.0)
        S_cpu = cp.asnumpy(S_vis)[::-1, :]
        rgba = (cmap(S_cpu)[:, :, :3] * 255.0).astype(np.uint8)

        frame_path = os.path.join(tmp_dir, f"frame_{frame_idx:04d}.raw")
        rgba.tofile(frame_path)

        if frame_idx == 1 or frame_idx % 10 == 0 or frame_idx == cfg["frames"]:
            cp.cuda.Stream.null.synchronize()
            print(f"[PROGRESS] [{tier}] Frame {frame_idx}/{cfg['frames']} in {time.time() - f_start:.2f}s (steps={step_count}, t={t_sim:.4f})")

    mp4_name = f"salt_finger_{tier}.mp4"
    meta_name = f"simulation_meta_{tier}.json"
    mp4_path = os.path.join(args.out_dir, mp4_name)
    meta_path = os.path.join(args.out_dir, meta_name)

    h_out, w_out = S_cpu.shape
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w_out}x{h_out}",
        "-r", "30",
        "-i", f"concat:{'|'.join(os.path.join(tmp_dir, f'frame_{i:04d}.raw') for i in range(1, cfg['frames'] + 1))}",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "17",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        mp4_path,
    ]
    subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    elapsed = time.time() - t0
    meta = {
        "tier": tier,
        "gpu_name": gpu_name,
        "grid": [nx, ny],
        "precision": cfg["dtype"],
        "frames": cfg["frames"],
        "fps": 30,
        "sim_time": round(t_sim, 6),
        "total_steps": step_count,
        "wall_seconds": round(elapsed, 2),
        "nu": cfg["nu"],
        "kappa_T": cfg["kappa_T"],
        "kappa_S": cfg["kappa_S"],
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[SUCCESS] Wrote {mp4_path} and {meta_path} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
