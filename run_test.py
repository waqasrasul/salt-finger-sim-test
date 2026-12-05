#!/usr/bin/env python3
"""
2D salt-finger (double-diffusive) convection: GPU-adaptive pseudo-spectral solver.

What this script does
---------------------
* Solves the 2-D vorticity-temperature-salinity (Boussinesq) equations on a doubly periodic box [0,1]^2
  with an integrating-factor Heun (RK2) time stepper and 2/3 de-aliasing.
* Warm, salty water sits ABOVE cold, fresh water (salt-finger configuration). The interface is at y = 0.5.
* The solver evolves the *departures* T' = T - T0(y) and S' = S - S0(y) from the smooth base profile.
  This keeps every spectral field smooth and periodic (the full T and S jump across the periodic wrap
  and would otherwise ring through the whole domain via the Gibbs phenomenon).
* Top and bottom sponge layers relax the departures to zero, so the bulk layers stay quiescent.
* Runs on CuPy (GPU) when available, otherwise on NumPy (CPU) so the same file can be checked anywhere:
      python3 run_test.py --cpu --tier T4 --grid 256 --frames 60

Outputs (in --out-dir, default assets/):  salt_finger_<TIER>.mp4  and  simulation_meta_<TIER>.json
Frames are streamed straight into ffmpeg (no raw frames are written to disk).
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import matplotlib

try:
    import cupy as cp
    HAVE_CUPY = True
except Exception:                                            # CPU fallback
    cp = None
    HAVE_CUPY = False

# Per-tier settings. nu, kappa_T, kappa_S and dt are chosen so that the finger width is resolved by
# roughly 6-10 grid points on every tier (the finger scale is set by nu and the two diffusivities).
# tau = kappa_S / kappa_T (diffusivity ratio), Pr = nu / kappa_T.
GPU_TIERS = {
    "T4":   {"n": 512,  "frames": 180, "dtype": "float32", "nu": 1.2e-4, "kappa_T": 1.2e-4, "tau": 0.1, "t_end": 8.0},
    "L4":   {"n": 1024, "frames": 300, "dtype": "float32", "nu": 6.0e-5, "kappa_T": 6.0e-5, "tau": 0.1, "t_end": 8.0},
    "G4":   {"n": 1536, "frames": 360, "dtype": "float32", "nu": 3.5e-5, "kappa_T": 3.5e-5, "tau": 0.1, "t_end": 8.0},
    "A100": {"n": 2048, "frames": 450, "dtype": "float64", "nu": 2.5e-5, "kappa_T": 2.5e-5, "tau": 0.1, "t_end": 8.0},
}


def detect_gpu_tier():
    """Identify the Colab GPU by name first, then by memory (the name of a new GPU may not contain 'G4')."""
    props = cp.cuda.runtime.getDeviceProperties(0)
    raw = props["name"].decode("utf-8") if isinstance(props["name"], bytes) else str(props["name"])
    up, mem_gb = raw.upper(), props["totalGlobalMem"] / 2**30
    if "A100" in up or "H100" in up:
        return "A100", raw
    if "L4" in up.split() or " L4" in up or up.endswith("L4"):
        return "L4", raw
    if "T4" in up:
        return "T4", raw
    if any(s in up for s in ("RTX PRO", "BLACKWELL", "G4", "6000")):
        return "G4", raw
    return ("A100" if mem_gb > 60 else "G4" if mem_gb > 30 else "L4" if mem_gb > 18 else "T4"), raw


def main():
    ap = argparse.ArgumentParser(description="GPU-adaptive 2D double-diffusive salt-finger simulation")
    ap.add_argument("--tier", choices=["AUTO", "T4", "L4", "G4", "A100"], default="AUTO")
    ap.add_argument("--frames", type=int, default=None, help="override the frame count")
    ap.add_argument("--grid", type=int, default=None, help="override the grid size (n x n)")
    ap.add_argument("--cpu", action="store_true", help="force NumPy on the CPU")
    ap.add_argument("--out-dir", default="assets")
    ap.add_argument("--t-end", type=float, default=None, help="override the simulated end time")
    ap.add_argument("--png-dir", default=None, help="also save every frame as PNG here (used to build the website frames)")
    args = ap.parse_args()

    use_gpu = HAVE_CUPY and not args.cpu
    xp = cp if use_gpu else np
    gpu_name = "CPU (NumPy)"
    detected = "T4"
    if use_gpu:
        detected, gpu_name = detect_gpu_tier()
    tier = detected if args.tier == "AUTO" else args.tier
    cfg = dict(GPU_TIERS[tier])
    if args.frames:
        cfg["frames"] = args.frames
    if args.t_end:
        cfg["t_end"] = args.t_end
    if args.grid:                       # keep the physics comparable on a coarser/finer grid
        s = args.grid / cfg["n"]
        cfg["n"] = args.grid
        cfg["nu"] /= s ** 1.5; cfg["kappa_T"] /= s ** 1.5
    n = cfg["n"]
    dtype = xp.float64 if cfg["dtype"] == "float64" else xp.float32
    D = lambda v: dtype(v)

    nu, kT = D(cfg["nu"]), D(cfg["kappa_T"])
    kS = D(cfg["kappa_T"] * cfg["tau"])
    g_alpha, g_beta = D(1.4), D(1.0)    # buoyancy weights of T (stabilising) and S (destabilising)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.png_dir:
        os.makedirs(args.png_dir, exist_ok=True)

    x = xp.linspace(0.0, 1.0, n, endpoint=False, dtype=dtype)
    X, Y = xp.meshgrid(x, x, indexing="xy")             # arrays are [y, x]
    dy = 1.0 / n

    k1d = (2.0 * np.pi * xp.fft.fftfreq(n, d=1.0 / n)).astype(dtype)
    KX, KY = xp.meshgrid(k1d, k1d, indexing="xy")
    K2 = KX ** 2 + KY ** 2
    inv_K2 = xp.where(K2 > 0, 1.0 / xp.where(K2 > 0, K2, 1.0), 0.0).astype(dtype)
    kcut = (np.pi * n) * (2.0 / 3.0)
    dealias = ((xp.abs(KX) < kcut) & (xp.abs(KY) < kcut)).astype(dtype)

    # ---- smooth base profiles T0(y), S0(y): warm/salty above y = 0.5, cold/fresh below ----
    w = D(max(0.004, 4.0 * dy))                          # interface thickness, resolved by >= 4 grid points
    def base(Yv):
        return D(0.5) * (D(1.0) + xp.tanh((Yv - D(0.5)) / w))
    B = base(Y)
    dB = (D(0.5) / w) / xp.cosh((Y - D(0.5)) / w) ** 2                 # dT0/dy
    d2B = -(D(1.0) / w) * dB * xp.tanh((Y - D(0.5)) / w)               # d2T0/dy2

    # ---- initial departures: multi-mode noise confined to the interface ----
    rng = np.random.default_rng(42)
    env = xp.exp(-((Y - D(0.5)) / D(2.5 * float(w))) ** 2)
    pert = xp.zeros_like(X)
    for m in range(max(8, n // 24), max(24, n // 7)):
        pert = pert + D(rng.uniform(0.5, 1.0)) * xp.sin(D(2.0 * np.pi * m) * X + D(rng.uniform(0, 2 * np.pi)))
    pert = D(0.02) * pert / xp.max(xp.abs(pert)) * env
    Tp = pert.astype(dtype)
    Sp = (D(1.15) * pert).astype(dtype)

    # ---- sponge: relaxes departures to zero near y = 0 and y = 1 (these are the far, quiescent layers) ----
    sp_w = D(0.06)
    sponge = (D(30.0) * (xp.exp(-(Y / sp_w) ** 2) + xp.exp(-((D(1.0) - Y) / sp_w) ** 2))).astype(dtype)

    # integrating factors (exact diffusion) are rebuilt whenever the adaptive time step changes
    def factors(dt_):
        return xp.exp(-nu * K2 * dt_), xp.exp(-kT * K2 * dt_), xp.exp(-kS * K2 * dt_)
    N_buoy = float(np.sqrt(1.4 * float(dB.max())))      # peak buoyancy frequency of the interface
    kfrac = xp.sqrt(K2) / (np.pi * n * np.sqrt(2.0))
    filt = xp.exp(-36.0 * kfrac ** 18).astype(dtype)

    ifft = lambda a: xp.fft.ifft2(a).real
    fft = xp.fft.fft2

    def rhs(oh, Th, Sh):
        ps = oh * inv_K2
        u, v = ifft(1j * KY * ps), ifft(-1j * KX * ps)
        om = ifft(oh)
        T_, S_ = ifft(Th), ifft(Sh)
        buoy = g_alpha * ifft(1j * KX * Th) - g_beta * ifft(1j * KX * Sh)       # d/dx of (g a T' - g b S')
        r_om = -(u * ifft(1j * KX * oh) + v * ifft(1j * KY * oh)) + buoy - sponge * om
        r_T = -(u * ifft(1j * KX * Th) + v * ifft(1j * KY * Th)) - v * dB + kT * d2B - sponge * T_
        r_S = -(u * ifft(1j * KX * Sh) + v * ifft(1j * KY * Sh)) - v * dB + kS * d2B - sponge * S_
        return fft(r_om) * dealias, fft(r_T) * dealias, fft(r_S) * dealias

    oh = fft(xp.zeros_like(X)); Th = fft(Tp) * dealias; Sh = fft(Sp) * dealias

    import matplotlib.cm  # noqa: F401
    cmap = matplotlib.colormaps["RdYlBu_r"]
    out = min(1080, n)
    stride = max(1, n // out)
    mp4 = os.path.join(args.out_dir, f"salt_finger_{tier}.mp4")
    meta_path = os.path.join(args.out_dir, f"simulation_meta_{tier}.json")
    size = len(range(0, n, stride))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size}x{size}",
                           "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4], stdin=subprocess.PIPE)

    print(f"=== SALT FINGERS | TIER={tier} ({gpu_name}) | GRID={n}x{n} | {cfg['dtype']} | FRAMES={cfg['frames']} ===", flush=True)
    keep = {"S": [], "T": [], "W": []}
    diag = []                                   # per-frame growth diagnostics, written to the metadata file
    t_frame = cfg["t_end"] / max(1, cfg["frames"] - 1)       # simulated time between frames
    t_sim, steps, t0 = 0.0, 0, time.time()
    for fi in range(1, cfg["frames"] + 1):
        f0 = time.time()
        if fi > 1:
            # adaptive step: advective CFL (0.4) and buoyancy-frequency limit; the sim time per frame is fixed
            ps = oh * inv_K2
            vm = max(float(xp.max(xp.abs(ifft(KY * 1j * ps)))), float(xp.max(xp.abs(ifft(-1j * KX * ps)))), 1e-6)
            dt_max = min(0.4 * dy / vm, 0.5 / N_buoy, 0.02)
            nsub = int(np.ceil(t_frame / dt_max))
            dt = D(t_frame / nsub)
            eN, eT, eS = factors(dt)
            for _ in range(nsub):
                k1o, k1T, k1S = rhs(oh, Th, Sh)
                o1, T1, S1 = (oh + dt * k1o) * eN, (Th + dt * k1T) * eT, (Sh + dt * k1S) * eS
                k2o, k2T, k2S = rhs(o1, T1, S1)
                h = D(0.5) * dt
                oh = (oh * eN + h * (k1o * eN + k2o)) * filt
                Th = (Th * eT + h * (k1T * eT + k2T)) * filt
                Sh = (Sh * eS + h * (k1S * eS + k2S)) * filt
                t_sim += float(dt); steps += 1
        # display the TOTAL salinity S0 + S' (so the interface and the plumes are both visible)
        Sfull = xp.clip(B + ifft(Sh), 0.0, 1.0)[::stride, ::stride]
        a = Sfull.get() if use_gpu else Sfull
        a = a[::-1, :]                                                 # y up
        rgb = (cmap(a)[:, :, :3] * 255).astype(np.uint8)
        ff.stdin.write(np.ascontiguousarray(rgb).tobytes())
        if args.png_dir:                       # keep S, T and vorticity so every view comes from the same run
            g = (lambda z: z.get()) if use_gpu else (lambda z: z)
            keep["S"].append(a.astype(np.float32))
            keep["T"].append(g(xp.clip(B + ifft(Th), 0.0, 1.0))[::stride, ::stride][::-1, :].astype(np.float32))
            keep["W"].append(g(ifft(oh))[::stride, ::stride][::-1, :].astype(np.float32))
        # growth diagnostics every frame: mixing-layer thickness h (rows where the horizontal-mean salinity is
        # between 0.05 and 0.95, as a fraction of the box) and the peak velocity
        ps = oh * inv_K2
        vmax = float(xp.maximum(xp.max(xp.abs(ifft(-1j * KX * ps))), xp.max(xp.abs(ifft(1j * KY * ps)))))
        prof = np.asarray((xp.mean(Sfull, axis=1)).get() if use_gpu else xp.mean(Sfull, axis=1))
        rows = np.where((prof > 0.05) & (prof < 0.95))[0]
        h_mix = float((rows.max() - rows.min() + 1) / len(prof)) if len(rows) else 0.0
        diag.append({"frame": fi, "t": round(t_sim, 5), "mixing_layer_h": round(h_mix, 5), "max_abs_v": round(vmax, 5)})
        if fi == 1 or fi % 10 == 0 or fi == cfg["frames"]:
            print(f"[PROGRESS] [{tier}] frame {fi}/{cfg['frames']}  {time.time() - f0:.2f}s  steps={steps} t={t_sim:.4f}  max|v|={vmax:.3e}  h={h_mix:.3f}", flush=True)
    ff.stdin.close(); ff.wait()

    if args.png_dir:
        from PIL import Image
        wmax = float(np.percentile(np.abs(np.stack(keep["W"][-20:])), 99.7))
        maps = {"S": ("RdYlBu_r", 0.0, 1.0), "T": ("RdYlBu_r", 0.0, 1.0), "W": ("RdBu_r", -wmax, wmax)}
        for fld, (cm_name, lo, hi) in maps.items():
            cm_ = matplotlib.colormaps[cm_name]
            for i, arr in enumerate(keep[fld]):
                img = (cm_(np.clip((arr - lo) / (hi - lo), 0, 1))[:, :, :3] * 255).astype(np.uint8)
                Image.fromarray(img).save(os.path.join(args.png_dir, f"{fld}_{i + 1:04d}.png"))
    elapsed = time.time() - t0
    meta = {"tier": tier, "gpu_name": gpu_name, "grid": [n, n], "precision": cfg["dtype"], "frames": cfg["frames"], "fps": 30, "t_end": cfg["t_end"],
            "sim_time": round(t_sim, 6), "total_steps": steps, "wall_seconds": round(elapsed, 2),
            "nu": cfg["nu"], "kappa_T": cfg["kappa_T"], "kappa_S": float(kS), "tau": cfg["tau"], "colormap": "RdYlBu_r (total salinity)"}
    # growth rate dh/dt by central differences over +-4 frames (units: box lengths per unit time)
    for i, d_ in enumerate(diag):
        a_, b_ = max(0, i - 4), min(len(diag) - 1, i + 4)
        d_["growth_rate_dh_dt"] = round((diag[b_]["mixing_layer_h"] - diag[a_]["mixing_layer_h"]) / max(1e-9, diag[b_]["t"] - diag[a_]["t"]), 5)
    meta["diagnostics"] = diag
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[SUCCESS] Wrote {mp4} and {meta_path} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
