# Salt-Finger Double-Diffusive Convection Benchmark Suite (`waqasrasul/salt-finger-sim-test`)

## 1. Repository Purpose & Alignment with `waqasrasul/fluid-research`

* **GitHub Account:** `waqasrasul` (`https://github.com/waqasrasul`)
* **Benchmark & Solver Testbed:** `https://github.com/waqasrasul/salt-finger-sim-test`
* **Target Production Repository & Web Showcase:** `https://github.com/waqasrasul/fluid-research` (`https://waqasrasul.github.io/fluid-research/`)

This repository is the GPU development and benchmarking testbed created to **replace all existing salt-finger simulations in `waqasrasul/fluid-research`** (such as the earlier pseudo-spectral, hyperviscosity, profile, and `Ra = 1.2e5` / `Ra = 8e4` salt-finger modules) and to ensure our code, documentation, and rendered web outputs stay cleanly aligned so both human reviewers and AI models can inspect what has been built without ambiguity.

### Physical & Visual Goals
Modeled on high-resolution 2D double-diffusive convection (such as *Particles above salt 4096^2* using HySoP):
* **Clean Bulk Reservoirs:** Upper and lower fluid layers remain coherent and quiescent rather than breaking into premature global striations or boundary-wall blobs.
* **Interface-Localized Nucleation:** Perturbations are concentrated around the sharp interface (`y = 0.5`) so fine fingers nucleate cleanly and evolve into secondary vortex/mushroom structures over time.
* **Boundary Damping:** Top and bottom sponge damping layers suppress vertical wrap-around and wall artifacts.

---

## 2. GPU Tier Scaling Across Google Colab

`run_test.py` supports `--tier {AUTO,T4,L4,G4,A100}` and scales grid resolution, floating-point precision, diffusivity/viscosity, time step, and frame count (at 30 fps) across Google Colab's selectable GPUs:

| Tier | Grid ($N_x \times N_y$) | Precision | Frames (30 fps) | Video Artifact | Metadata Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T4** | $512 \times 512$ | `float32` | 180 | `assets/salt_finger_T4.mp4` | `assets/simulation_meta_T4.json` |
| **L4** | $1024 \times 1024$ | `float32` | 300 | `assets/salt_finger_L4.mp4` | `assets/simulation_meta_L4.json` |
| **G4** | $1536 \times 1536$ | `float32` | 360 | `assets/salt_finger_G4.mp4` | `assets/simulation_meta_G4.json` |
| **A100** | $2048 \times 2048$ | `float64` | 450 | `assets/salt_finger_A100.mp4` | `assets/simulation_meta_A100.json` |

---

## 3. Infrastructure, Colab Limits & OCI Storage Hygiene

* **OCI Control Instance (`instance-20261019-0209`):** Commands are driven from a disk-constrained Ubuntu instance; large simulation artifacts are not kept permanently on OCI.
* **Colab CLI & Session Limits:** GPU sessions are created and managed via `google-colab-cli` (`colab --auth adc ...`). Colab enforces session limits and can return transient `503 Service Unavailable` or allocation refusal errors (`TooManyAssignmentsError` / precondition failures). `run_all_gpus.sh` retries session allocation with backoff, mounts Google Drive (`drivemount`), runs `run_test.py --tier <TIER>`, copies outputs to `/content/drive/MyDrive/salt_finger_test/`, downloads artifacts to OCI, force-pushes to GitHub (`git add -f`), removes local copies on OCI (`rm -f`), and stops each session (`colab stop`) when finished.

---

## 4. Files in This Archive

* `run_test.py`: GPU-adaptive 2D double-diffusive pseudospectral/RK2 solver, `ffmpeg` MP4 encoder, and benchmark JSON metadata generator.
* `run_all_gpus.sh`: Automated multi-GPU Colab runner across `L4`, `G4`, `A100`, and `T4` with retry logic, Google Drive backup, GitHub push, and OCI disk cleanup.
* `CLAUDE_BRIEF.md`: Combined review brief covering `waqasrasul/salt-finger-sim-test` and UI/figure/layout observations across `waqasrasul.github.io/fluid-research/` from the screen recordings.
* `README.md`: Repository overview, GPU benchmark table, Colab/OCI operational workflow, and `fluid-research` migration context.
* `.gitignore`: Ignores temporary raw frame folders and unforced assets while preserving intentional `git add -f` commits.

---

## 5. Review notes (what changed in this revision, and what was verified)

**Solver (`run_test.py`)**
* **Departure form.** The solver now evolves T' = T - T0(y) and S' = S - S0(y) instead of the full fields. The full fields jump between y = 1 and y = 0 across the periodic wrap, which rings through the whole box (Gibbs phenomenon) in a spectral code; the departures are smooth and periodic. The advection of the base state (-v dT0/dy) and its diffusion (kappa T0'') are added analytically, and the plotted field is S0 + S'.
* **Adaptive time step.** The old fixed dt (1.5e-4 ... 4e-5) was 50-100x smaller than the stability limit, so 180-450 frames covered only t < 1 and nothing visible had grown. dt is now chosen per frame from the advective CFL (0.4 dx / max|v|) and the interface buoyancy frequency; the simulated time per frame is fixed (`t_end` / frames), so every tier shows the same physical evolution at different resolution.
* **Resolved interface.** Interface thickness is max(0.004, 4 dx), so the tanh profile is always resolved by at least four grid points (it was about two at 512^2).
* **Diffusivities.** kappa_S = tau kappa_T with tau = 0.1 (explicit in the metadata); nu and kappa_T scale as n^-1.5 so the finger width stays resolved when `--grid` changes.
* **Colormap bug.** `matplotlib.cm.get_cmap` was removed in Matplotlib 3.9, which is what current Colab images ship; it now uses `matplotlib.colormaps[...]`.
* **GPU tier detection.** Detection now falls back to GPU memory, so a card whose name does not contain "G4" (for example an RTX PRO 6000) is not silently treated as a T4.
* **No raw frames on disk.** Frames are streamed straight into ffmpeg (the old version wrote about 1.5 GB of raw frames for the A100 tier before encoding), which suits the disk-constrained OCI/Colab setup.
* **CPU fallback.** Without CuPy (or with `--cpu`) the same file runs on NumPy, so it can be checked anywhere: `python3 run_test.py --cpu --tier T4 --grid 256 --frames 60`.

**Runner (`run_all_gpus.sh`)**
* clones the results repo if it is missing, `git pull --rebase` before pushing, and does not abort when a commit has nothing new;
* exponential back-off for 503 / quota errors (15 s doubling to 120 s);
* a failing tier no longer stops the others: the local files and the Colab session are always cleaned up, failures are listed at the end and reflected in the exit code;
* `./run_all_gpus.sh L4 A100` runs chosen tiers only;
* tries `cupy-cuda12x` and then `cupy-cuda13x`.

**What was verified, and what was not**
* Verified on a CPU (NumPy path): 256^2 (t = 8), 512^2 and 768^2 (t = 14, 120 frames each). All three give quiescent upper and lower layers, interface-localised nucleation, then mushroom plumes that roll up and cascade; max |v| stays bounded (about 0.2). 768^2 took about 18 minutes on two CPU cores. A 512^2 preview is in `assets/preview_cpu_512.mp4`.
* **Not verified:** the CuPy/GPU path, the Colab/OCI orchestration (`colab` CLI syntax, Drive mount, git push) and the L4, G4 and A100 resolutions were not run, because there was no GPU or Colab access. The array code is backend-agnostic (`xp`), but please run `python3 run_test.py --tier T4 --frames 20` on Colab first as a smoke test.
* The website module "Double-Diffusive Salt Fingers" in `waqasrasul/fluid-research` is rendered from this exact script (768^2 CPU run, salinity, temperature and vorticity views), which replaces the earlier salt-finger modules (v1, profile panels, V5 and v26).
