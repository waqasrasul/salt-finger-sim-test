# Comprehensive Review & Collaboration Brief for Claude (`waqasrasul/fluid-research` & `waqasrasul/salt-finger-sim-test`)

## 1. Context, Ownership & Core Principles

* **GitHub Account:** `waqasrasul` (`https://github.com/waqasrasul`)
* **Testbed Repository:** `https://github.com/waqasrasul/salt-finger-sim-test`
* **Production Target Repository & Live Site:** `https://github.com/waqasrasul/fluid-research` (`https://waqasrasul.github.io/fluid-research/`)
* **Automatic Visibility Note:** Unless GitHub repositories or integrations are connected in Claude's environment, Claude cannot automatically browse `https://github.com/waqasrasul` or inspect `waqasrasul/fluid-research` from a ZIP upload alone. This archive supplies the context directly.
* **Code-to-Output Parity & Clear Structure for Any AI Model:** Ensure the scripts, metadata, and web/app outputs match cleanly so that what renders in the HTML/web interface (`waqasrasul.github.io/fluid-research/`) actually reflects the underlying code, and structure files/comments/documentation clearly enough that both human reviewers and any AI model can read and understand the system accurately.
* **Room to Think & Resolve Trade-Offs:** Treat the observations and goals in this brief as direction rather than rigid or mutually exclusive constraints. Where requirements tension or trade off (such as resolution vs. runtime/memory or sub-panel density vs. interactive exploration), use your best judgment, state the trade-offs clearly, and deliver the cleanest practical solution rather than forcing an awkward or contradictory implementation.
* **Priority & Later Agenda:** Address the items in this brief first. Other items that were previously on the agenda remain on the agenda, **but are deferred to a later date**.
* **Complete Files for GitHub:** Always return **complete, self-contained files** (never partial patches or truncated snippets) ready to push directly to GitHub before session timeouts.

---

## 2. Multi-GPU Salt-Finger Solver & Benchmark Suite (`waqasrasul/salt-finger-sim-test` -> `waqasrasul/fluid-research`)

* **Migration Goal:** Develop and benchmark a higher-fidelity 2D double-diffusive salt-finger solver in `waqasrasul/salt-finger-sim-test` to **replace all existing salt-finger simulations in `waqasrasul/fluid-research`** (such as the earlier pseudo-spectral, hyperviscosity, profile, and `Ra = 1.2e5` / `Ra = 8e4` salt-finger modules).
* **Physical & Visual Fidelity:** Inspired by high-resolution double-diffusive convection (*Particles above salt 4096^2* / HySoP):
  * Clean, quiescent upper and lower bulk layers rather than global noise or spurious wall blobs.
  * Interface-localized nucleation along $y = 0.5$ via a localized perturbation envelope evolving into mushroom/vortex plume structures.
  * Top and bottom sponge damping layers to prevent vertical wrap-around/boundary leakage.
* **Colab GPU Tiers (`run_test.py`):**
  * **T4:** $512 \times 512$, `float32`, 180 frames (`assets/salt_finger_T4.mp4`, `assets/simulation_meta_T4.json`)
  * **L4:** $1024 \times 1024$, `float32`, 300 frames (`assets/salt_finger_L4.mp4`, `assets/simulation_meta_L4.json`)
  * **G4:** $1536 \times 1536$, `float32`, 360 frames (`assets/salt_finger_G4.mp4`, `assets/simulation_meta_G4.json`)
  * **A100:** $2048 \times 2048$, `float64`, 450 frames (`assets/salt_finger_A100.mp4`, `assets/simulation_meta_A100.json`)
* **Colab & OCI Workflow (`run_all_gpus.sh`):** Orchestrated from a disk-constrained OCI Ubuntu instance (`instance-20261019-0209`) using `google-colab-cli` with session-allocation retry/backoff for transient `503` errors and allocation limits, Google Drive archival (`/content/drive/MyDrive/salt_finger_test/`), `git add -f` pushes to GitHub, immediate local `rm -f` cleanup on OCI, and `colab stop` cleanup after each run.

---

## 3. Observations & Refinement Directions Across `waqasrasul.github.io/fluid-research/` (All Screen Recordings)

Across the four screen recordings of `waqasrasul.github.io/fluid-research/`—covering:
* **Wave Attractors & Parabolic / Trapezoidal Channel Modules:** Parabolic Basin Internal Wave Attractor Suite (`render_parabola_suite.py`), Parabolic Channel Limit Cycle (`wave_attractor_figure10_monochrome.py` / `limit_cycle_professional.py`), Parameter Space Bifurcation & Fractal Scan (`tau in [0.50, 1.00]`, `0.6725`), Convergence Landscape & 6-Window Arnold-Tongue Coupled Reveal (`wave_attractor_coupled_reveal.py`), 8-Panel Multi-Grid Convergence (`wave_attractor_glitch_fixing.py`), Lyapunov Exponent 3-Tier Reveal (`wave_attractor_figure11_reveal.py`), Benchmark Model (`Maas & Lam, 1995, Fig. 15`), and Rijssen-Gouda 4-Panel Hydrodynamic Suite (`Psi`, `|u|^2`, `phi`, `omega`),
* **Dispersive & 3D/1D Pebble Wave Modules:** Symmetric Deep-Water Wave Dispersion (`wave_dispersion.py`), Single vs. Two-Pebble 3D/1D Wave Interaction (`wave_3d_pebble_interaction.py`), and 4-Scenario Unified 3D/1D Dispersive Wave Matrix (`wave_3d_scenario_matrix.py` + baseline/phase panels), and
* **Salt-Finger, Accretion & Quantum / Utility Modules:** Salt-finger modules (`Module 10`, `Module 33`, `Module 36`, `Module 39`), Accretion Haze (`black_hole_dot_plot.py`), Shor's Algorithm (`shors_algorithm_evolution.py`), and Speech Recognition (`diarize_ts.py`)—

focus on:
1. **Cleaner Plots & Less Clutter:** Keep plots focused on the fluid/wave/data visualization, relevant axis labels, and color bars (e.g., stream function $\Psi$), reducing extraneous titles, overlapping labels, or noisy/crowded status readouts inside or below figures.
2. **Higher Resolution & Crisp Legibility:** Improve render resolution, typography, spacing, and legends so fine structures, ray webs, Lyapunov curves, and multi-panel plots remain crisp and readable.
3. **Ray Families, Boundaries & Multi-Panel Clarity:** Ensure characteristic ray families and channel boundaries render cleanly without distracting gridlines or wrap-around artifacts, and avoid overly cramped multi-panel grids where labels collide—using cleaner views or interactive controls (such as sliders/selectors for parameters like steepness $d$, depth $\tau$, starting position $X_0$, or field/scenario selection) where helpful.
4. **Code-to-Output Consistency:** Ensure the scripts and assets match what is presented in the web/app interface and can be migrated cleanly into `waqasrasul/fluid-research` to replace the legacy salt-finger simulations.
