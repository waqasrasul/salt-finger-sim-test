import cupy as cp
import numpy as np


class SaltFingerSolver:
    def __init__(
        self,
        Nx=1024,
        Nz=768,
        Lx=20.0 * np.pi,
        Lz=14.0 * np.pi,
        CFL_target=0.20,
        Pr=7.0,
        tau=0.01,
        Ra=80000.0,
        Rs=160000.0,
        seed=42,
    ):
        self.Nx, self.Nz = Nx, Nz
        self.Lx, self.Lz = float(Lx), float(Lz)
        self.CFL_target = float(CFL_target)
        self.Pr, self.tau = float(Pr), float(tau)
        self.Ra, self.Rs = float(Ra), float(Rs)

        self.dx = self.Lx / self.Nx
        self.dz = self.Lz / self.Nz

        z = cp.linspace(0.0, self.Lz, self.Nz, endpoint=False)

        kx = cp.fft.fftfreq(self.Nx, d=self.dx) * (2.0 * cp.pi)
        kz = cp.fft.fftfreq(self.Nz, d=self.dz) * (2.0 * cp.pi)
        self.KX, self.KZ = cp.meshgrid(kx, kz, indexing="ij")

        self.Lap = -(self.KX**2 + self.KZ**2)
        self.InvLap = cp.zeros_like(self.Lap)
        nonzero = self.Lap != 0
        self.InvLap[nonzero] = 1.0 / self.Lap[nonzero]

        kx_max = cp.max(cp.abs(kx))
        kz_max = cp.max(cp.abs(kz))
        self.DealiasMask = (cp.abs(self.KX) < (2.0 / 3.0) * kx_max) & (
            cp.abs(self.KZ) < (2.0 / 3.0) * kz_max
        )
        self.DealiasMask3D = cp.expand_dims(self.DealiasMask, axis=-1)

        self.reset(seed=seed)

    def reset(self, seed=42):
        z = cp.linspace(0.0, self.Lz, self.Nz, endpoint=False)
        interface_y = self.Lz / 2.0

        base_state = cp.zeros((self.Nx, self.Nz, 3), dtype=cp.float64)
        tanh_profile = 0.5 * cp.tanh((z - interface_y) / 0.04)
        base_state[:, :, 1] = -tanh_profile[None, :]
        base_state[:, :, 2] = tanh_profile[None, :]

        rng = cp.random.RandomState(seed)
        bg_noise = 0.003 * rng.randn(self.Nx, self.Nz)
        seed_state = cp.zeros((self.Nx, self.Nz, 3), dtype=cp.float64)
        seed_state[:, :, 1] = bg_noise
        seed_state[:, :, 2] = bg_noise

        self.state_hat = cp.fft.fft2(base_state + seed_state, axes=(0, 1))
        self.sim_time = 0.0
        self.step_count = 0

    def compute_velocities(self, zeta_hat):
        psi_hat = zeta_hat * self.InvLap
        u = cp.real(cp.fft.ifft2(-1j * self.KZ * psi_hat))
        w = cp.real(cp.fft.ifft2(1j * self.KX * psi_hat))
        return psi_hat, u, w

    def compute_jacobian(self, f, u, w):
        f_hat = cp.fft.fft2(f)
        dfdx = cp.real(cp.fft.ifft2(1j * self.KX * f_hat))
        dfdz = cp.real(cp.fft.ifft2(1j * self.KZ * f_hat))
        return u * dfdx + w * dfdz

    def get_derivatives(self, state_hat):
        zeta_hat = state_hat[:, :, 0]
        theta_hat = state_hat[:, :, 1]
        sigma_hat = state_hat[:, :, 2]

        psi_hat, u, w = self.compute_velocities(zeta_hat)
        zeta = cp.real(cp.fft.ifft2(zeta_hat))
        theta = cp.real(cp.fft.ifft2(theta_hat))
        sigma = cp.real(cp.fft.ifft2(sigma_hat))

        J_zeta = cp.fft.fft2(self.compute_jacobian(zeta, u, w))
        J_theta = cp.fft.fft2(self.compute_jacobian(theta, u, w))
        J_sigma = cp.fft.fft2(self.compute_jacobian(sigma, u, w))

        d_zeta = (
            -J_zeta
            + self.Pr * self.Lap * zeta_hat
            + self.Pr * self.Ra * 1j * self.KX * theta_hat
            + self.Pr * self.Rs * 1j * self.KX * sigma_hat
        )
        d_theta = -J_theta + self.Lap * theta_hat + 1j * self.KX * psi_hat
        d_sigma = -J_sigma + self.tau * self.Lap * sigma_hat + 1j * self.KX * psi_hat

        return cp.stack([d_zeta, d_theta, d_sigma], axis=-1) * self.DealiasMask3D

    def step_substep(self):
        _, u, w = self.compute_velocities(self.state_hat[:, :, 0])
        max_v = float(cp.max(cp.sqrt(u**2 + w**2)).get())
        if max_v > 1e-6:
            dt = min(
                0.0003,
                (self.CFL_target * self.dx) / (max_v + 1e-6),
                (self.CFL_target * self.dz) / (max_v + 1e-6),
            )
        else:
            dt = 0.0002

        k1 = self.get_derivatives(self.state_hat)
        k2 = self.get_derivatives(self.state_hat + 0.5 * dt * k1)
        k3 = self.get_derivatives(self.state_hat + 0.5 * dt * k2)
        k4 = self.get_derivatives(self.state_hat + dt * k3)

        self.state_hat += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.sim_time += dt
        self.step_count += 1
        return dt

    def advance_frame(self, substeps=30):
        for _ in range(substeps):
            self.step_substep()
        salinity_gpu = cp.real(cp.fft.ifft2(self.state_hat, axes=(0, 1)))[:, :, 2]
        return salinity_gpu.get()
