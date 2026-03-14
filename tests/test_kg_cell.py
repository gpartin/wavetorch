"""Tests for KleinGordonCell (wavetorch custom autograd).

Since wavetorch's __init__ imports modules with compiled dependencies
(skimage), we extract and test the KG physics directly.
"""

import numpy as np
import pytest
import torch


def _laplacian(y, h):
    """Approximate 2D Laplacian via central differences (from wavetorch.operators)."""
    lap = torch.zeros_like(y)
    lap[..., 1:-1, :] += (y[..., 2:, :] + y[..., :-2, :] - 2 * y[..., 1:-1, :]) / h**2
    lap[..., :, 1:-1] += (y[..., :, 2:] + y[..., :, :-2] - 2 * y[..., :, 1:-1]) / h**2
    return lap


def _kg_time_step(b, c, chi, y1, y2, dt, h):
    """Leapfrog step matching wavetorch/kg_cell.py exactly."""
    y = torch.mul(
        (dt ** -2 + b * dt ** -1).pow(-1),
        (2 / dt ** 2 * y1
         - torch.mul((dt ** -2 - b * dt ** -1), y2)
         + torch.mul(c.pow(2), _laplacian(y1, h))
         - torch.mul(chi.pow(2), y1))
    )
    return y


class TestKGTimeStep:
    """Test the raw leapfrog update function."""

    def test_output_shape(self):
        N = 32
        y1 = torch.randn(1, 1, N, N)
        y2 = torch.randn(1, 1, N, N)
        b = torch.zeros(N, N)
        c = torch.ones(N, N) * 0.5
        chi = torch.ones(N, N) * 0.3
        dt = torch.tensor(0.5)
        h = torch.tensor(1.0)
        y3 = _kg_time_step(b, c, chi, y1, y2, dt, h)
        assert y3.shape == y1.shape

    def test_leapfrog_no_damping_no_speed_no_chi(self):
        """With b=0, c=0, chi=0: y3 = 2*y1 - y2."""
        N = 8
        y1 = torch.randn(1, 1, N, N)
        y2 = torch.randn(1, 1, N, N)
        b = torch.zeros(N, N)
        c = torch.zeros(N, N)
        chi = torch.zeros(N, N)
        dt = torch.tensor(0.1)
        h = torch.tensor(1.0)
        y3 = _kg_time_step(b, c, chi, y1, y2, dt, h)
        expected = 2 * y1 - y2
        assert torch.allclose(y3, expected, atol=1e-6)

    def test_oscillation_with_chi(self):
        """Uniform field with chi>0 should oscillate (no spatial coupling)."""
        N = 8
        y1 = torch.ones(1, 1, N, N) * 1.0
        y2 = torch.ones(1, 1, N, N) * 1.0
        b = torch.zeros(N, N)
        c = torch.zeros(N, N)  # no spatial coupling
        chi = torch.ones(N, N) * 0.5
        dt = torch.tensor(0.5)
        h = torch.tensor(1.0)

        values = [y1[0, 0, 0, 0].item()]
        for _ in range(200):
            y3 = _kg_time_step(b, c, chi, y1, y2, dt, h)
            y2 = y1
            y1 = y3
            values.append(y3[0, 0, 0, 0].item())
        values = np.array(values)

        sign_changes = np.sum(np.diff(np.sign(values)) != 0)
        assert sign_changes > 5, f"Expected oscillation, got {sign_changes} sign changes"

    def test_chi_mass_term(self):
        """chi term should decelerate the field proportional to chi^2 * y."""
        N = 8
        y1 = torch.ones(1, 1, N, N)
        y2 = torch.ones(1, 1, N, N)
        b = torch.zeros(N, N)
        c = torch.zeros(N, N)  # no Laplacian
        h = torch.tensor(1.0)
        dt = torch.tensor(0.1)

        # Small chi
        chi_small = torch.ones(N, N) * 0.1
        y3_small = _kg_time_step(b, c, chi_small, y1, y2, dt, h)

        # Large chi
        chi_large = torch.ones(N, N) * 2.0
        y3_large = _kg_time_step(b, c, chi_large, y1, y2, dt, h)

        # Larger chi should produce stronger restoring force (more deviation from y1)
        diff_small = (y3_small - y1).abs().mean()
        diff_large = (y3_large - y1).abs().mean()
        assert diff_large > diff_small, "Larger chi should produce stronger restoring force"

    def test_gradient_through_chi(self):
        """Gradients should flow through chi for optimization."""
        N = 8
        chi = torch.nn.Parameter(torch.ones(N, N) * 0.3)
        b = torch.zeros(N, N)
        c = torch.ones(N, N) * 0.5
        dt = torch.tensor(0.3)
        h = torch.tensor(1.0)

        y1 = torch.randn(1, 1, N, N)
        y2 = torch.randn(1, 1, N, N)

        for _ in range(5):
            y3 = _kg_time_step(b, c, chi, y1, y2, dt, h)
            y2 = y1
            y1 = y3

        loss = y3.pow(2).mean()
        loss.backward()
        assert chi.grad is not None, "No gradient on chi!"
        assert chi.grad.abs().sum() > 0, "Zero gradient on chi"

    def test_damping_reduces_energy(self):
        """Nonzero b (damping) should reduce total energy over time."""
        N = 16
        b_zero = torch.zeros(N, N)
        b_damp = torch.ones(N, N) * 0.5
        c = torch.zeros(N, N)  # no spatial coupling for simplicity
        chi = torch.ones(N, N) * 0.5
        dt = torch.tensor(0.3)
        h = torch.tensor(1.0)

        # Same initial conditions
        y1_0 = torch.randn(1, 1, N, N)
        y2_0 = torch.randn(1, 1, N, N)
        y1_d, y2_d = y1_0.clone(), y2_0.clone()
        y1_u, y2_u = y1_0.clone(), y2_0.clone()

        for _ in range(200):
            y3_d = _kg_time_step(b_damp, c, chi, y1_d, y2_d, dt, h)
            y2_d, y1_d = y1_d, y3_d
            y3_u = _kg_time_step(b_zero, c, chi, y1_u, y2_u, dt, h)
            y2_u, y1_u = y1_u, y3_u

        energy_damped = y1_d.pow(2).sum().item()
        energy_undamped = y1_u.pow(2).sum().item()
        assert energy_damped < energy_undamped, \
            f"Damped ({energy_damped:.4f}) should have less energy than undamped ({energy_undamped:.4f})"


class TestWavetorchBenchmark:
    """Benchmark: KG cell spectral properties."""

    def test_frequency_dependent_response(self):
        """Different chi values should create different frequency responses."""
        N = 16
        dt = torch.tensor(0.3)
        h = torch.tensor(1.0)
        b = torch.zeros(N, N)
        c = torch.zeros(N, N)  # no spatial coupling

        results = {}
        for chi_val in [0.3, 0.8, 1.5]:
            chi = torch.ones(N, N) * chi_val
            y1 = torch.ones(1, 1, N, N)
            y2 = torch.ones(1, 1, N, N) * 0.99

            trace = []
            for _ in range(500):
                y3 = _kg_time_step(b, c, chi, y1, y2, dt, h)
                y2 = y1
                y1 = y3
                trace.append(y3[0, 0, 0, 0].item())

            spectrum = np.abs(np.fft.rfft(trace))
            freqs = np.fft.rfftfreq(len(trace), d=dt.item())
            peak_freq = freqs[np.argmax(spectrum[1:]) + 1]
            results[chi_val] = peak_freq

        print(f"\n--- Wavetorch Frequency Response ---")
        for chi_val, freq in sorted(results.items()):
            print(f"  chi={chi_val:.1f}: dominant freq = {freq:.4f}")

        # Higher chi should produce higher oscillation frequency
        assert results[0.8] > results[0.3], "Higher chi should give higher freq"
        assert results[1.5] > results[0.8], "Higher chi should give higher freq"
