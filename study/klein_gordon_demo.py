"""Klein-Gordon wave propagation demo with trainable mass field.

Demonstrates how a spatially-varying mass field chi(x,y) creates
frequency-dependent wave behavior in the Klein-Gordon equation:

    d²u/dt² = c² ∇²u - chi(x,y)² u

Key physics:
  - Dispersion relation: omega² = c² k² + chi²
  - Waves with omega < chi are evanescent (exponentially decay)
  - A region of high chi acts as a frequency-selective barrier
  - chi(x,y) is a trainable parameter for inverse design

This script:
  1. Propagates waves through a uniform chi field (baseline)
  2. Propagates through a chi barrier (shows evanescence)
  3. Optimizes chi to route a source signal to a target probe

Usage:
    python klein_gordon_demo.py
"""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import wavetorch
from wavetorch.kg_cell import KleinGordonCell
from wavetorch.kg_geom import WaveGeometryChiField
from wavetorch.kg_rnn import KleinGordonRNN
from wavetorch.source import WaveSource
from wavetorch.probe import WaveIntensityProbe


def propagate_and_record(model, signal, n_steps):
    """Run model and collect field snapshots."""
    x = signal.unsqueeze(0)  # Add batch dim
    fields = model(x, output_fields=True)
    return fields.squeeze(0)  # Remove batch dim


def demo_dispersion():
    """Show evanescent behavior: high chi blocks low-frequency waves."""
    print("=" * 60)
    print("Demo 1: Frequency-dependent evanescence")
    print("=" * 60)

    Nx, Ny = 100, 100
    h = 1.0
    c0 = 1.0
    dt = 0.5
    n_steps = 200
    freq = 0.05  # Low frequency source

    # --- Case A: chi=0 (standard wave equation) ---
    chi_field_a = torch.zeros(Nx, Ny)
    geom_a = WaveGeometryChiField((Nx, Ny), h, c0, chi0=0.0,
                                   chi_init=chi_field_a, abs_N=10)
    cell_a = KleinGordonCell(dt, geom_a)
    src = WaveSource(25, 50)
    model_a = KleinGordonRNN(cell_a, [src])

    # --- Case B: chi barrier in the middle ---
    chi_field_b = torch.zeros(Nx, Ny)
    chi_field_b[40:60, :] = 2.0  # High chi barrier
    geom_b = WaveGeometryChiField((Nx, Ny), h, c0, chi0=0.0,
                                   chi_init=chi_field_b, abs_N=10)
    cell_b = KleinGordonCell(dt, geom_b)
    model_b = KleinGordonRNN(cell_b, [src])

    # Generate low-frequency pulse
    t = torch.arange(n_steps, dtype=torch.float32)
    signal = torch.sin(2 * np.pi * freq * t) * torch.exp(-((t - 40) / 15) ** 2)
    signal = signal.unsqueeze(-1)

    print("  Propagating without barrier (chi=0)...")
    with torch.no_grad():
        fields_a = propagate_and_record(model_a, signal, n_steps)

    print("  Propagating with chi barrier (chi=2.0 in center)...")
    with torch.no_grad():
        fields_b = propagate_and_record(model_b, signal, n_steps)

    # Measure energy on far side of barrier
    energy_a = fields_a[:, 70:90, 40:60].pow(2).sum(dim=(-1, -2))
    energy_b = fields_b[:, 70:90, 40:60].pow(2).sum(dim=(-1, -2))

    ratio = energy_b.max() / (energy_a.max() + 1e-10)
    print(f"  Energy ratio (barrier/free): {ratio:.4f}")
    print(f"  Barrier blocks {(1-ratio)*100:.1f}% of wave energy")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    snap_idx = 120
    vmax = max(fields_a[snap_idx].abs().max().item(),
               fields_b[snap_idx].abs().max().item())

    axes[0].imshow(fields_a[snap_idx].numpy(), cmap='RdBu', vmin=-vmax, vmax=vmax)
    axes[0].set_title('No barrier (chi=0)')

    axes[1].imshow(fields_b[snap_idx].numpy(), cmap='RdBu', vmin=-vmax, vmax=vmax)
    axes[1].axhline(y=40, color='yellow', linestyle='--', alpha=0.5)
    axes[1].axhline(y=60, color='yellow', linestyle='--', alpha=0.5)
    axes[1].set_title('Chi barrier (chi=2.0)')

    axes[2].plot(energy_a.numpy(), label='Free (chi=0)')
    axes[2].plot(energy_b.numpy(), label='Barrier (chi=2)')
    axes[2].set_xlabel('Time step')
    axes[2].set_ylabel('Energy in far region')
    axes[2].legend()
    axes[2].set_title('Evanescent blocking')

    plt.tight_layout()
    plt.savefig('kg_dispersion_demo.png', dpi=150)
    print(f"  Saved: kg_dispersion_demo.png")
    print()


def demo_optimization():
    """Optimize chi field to maximize energy at a target probe."""
    print("=" * 60)
    print("Demo 2: Optimizing chi field for wave routing")
    print("=" * 60)

    Nx, Ny = 80, 80
    h = 1.0
    c0 = 1.0
    dt = 0.5
    n_steps = 150
    n_epochs = 30
    freq = 0.1

    # Design region: central band (leave edges for PML)
    design_region = torch.zeros(Nx, Ny, dtype=torch.uint8)
    design_region[20:60, 20:60] = 1

    geom = WaveGeometryChiField((Nx, Ny), h, c0, chi0=0.5,
                                 design_region=design_region,
                                 chi_init='uniform', abs_N=10)
    cell = KleinGordonCell(dt, geom)

    # Source on left, target probe on right
    src = WaveSource(15, 40)
    target_probe = WaveIntensityProbe(65, 40)
    off_probe = WaveIntensityProbe(65, 15)  # Off-target for comparison

    model = KleinGordonRNN(cell, [src], [target_probe, off_probe])

    # Generate driving signal
    t = torch.arange(n_steps, dtype=torch.float32)
    signal = torch.sin(2 * np.pi * freq * t) * torch.exp(-((t - 30) / 10) ** 2)
    signal = signal.unsqueeze(0).unsqueeze(-1)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    print(f"  Optimizing chi field ({n_epochs} epochs)...")
    losses = []

    for epoch in range(n_epochs):
        optimizer.zero_grad()

        y = model(signal)  # shape: (1, n_steps, 2)

        # Maximize energy at target, minimize at off-target
        target_energy = y[0, :, 0].pow(2).sum()
        off_energy = y[0, :, 1].pow(2).sum()
        loss = -target_energy + 0.1 * off_energy

        loss.backward()
        optimizer.step()
        model.cell.geom.constrain_to_design_region()

        losses.append(loss.item())
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{n_epochs}: loss={loss.item():.4f}, "
                  f"target_E={target_energy.item():.4f}, off_E={off_energy.item():.4f}")

    # Plot optimized chi field
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    chi_final = model.cell.geom.chi.detach().numpy()
    im = axes[0].imshow(chi_final, cmap='viridis')
    axes[0].set_title('Optimized chi field')
    axes[0].plot(40, 15, 'r*', markersize=15, label='Source')
    axes[0].plot(40, 65, 'g*', markersize=15, label='Target')
    axes[0].plot(15, 65, 'bx', markersize=10, label='Off-target')
    axes[0].legend(loc='lower left', fontsize=8)
    plt.colorbar(im, ax=axes[0])

    # Propagate and show final field
    with torch.no_grad():
        fields = model(signal, output_fields=True)
    snap = fields[0, 100].numpy()
    axes[1].imshow(snap, cmap='RdBu', vmin=-abs(snap).max(), vmax=abs(snap).max())
    axes[1].set_title('Wave field (t=100)')

    axes[2].plot(losses)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Loss')
    axes[2].set_title('Optimization convergence')

    plt.tight_layout()
    plt.savefig('kg_optimization_demo.png', dpi=150)
    print(f"  Saved: kg_optimization_demo.png")
    print()


if __name__ == '__main__':
    print()
    print("Klein-Gordon Wave Equation Demo")
    print("===============================")
    print("Equation: d²u/dt² = c² ∇²u - chi(x,y)² u")
    print("Dispersion: omega² = c² k² + chi²")
    print()

    demo_dispersion()
    demo_optimization()

    print("Done! The chi field adds frequency-dependent dispersion,")
    print("enabling frequency-selective wave routing that cannot be")
    print("achieved with wave speed variation alone.")
