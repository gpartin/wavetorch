"""Geometry with trainable spatially-varying mass field chi(x,y).

Parameterizes a Klein-Gordon medium where the mass field acts as a
trainable design parameter. Large chi(x,y) creates evanescent regions
(wave barriers), low chi allows free propagation.

Dispersion relation: omega² = c² k² + chi(x,y)²
  - chi = 0: standard wave equation (no dispersion)
  - chi > 0: frequency-dependent propagation, cutoff at omega = chi

This provides a richer design space than wave speed alone: both
spatial routing (via chi barriers) and frequency selectivity
(via the mass-dependent cutoff) can be optimized jointly.
"""

from copy import deepcopy
from typing import Tuple

import numpy as np
import torch

from .geom import WaveGeometry
from .utils import to_tensor


class WaveGeometryChiField(WaveGeometry):
    """Geometry with trainable mass field chi(x,y) for Klein-Gordon dynamics.

    Parameters
    ----------
    domain_shape : tuple
        (Nx, Ny) grid dimensions
    h : float
        Grid spacing
    c0 : float
        Background wave speed
    chi0 : float
        Background mass value (default: 1.0)
    design_region : tensor, optional
        Binary mask for trainable region (1 = trainable, 0 = fixed)
    chi_init : str or tensor
        Initialization: 'uniform' (chi0 everywhere), 'rand', or a tensor
    abs_N : int
        PML absorbing layer width (default: 20)
    abs_sig : float
        PML damping strength (default: 11)
    abs_p : float
        PML polynomial order (default: 4.0)
    """

    def __init__(self, domain_shape: Tuple, h: float, c0: float,
                 chi0: float = 1.0,
                 design_region=None, chi_init='uniform',
                 abs_N: int = 20, abs_sig: float = 11, abs_p: float = 4.0):

        # c1 = c0 since wave speed is uniform; chi field handles dispersion
        super().__init__(domain_shape, h, c0, c0, abs_N, abs_sig, abs_p)

        self.register_buffer("chi0", to_tensor(chi0))
        self._init_design_region(design_region, domain_shape)
        self._init_chi(chi_init, domain_shape, chi0)
        self.constrain_to_design_region()

    def state_reconstruction_args(self):
        my_args = {
            "chi0": self.chi0.item(),
            "design_region": deepcopy(self.design_region),
            "chi_init": deepcopy(self.chi.detach()),
        }
        return {**super().state_reconstruction_args(), **my_args}

    def __repr__(self):
        n_dof = self.design_region.sum().item() if self.design_region is not None else np.prod(self.domain_shape)
        return "WaveGeometryChiField shape={}, chi0={}, {} DOFs".format(
            self.domain_shape, self.chi0.item(), int(n_dof))

    def _init_design_region(self, design_region, domain_shape):
        if design_region is not None:
            assert design_region.shape == domain_shape
            if isinstance(design_region, np.ndarray):
                design_region = torch.from_numpy(design_region).to(torch.uint8)
        else:
            design_region = torch.ones(domain_shape, dtype=torch.uint8)
        self.register_buffer("design_region", design_region)

    def _init_chi(self, chi_init, domain_shape, chi0):
        if isinstance(chi_init, (torch.Tensor, np.ndarray)):
            if isinstance(chi_init, np.ndarray):
                chi_init = torch.from_numpy(chi_init).float()
            assert chi_init.shape == domain_shape
            self.chi = torch.nn.Parameter(chi_init)
        elif isinstance(chi_init, str):
            if chi_init == 'uniform':
                self.chi = torch.nn.Parameter(torch.ones(domain_shape) * chi0)
            elif chi_init == 'rand':
                self.chi = torch.nn.Parameter(torch.rand(domain_shape) * chi0 * 2)
            elif chi_init == 'zero':
                self.chi = torch.nn.Parameter(torch.zeros(domain_shape))
            else:
                raise ValueError("Invalid chi_init: '%s'" % chi_init)
        else:
            raise ValueError("chi_init must be str or tensor")

    def constrain_to_design_region(self):
        """Fix chi outside design region to chi0."""
        with torch.no_grad():
            self.chi[self.design_region == 0] = self.chi0.item()
            # Enforce non-negative mass (evanescent = physical)
            self.chi.clamp_(min=0.0)

    @property
    def c(self):
        """Uniform wave speed (dispersion handled by chi field)."""
        return self.c0 * torch.ones(self.domain_shape)

    @property
    def mass(self):
        """The chi field (alias for clarity)."""
        return self.chi
