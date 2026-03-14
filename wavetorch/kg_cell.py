"""Klein-Gordon wave cell with spatially-varying mass field.

Extends the scalar wave equation with a trainable mass term chi(x,y):
    d²u/dt² = c² ∇²u - chi(x,y)² u - b du/dt

The mass field chi introduces frequency-dependent dispersion:
    omega² = c² k² + chi²

This makes chi a natural trainable parameter for inverse design of
frequency-selective wave devices (filters, multiplexers, classifiers).
"""

import numpy as np
import torch

from .operators import _laplacian
from .utils import to_tensor


def _kg_time_step(b, c, chi, y1, y2, dt, h):
    """Leapfrog time step for the Klein-Gordon equation.

    d²u/dt² = c² ∇²u - chi² u - b du/dt

    Parameters
    ----------
    b : tensor
        Damping coefficient field
    c : tensor
        Wave speed distribution
    chi : tensor
        Mass field (spatially varying)
    y1 : tensor
        Wave field at current time step
    y2 : tensor
        Wave field at previous time step
    dt : tensor
        Time step size
    h : tensor
        Spatial grid spacing
    """
    y = torch.mul(
        (dt ** -2 + b * dt ** -1).pow(-1),
        (2 / dt ** 2 * y1
         - torch.mul((dt ** -2 - b * dt ** -1), y2)
         + torch.mul(c.pow(2), _laplacian(y1, h))
         - torch.mul(chi.pow(2), y1))
    )
    return y


class KGTimeStep(torch.autograd.Function):
    """Custom autograd for Klein-Gordon time step (memory-efficient)."""

    @staticmethod
    def forward(ctx, b, c, chi, y1, y2, dt, h):
        ctx.save_for_backward(b, c, chi, y1, y2, dt, h)
        return _kg_time_step(b, c, chi, y1, y2, dt, h)

    @staticmethod
    def backward(ctx, grad_output):
        b, c, chi, y1, y2, dt, h = ctx.saved_tensors

        grad_b = grad_c = grad_chi = grad_y1 = grad_y2 = grad_dt = grad_h = None
        inv_factor = (b * dt + 1).pow(-1)

        if ctx.needs_input_grad[0]:
            grad_b = -(dt * b + 1).pow(-2) * dt * (
                c.pow(2) * dt ** 2 * _laplacian(y1, h) - chi.pow(2) * dt ** 2 * y1
                + 2 * y1 - 2 * y2
            ) * grad_output

        if ctx.needs_input_grad[1]:
            grad_c = inv_factor * (2 * c * dt ** 2 * _laplacian(y1, h)) * grad_output

        if ctx.needs_input_grad[2]:
            grad_chi = inv_factor * (-2 * chi * dt ** 2 * y1) * grad_output

        if ctx.needs_input_grad[3]:
            c2_grad = inv_factor * c.pow(2) * grad_output
            grad_y1 = (dt ** 2 * _laplacian(c2_grad, h)
                       + 2 * grad_output * inv_factor
                       - inv_factor * chi.pow(2) * dt ** 2 * grad_output)

        if ctx.needs_input_grad[4]:
            grad_y2 = (b * dt - 1) * inv_factor * grad_output

        return grad_b, grad_c, grad_chi, grad_y1, grad_y2, grad_dt, grad_h


class KleinGordonCell(torch.nn.Module):
    """Recurrent cell implementing the Klein-Gordon equation.

    d²u/dt² = c² ∇²u - chi(x,y)² u

    The mass field chi(x,y) is a trainable parameter that controls
    frequency-dependent dispersion: omega² = c² k² + chi².

    Larger chi means higher cutoff frequency -- waves below the cutoff
    are evanescent (exponentially decaying). This provides a natural
    mechanism for frequency-selective routing and filtering.

    Parameters
    ----------
    dt : float
        Temporal step size
    geometry : WaveGeometry or WaveGeometryChiField
        Domain geometry providing wave speed and optional chi field
    satdamp_b0 : float
        Saturable damping amplitude (0 = no saturable damping)
    satdamp_uth : float
        Saturable damping threshold
    """

    def __init__(self, dt, geometry, satdamp_b0=0.0, satdamp_uth=0.0):
        super().__init__()

        self.register_buffer("dt", to_tensor(dt))
        self.geom = geometry
        self.register_buffer("satdamp_b0", to_tensor(satdamp_b0))
        self.register_buffer("satdamp_uth", to_tensor(satdamp_uth))

        cmax = self.geom.cmax
        h = self.geom.h

        # CFL condition for Klein-Gordon (stricter than standard wave eq)
        chi_max = self.geom.chi.max().item() if hasattr(self.geom, 'chi') else 0.0
        dt_max = 2.0 / np.sqrt(4 * cmax ** 2 / h.item() ** 2 + chi_max ** 2)

        if dt > dt_max:
            raise ValueError(
                'CFL stability violated: dt=%f > dt_max=%f. '
                'Reduce dt or chi_max.' % (dt, dt_max))

    def parameters(self, recursive=True):
        for param in self.geom.parameters():
            yield param

    def forward(self, h1, h2, c_linear, chi):
        """Take one Klein-Gordon time step.

        Parameters
        ----------
        h1 : tensor
            Wave field at current time step
        h2 : tensor
            Wave field at previous time step
        c_linear : tensor
            Wave speed distribution
        chi : tensor
            Mass field (spatially varying)

        Returns
        -------
        tuple
            (new_field, previous_field) for recurrent state
        """
        if self.satdamp_b0 > 0:
            from .cell import saturable_damping
            b = self.geom.b + saturable_damping(h1, uth=self.satdamp_uth, b0=self.satdamp_b0)
        else:
            b = self.geom.b

        y = KGTimeStep.apply(b, c_linear, chi, h1, h2, self.dt, self.geom.h)
        return y, h1
