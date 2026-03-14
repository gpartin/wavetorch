"""Klein-Gordon RNN wrapper: time-steps KleinGordonCell with chi field."""

import torch


class KleinGordonRNN(torch.nn.Module):
    """Model wrapper that time-steps a KleinGordonCell with source injection.

    Identical to WaveRNN but passes the chi field (mass) to the cell
    instead of rho (density). Compatible with WaveSource and WaveProbe.

    Parameters
    ----------
    cell : KleinGordonCell
        The Klein-Gordon time-stepping cell
    sources : list of WaveSource
        Wave injection points
    probes : list of WaveProbe
        Wave measurement points
    """

    def __init__(self, cell, sources, probes=None):
        super().__init__()

        self.cell = cell

        if probes is None:
            probes = []

        if isinstance(sources, list):
            self.sources = torch.nn.ModuleList(sources)
        else:
            self.sources = torch.nn.ModuleList([sources])

        if isinstance(probes, list):
            self.probes = torch.nn.ModuleList(probes)
        else:
            self.probes = torch.nn.ModuleList([probes])

    def forward(self, x, output_fields=False):
        """Propagate Klein-Gordon wave through time.

        Parameters
        ----------
        x : tensor
            Input sequence, shape (batch, time, 1)
        output_fields : bool
            If True, return full fields instead of probe values

        Returns
        -------
        tensor
            Probe measurements (batch, time, n_probes) or fields
        """
        device = "cuda" if next(self.parameters()).is_cuda else "cpu"

        batch_size = x.shape[0]
        hidden_state_shape = (batch_size,) + self.cell.geom.domain_shape
        h1 = torch.zeros(hidden_state_shape, device=device)
        h2 = torch.zeros(hidden_state_shape, device=device)
        y_all = []

        # Pre-compute static fields (saves memory during backprop)
        c = self.cell.geom.c
        chi = self.cell.geom.chi

        for i, xi in enumerate(x.chunk(x.size(1), dim=1)):
            h1, h2 = self.cell(h1, h2, c, chi)

            for source in self.sources:
                h1 = source(h1, xi.squeeze(-1))

            if len(self.probes) > 0 and not output_fields:
                probe_values = [probe(h1) for probe in self.probes]
                y_all.append(torch.stack(probe_values, dim=-1))
            else:
                y_all.append(h1)

        return torch.stack(y_all, dim=1)
