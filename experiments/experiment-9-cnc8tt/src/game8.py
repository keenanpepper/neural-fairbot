"""Round-8 extended codebook game (Part C: capability growth).

Old region = round 6/7's game exactly: 8x8 grid over c in [-1, 1]^2, codebook seed 6060, inner boxes rho = 0.5.
New region = a Gx x Gy grid of cells of the SAME width (0.25) placed to the right of the old one, c1 in [1, 1 + 0.25 Gx],
c2 in [-1, -1 + 0.25 Gy], with its own random codebook k'(c) (seed NEW_SEED). Cells are indexed old first (0..63), then
new (64..64+Gx*Gy-1). The network inputs are unchanged ([s_me/8, s_DR/8, c1, c2]); agents trained on the old region
have never seen c1 > 1.

Game2 exposes the Game API used by World6/World7 (k, center, half, lo, hi, ncell, sample, boxes, grid_in_cells), so the
round-6 verifier certifies over every cell of whichever game object it is given:
    Game2(...)            whole domain (old + new)   - the Part C deployment certificate
    Game2(...).sub('old') the old region only        - identical to round 7's Game(rho=0.5) (asserted in buildcheck8)
    Game2(...).sub('new') the new region only
"""
from __future__ import annotations

import torch

from core6 import Game

NEW_SEED = 8080


class CellGame(Game):
    """A Game defined by explicit cell centres and codebook actions (same inner-box half-width for every cell)."""

    def __init__(self, center, k, half, A=4, rho=0.5, device="cpu", tag="custom"):
        self.A, self.rho = int(A), float(rho)
        self.dev = torch.device(device)
        self.center = center.float().to(self.dev)
        self.k = k.long().to(self.dev)
        self.ncell = int(self.k.numel())
        self.half = float(half)
        self.lo = self.center - self.half
        self.hi = self.center + self.half
        self.G = None
        self.code_seed = None
        self.tag = tag

    def config(self):
        return dict(tag=self.tag, ncell=self.ncell, A=self.A, rho=self.rho)


class Game2(CellGame):
    def __init__(self, Gx=8, Gy=8, A=4, rho=0.5, code_seed=6060, new_seed=NEW_SEED, device="cpu"):
        old = Game(G=8, A=A, rho=rho, code_seed=code_seed, device="cpu")
        w = 2.0 / 8
        gen = torch.Generator().manual_seed(new_seed)
        n_new = Gx * Gy
        k_new = torch.randint(0, A, (n_new,), generator=gen)
        idx = torch.arange(n_new)
        cx = 1 + (idx // Gy + 0.5) * w
        cy = -1 + (idx % Gy + 0.5) * w
        c_new = torch.stack([cx, cy], -1).float()
        center = torch.cat([old.center.cpu(), c_new])
        k = torch.cat([old.k.cpu(), k_new])
        super().__init__(center, k, old.half, A=A, rho=rho, device=device, tag=f"grow{Gx}x{Gy}")
        self.n_old, self.n_new = old.ncell, n_new
        self.Gx, self.Gy, self.new_seed, self.code_seed = Gx, Gy, new_seed, code_seed
        self.old_cells = torch.arange(self.n_old, device=self.dev)
        self.new_cells = torch.arange(self.n_old, self.ncell, device=self.dev)

    def config(self):
        return dict(tag=self.tag, ncell=self.ncell, n_old=self.n_old, n_new=self.n_new, Gx=self.Gx, Gy=self.Gy,
                    A=self.A, rho=self.rho, code_seed=self.code_seed, new_seed=self.new_seed)

    def sub(self, which):
        cells = self.old_cells if which == "old" else self.new_cells
        g = CellGame(self.center[cells], self.k[cells], self.half, A=self.A, rho=self.rho, device=self.dev, tag=which)
        g.parent_cells = cells
        return g
