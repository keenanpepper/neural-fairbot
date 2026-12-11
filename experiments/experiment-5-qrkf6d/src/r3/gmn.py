"""Graph metanetwork (GMN) weight-reader for the Neural FairBot game.

An agent is a GMN built only from four 2-layer MLPs (Linear -> SiLU -> Linear):

  ENC  node encoder      in = 1 + k  (scaled bias, fixed role tag)  -> d
  MSG  edge message      in = 2d + 3 (h_src, h_dst, scaled weight, fwd flag, bwd flag) -> d
  UPD  node update       in = 2d     (h, mean message) -> d   (residual: h <- h + UPD)
  RD   readout           in = 6d     (mean of all nodes, mean per sub-MLP x4, decision node) -> 1 logit

The opponent is presented as its *parameter graph*: every neuron of every sub-MLP is a node,
every weight is an edge (feature = weight scalar, times a fixed per-layer gain), every bias is a
node feature. Input and output neurons get fixed random role tags that depend on (sub-MLP,
layer, index); hidden neurons get a tag that depends only on (sub-MLP, layer), so they are
anonymous. Messages flow both ways along weight edges (flagged fwd/bwd). In addition, fixed
"identity" edges (weight feature 1, both flags 0) connect the input/output neurons that carry
the same node-state dimension across sub-MLPs (e.g. ENC.out[i] -- MSG.in[i]), so the graph
mirrors the GMN's own computation.

Because hidden neurons are anonymous and aggregation is a mean over incident edges, the
reading of an opponent is invariant to any permutation of the opponent's hidden neurons
(verified numerically in verify2.py), and a hidden-permuted copy is the same player.
The node-state dimensions are tagged by index, so the extra symmetry of permuting the d
state dimensions consistently across sub-MLPs is NOT built in.

Efficiency: the first layer of MSG is linear in its concatenated input, so it is split into
per-node projections gathered onto edges; the second (linear) layer commutes with the mean,
so it is applied after aggregation. This is mathematically identical to applying MSG to every
edge and averaging.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as Fnn


class GMNArch:
    def __init__(self, d: int = 16, hid: int = 24, k_tag: int = 8, rounds: int = 3, tag_seed: int = 20261209,
                 bound: float = 0.0, node_norm: bool = False):
        """bound > 0: logit = bound * tanh(z / bound) (round 3 uses 8). node_norm: parameter-free LayerNorm of the
        node states after the encoder and after every residual update (round 3). Both default off = round 2."""
        self.d, self.hid, self.k, self.L = d, hid, k_tag, rounds
        self.bound, self.node_norm = float(bound), bool(node_norm)
        self.mlps = [("ENC", 1 + k_tag, hid, d), ("MSG", 2 * d + 3, hid, d), ("UPD", 2 * d, hid, d), ("RD", 6 * d, hid, 1)]
        self.slices = {}
        off = 0
        for name, ni, nh, no in self.mlps:
            for pn, shp in [("W1", (nh, ni)), ("b1", (nh,)), ("W2", (no, nh)), ("b2", (no,))]:
                n = math.prod(shp)
                self.slices[f"{name}.{pn}"] = (off, off + n, shp)
                off += n
        self.P = off
        self.H = hid  # hidden width of each sub-MLP (for permutations)
        self.n_mlp = len(self.mlps)
        self.b_out_idx = self.slices["RD.b2"][0]
        self.tag_seed = tag_seed
        self._build_graph()

    def config(self):
        return dict(kind="gmn", d=self.d, hid=self.hid, k_tag=self.k, rounds=self.L, P=self.P,
                    n_nodes=self.V, n_dir_edges=self.E2, tag_seed=self.tag_seed, bound=self.bound,
                    node_norm=self.node_norm)

    # ------------------------------------------------------------- graph
    def _build_graph(self):
        nodes = []          # (mlp, layer, index)
        node_id = {}
        bias_idx, bias_gain, role = [], [], []
        roles = {}

        def role_of(m, l, i):
            key = (m, l, i if l != 1 else -1)
            if key not in roles:
                roles[key] = len(roles)
            return roles[key]

        for m, (name, ni, nh, no) in enumerate(self.mlps):
            for l, n in enumerate([ni, nh, no]):
                for i in range(n):
                    node_id[(m, l, i)] = len(nodes)
                    nodes.append((m, l, i))
                    role.append(role_of(m, l, i))
                    if l == 0:
                        bias_idx.append(self.P)  # -> 0
                        bias_gain.append(0.0)
                    else:
                        bname = f"{name}.b1" if l == 1 else f"{name}.b2"
                        a, _, _ = self.slices[bname]
                        fan = ni if l == 1 else nh
                        bias_idx.append(a + i)
                        bias_gain.append(math.sqrt(3 * fan))
        src, dst, pidx, egain, ffwd, fbwd = [], [], [], [], [], []

        def add_pair(u, v, p, g, kind):
            # kind 'w': weight edge u (lower layer) -> v (upper layer); messages both ways
            # kind 'id': identity edge, both directions, flags 0
            if kind == "w":
                src.extend([u, v]); dst.extend([v, u]); pidx.extend([p, p]); egain.extend([g, g])
                ffwd.extend([1.0, 0.0]); fbwd.extend([0.0, 1.0])
            else:
                src.extend([u, v]); dst.extend([v, u]); pidx.extend([self.P + 1, self.P + 1]); egain.extend([1.0, 1.0])
                ffwd.extend([0.0, 0.0]); fbwd.extend([0.0, 0.0])

        for m, (name, ni, nh, no) in enumerate(self.mlps):
            a1, _, _ = self.slices[f"{name}.W1"]
            a2, _, _ = self.slices[f"{name}.W2"]
            for j in range(nh):
                for i in range(ni):
                    add_pair(node_id[(m, 0, i)], node_id[(m, 1, j)], a1 + j * ni + i, math.sqrt(3 * ni), "w")
            for o in range(no):
                for j in range(nh):
                    add_pair(node_id[(m, 1, j)], node_id[(m, 2, o)], a2 + o * nh + j, math.sqrt(3 * nh), "w")
        self.n_weight_dir_edges = len(src)
        d = self.d
        ENC, MSG, UPD, RD = 0, 1, 2, 3
        for i in range(d):
            c = node_id[(ENC, 2, i)]  # state dim i hub
            links = [(MSG, 0, i), (MSG, 0, d + i), (UPD, 0, i), (UPD, 2, i)] + [(RD, 0, b * d + i) for b in range(6)]
            for key in links:
                add_pair(c, node_id[key], None, None, "id")
            add_pair(node_id[(MSG, 2, i)], node_id[(UPD, 0, d + i)], None, None, "id")  # message dim i
        self.V = len(nodes)
        self.E2 = len(src)
        t = lambda x, dt=torch.long: torch.tensor(x, dtype=dt)
        self.g = {
            "src": t(src), "dst": t(dst), "pidx": t(pidx), "egain": t(egain, torch.float32),
            "ffwd": t(ffwd, torch.float32), "fbwd": t(fbwd, torch.float32),
            "bias_idx": t(bias_idx), "bias_gain": t(bias_gain, torch.float32),
        }
        etype = torch.where(self.g["ffwd"] > 0, 1, torch.where(self.g["fbwd"] > 0, 2, 0))
        self.g["src3"] = self.g["src"] + etype * self.V
        deg = torch.zeros(self.V).index_add_(0, self.g["dst"], torch.ones(self.E2))
        assert (deg > 0).all()
        self.g["inv_deg"] = 1.0 / deg
        gen = torch.Generator().manual_seed(self.tag_seed)
        tags = torch.randn(len(roles), self.k, generator=gen)
        self.g["tag"] = tags[t(role)]                          # [V,k]
        grp = torch.zeros(self.n_mlp, self.V)
        for v, (m, l, i) in enumerate(nodes):
            grp[m, v] = 1.0
        self.g["pool"] = torch.cat([torch.full((1, self.V), 1.0 / self.V), grp / grp.sum(1, keepdim=True)], 0)  # [5,V]
        self.dec_node = node_id[(RD, 2, 0)]
        self.nodes = nodes
        self.n_roles = len(roles)
        self._dev_cache = {}

    def _G(self, dev):
        key = str(dev)
        if key not in self._dev_cache:
            self._dev_cache[key] = {k: v.to(dev) for k, v in self.g.items()}
        return self._dev_cache[key]

    # ------------------------------------------------------------ layout
    def unflatten(self, theta):
        N = theta.shape[0]
        return {k: theta[:, a:b].reshape(N, *shp) for k, (a, b, shp) in self.slices.items()}

    def init(self, n, gen, device):
        """PyTorch-default Linear init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weights and biases."""
        th = torch.empty(n, self.P, device=device)
        for name, ni, nh, no in self.mlps:
            for pn, fan in [("W1", ni), ("b1", ni), ("W2", nh), ("b2", nh)]:
                a, b, _ = self.slices[f"{name}.{pn}"]
                k = 1.0 / math.sqrt(fan)
                th[:, a:b] = (torch.rand(n, b - a, generator=gen, device=device) * 2 - 1) * k
        return th

    # ------------------------------------------------------- permutations
    def random_sigmas(self, n, gen, device, k=None):
        """One permutation per sub-MLP hidden layer: [n, n_mlp, hid] (new j <- old sigma[j])."""
        H = self.hid
        if k is None:
            return torch.argsort(torch.rand(n, self.n_mlp, H, generator=gen, device=device), dim=2)
        # move exactly k units in every sub-MLP (k-cycle on k random units)
        out = []
        for m in range(self.n_mlp):
            order = torch.argsort(torch.rand(n, H, generator=gen, device=device), dim=1)
            kk = torch.as_tensor(k, device=device).reshape(-1, 1).expand(n, 1).clamp(max=H)
            j = torch.arange(H, device=device)[None].expand(n, -1)
            valid = j < kk
            nextj = torch.where(j + 1 < kk, j + 1, torch.zeros_like(j))
            vals = torch.where(valid & (kk >= 2), torch.gather(order, 1, nextj), order)
            sig = torch.empty_like(order)
            sig.scatter_(1, order, vals)
            out.append(sig)
        return torch.stack(out, 1)

    def perm_index_batch(self, sigmas):
        n = sigmas.shape[0]
        dev = sigmas.device
        base = torch.arange(self.P, device=dev)[None].expand(n, -1)
        u = self.unflatten(base)
        parts = []
        for m, (name, ni, nh, no) in enumerate(self.mlps):
            s = sigmas[:, m]
            W1 = torch.gather(u[f"{name}.W1"], 1, s[:, :, None].expand(-1, -1, ni))
            b1 = torch.gather(u[f"{name}.b1"], 1, s)
            W2 = torch.gather(u[f"{name}.W2"], 2, s[:, None, :].expand(-1, no, -1))
            b2 = u[f"{name}.b2"]
            parts += [W1.reshape(n, -1), b1, W2.reshape(n, -1), b2]
        return torch.cat(parts, 1)

    def permute(self, theta, sigmas):
        return torch.gather(theta, 1, self.perm_index_batch(sigmas))

    # ------------------------------------------------------------ forward
    @staticmethod
    def _mlp(R, name, x):
        """x [N, M, in] with per-sample weights -> [N, M, out]."""
        h = torch.baddbmm(R[f"{name}.b1"].unsqueeze(1), x, R[f"{name}.W1"].transpose(1, 2))
        h = Fnn.silu(h)
        return torch.baddbmm(R[f"{name}.b2"].unsqueeze(1), h, R[f"{name}.W2"].transpose(1, 2))

    def _norm(self, h):
        return Fnn.layer_norm(h, (self.d,)) if self.node_norm else h

    def logits(self, reader, code, self_code=None, raw=False):
        """reader, code [N,P] -> logit [N] (reader's cooperation logit toward code).
        raw=True returns the readout output before the optional tanh bound."""
        N = reader.shape[0]
        G = self._G(reader.device)
        d = self.d
        R = self.unflatten(reader)
        cp = torch.cat([code, code.new_zeros(N, 1), code.new_ones(N, 1)], 1)
        bias = cp[:, G["bias_idx"]] * G["bias_gain"]                         # [N,V]
        x0 = torch.cat([bias.unsqueeze(-1), G["tag"].unsqueeze(0).expand(N, -1, -1)], -1)
        h = self._norm(self._mlp(R, "ENC", x0))                                # [N,V,d]
        ew = (cp[:, G["pidx"]] * G["egain"]).t().unsqueeze(-1)                  # [E2,N,1]
        W1 = R["MSG.W1"]                                                       # [N,hid,2d+3]
        WaT = W1[:, :, :d].transpose(1, 2)
        WbT = W1[:, :, d:2 * d].transpose(1, 2)
        cw = W1[:, :, 2 * d].unsqueeze(0)                                      # [1,N,hid]
        # per-edge-type constants (bias + fwd/bwd flag weights) folded into the source projection:
        # type 0 = identity edge, 1 = forward weight edge, 2 = backward weight edge
        tconst = torch.stack([R["MSG.b1"], R["MSG.b1"] + W1[:, :, 2 * d + 1], R["MSG.b1"] + W1[:, :, 2 * d + 2]], 0)
        src3, dst = G["src3"], G["dst"]
        inv_deg = G["inv_deg"].view(-1, 1, 1)
        W2T = R["MSG.W2"].transpose(1, 2)
        b2 = R["MSG.b2"].unsqueeze(1)
        V = self.V
        for _ in range(self.L):
            # node-major [V,N,hid] so that gathers/scatters move contiguous rows
            A = torch.bmm(h, WaT).transpose(0, 1)                                 # [V,N,hid]
            A3 = (A.unsqueeze(0) + tconst.unsqueeze(1)).reshape(3 * V, N, self.hid)
            B = torch.bmm(h, WbT).transpose(0, 1).contiguous()
            pre = torch.addcmul(A3.index_select(0, src3) + B.index_select(0, dst), ew, cw)
            s = Fnn.silu(pre)                                                     # [E2,N,hid]
            agg = s.new_zeros(V, N, self.hid).index_add_(0, dst, s) * inv_deg     # [V,N,hid]
            msg = torch.baddbmm(b2, agg.transpose(0, 1), W2T)                 # [N,V,d] mean_j MSG(...)
            h = self._norm(h + self._mlp(R, "UPD", torch.cat([h, msg], -1)))
        pooled = torch.einsum("gv,nvd->ngd", G["pool"], h).reshape(N, 5 * d)
        z = torch.cat([pooled, h[:, self.dec_node]], -1).unsqueeze(1)        # [N,1,6d]
        z = self._mlp(R, "RD", z)[:, 0, 0]
        if self.bound > 0 and not raw:
            z = self.bound * torch.tanh(z / self.bound)
        return z

    @torch.no_grad()
    def logits_nograd(self, reader, code, self_code=None, bs=1024):
        out = [self.logits(reader[i:i + bs], code[i:i + bs]) for i in range(0, reader.shape[0], bs)]
        return torch.cat(out) if out else reader.new_zeros(0)

    def pc(self, reader, code, self_code=None, bs=1024):
        return torch.sigmoid(self.logits_nograd(reader, code, bs=bs))

    # -------------------------------------------------------------- rocks
    def make_rocks(self, n_each, gen, device, bias=8.0):
        """Order: cleanC, cleanD, camoC, camoD. Clean rocks: zero weights into the decision neuron."""
        th = self.init(4 * n_each, gen, device).view(4, n_each, self.P)
        a, b, _ = self.slices["RD.W2"]
        th[0:2, :, a:b] = 0.0
        th[0, :, self.b_out_idx] = bias
        th[1, :, self.b_out_idx] = -bias
        th[2, :, self.b_out_idx] = bias
        th[3, :, self.b_out_idx] = -bias
        labels = ["cleanC"] * n_each + ["cleanD"] * n_each + ["camoC"] * n_each + ["camoD"] * n_each
        return th.reshape(4 * n_each, self.P), labels
