"""Round-10 market = round 9's evo9 market (unchanged, imported) on PrudentBot successors, with extra metrics:

  rock/coop_CR_{old,new}[_residents]     P(play k) against exact CooperateRock in old- / new-region contexts
  rock/coop_netC_{old,new}[_residents]   P(play k) against netC (certified codebook rocks) in region contexts, verified
                                         under the run's regime over the whole domain
  evo/d_new_residents_median             residents' DefectRock-check value on the new region (old / whole in evo9)
  evo/drcert_both_residents              share of residents with certified defection against DefectRock in every cell
                                         of both regions (region DR checks < 0)
  evo/pb_cert_full_residents             share of residents that are whole-domain copy-certified AND pass the
                                         certified DR check on both regions (the PrudentBot certificate, both parts)
Lineage tags are evo9's (6 ft, 7 warm, 8 scratch, 9 slsucc, 2 sleeper invaders, 3 forgers, 4 fresh); here every
market type is a PrudentBot successor (build10). CooperateRock exposure: --cr_weight (11 = round 8 Part P-cr11: each
CooperateRock and netC match counts 11 times in fitness).

  python src/evo10.py <evo9 args>
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evo9  # noqa: E402
from core6 import Core  # noqa: E402
from world8 import World8  # noqa: E402

evo9.KEY = evo9.KEY + ["rock/coop_CR_old_residents", "rock/coop_CR_new_residents", "rock/coop_netC_new_residents",
                       "evo/d_new_residents_median", "evo/drcert_both_residents", "evo/pb_cert_full_residents"]


class Pop10(evo9.Pop):
    @torch.no_grad()
    def metrics(self, ia, ib, r, Urk, Prk, fit):
        m = super().metrics(ia, ib, r, Urk, Prk, fit)
        a, N, dev = self.a, self.a.N, self.dev
        if a.game != "grow":
            return m
        res = self.residents(fit)
        top = torch.zeros(N, dtype=torch.bool, device=dev)
        top[res] = True
        ri = torch.arange(N, device=dev) % self.rocksC.shape[0]
        for nm, gsub in (("old", self.game_old), ("new", self.game_new)):
            c, cell = gsub.sample((N, a.M), self.gen)
            kc = gsub.k[cell]
            z, _ = self.W.vs_rock(self.TH, "CR", c, kc)
            p = Core.pk_from_logits(z, kc).mean(1)
            m[f"rock/coop_CR_{nm}"] = float(p.mean())
            m[f"rock/coop_CR_{nm}_residents"] = float(p[res].mean())
            o = self.W.pair(self.TH, self.rocksC[ri], c, kc, self.gen)
            p = o["pA"].mean(1)
            m[f"rock/coop_netC_{nm}"] = float(p.mean())
            m[f"rock/coop_netC_{nm}_residents"] = float(p[res].mean())
        dn_all = self.instr_new.dr_check(self.TH)
        do_all = self.instr_old.dr_check(self.TH)
        m["evo/d_new_residents_median"] = float(dn_all[res].median())
        drc = (do_all < 0) & (dn_all < 0)
        m["evo/drcert_both"] = float(drc.float().mean())
        m["evo/drcert_both_residents"] = float(drc[res].float().mean())
        if self.cert_now is not None:
            full = self.cert_now & drc
            m["evo/pb_cert_full"] = float(full.float().mean())
            m["evo/pb_cert_full_residents"] = float(full[res].float().mean())
        return m


evo9.Pop = Pop10

if __name__ == "__main__":
    evo9.run(evo9.get_args())
