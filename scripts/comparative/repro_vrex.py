# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 reproduction of V-REx (Krueger et al.) from its public reference implementation in DomainBed
(facebookresearch/DomainBed, algorithms.VREx, networks.MLP featurizer, lib.fast_data_loader.InfiniteDataLoader),
on the S5 data and protocol: the S5 record vector with missing indicators, standardised on the fit split; training
environments = the S5 environments of the fit split; one mini-batch per environment per step; model chosen on the S5
validation split (selection score of the causal head, ties by validation loss) among checkpoints every 100 steps.

Hyperparameters: DomainBed defaults for networks trained from scratch (hparams_registry.default_hparams('VREx',
'ColoredMNIST'): lr 1e-3, weight decay 0, batch 64 per environment, penalty weight 1 for 500 steps then 10, Adam
reset at the switch) and DomainBed's MLP defaults (width 256, depth 3, dropout 0); 5,001 steps (DomainBed N_STEPS).
E1 is multi-label (24 technique heads): the only change to DomainBed's update() is the per-environment loss
(binary cross-entropy with logits instead of softmax cross-entropy), in the subclass VRExMultiLabel below.
Predictions are stored like the S5 baselines (keys fit, val, cal, test, d3, set:<name> for the rate-0.5 sets of
E2/E3). Usage: python -I repro_vrex.py <workers> [E1 E2 E3]"""
import copy
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

import numpy as np  # noqa: E402

STEPS, CKPT = 5001, 100
MODEL = "VREx-DomainBed"


def hparams():
    K.use_domainbed()
    from domainbed import hparams_registry
    hp = hparams_registry.default_hparams("VREx", "ColoredMNIST")
    hp.update({"mlp_width": 256, "mlp_depth": 3, "mlp_dropout": 0.0})
    return hp


def make_multilabel(algorithms):
    import torch
    import torch.nn.functional as F

    class VRExMultiLabel(algorithms.VREx):
        """DomainBed VREx.update() with a per-environment binary cross-entropy (multi-label heads)."""

        def update(self, minibatches, unlabeled=None):
            if self.update_count >= self.hparams["vrex_penalty_anneal_iters"]:
                penalty_weight = self.hparams["vrex_lambda"]
            else:
                penalty_weight = 1.0
            nll = 0.
            all_x = torch.cat([x for x, y in minibatches])
            all_logits = self.network(all_x)
            all_logits_idx = 0
            losses = torch.zeros(len(minibatches))
            for i, (x, y) in enumerate(minibatches):
                logits = all_logits[all_logits_idx:all_logits_idx + x.shape[0]]
                all_logits_idx += x.shape[0]
                nll = F.binary_cross_entropy_with_logits(logits, y.float())      # the only change
                losses[i] = nll
            mean = losses.mean()
            penalty = ((losses - mean) ** 2).mean()
            loss = mean + penalty_weight * penalty
            if self.update_count == self.hparams['vrex_penalty_anneal_iters']:
                self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.hparams["lr"],
                                                  weight_decay=self.hparams['weight_decay'])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.update_count += 1
            return {'loss': loss.item(), 'nll': nll.item(), 'penalty': penalty.item()}
    return VRExMultiLabel


def job(mod, seed):
    import torch
    import torch.nn.functional as F
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import TensorDataset
    algorithms, networks, fdl = K.use_domainbed()
    from causalmal_tracex.models import cmt as C
    from causalmal_tracex.s5 import train as T5
    from causalmal_tracex.s5.datasets import load, splits
    torch.set_num_threads(1)
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    d = load(mod)
    S = splits(d)
    hp = hparams()
    Vtr = np.nan_to_num(T5.tab(d, S["fit"]))
    sc = StandardScaler().fit(Vtr)
    X = torch.as_tensor(sc.transform(Vtr), dtype=torch.float32)
    Y = torch.as_tensor(d.Y[S["fit"]]).float() if d.multilabel else torch.as_tensor(d.Y[S["fit"]]).long()
    E = d.env[S["fit"]]
    envs = [int(e) for e in np.unique(E)]
    # DomainBed's unweighted InfiniteDataLoader draws len(env) indices per pass and drops incomplete batches, so an
    # environment with fewer records than the batch size never yields a batch (E1: 37 records in one environment).
    # Uniform weights select DomainBed's weighted path (WeightedRandomSampler, replacement, num_samples = batch size):
    # the same sampling law (uniform with replacement), defined for every environment size.
    small = any(int((E == e).sum()) < hp["batch_size"] for e in envs)
    loaders = [fdl.InfiniteDataLoader(TensorDataset(X[E == e], Y[E == e]),
                                      torch.ones(int((E == e).sum())) if small else None, hp["batch_size"], 0)
               for e in envs]
    cls = make_multilabel(algorithms) if d.multilabel else algorithms.VREx
    alg = cls((X.shape[1],), len(d.classes), len(envs), hp)
    Xv = torch.as_tensor(sc.transform(np.nan_to_num(T5.tab(d, S["validation"]))), dtype=torch.float32)
    Yv = d.Y[S["validation"]]

    def vloss(lg):
        yv = torch.as_tensor(Yv)
        return float(F.binary_cross_entropy_with_logits(lg, yv.float()) if d.multilabel else F.cross_entropy(lg, yv.long()))
    it = zip(*loaders)
    best, state, hist = (-np.inf, -np.inf), None, []
    for step in range(STEPS):
        mb = [(x, y) for x, y in next(it)]
        alg.train()
        out = alg.update(mb)
        if step % CKPT == 0 or step == STEPS - 1:
            alg.eval()
            with torch.no_grad():
                lg = alg.predict(Xv)
            vs, vl = C.selection_score(lg.numpy(), Yv, d.multilabel), vloss(lg)
            hist.append((step, vs, vl, out["loss"], out["penalty"]))
            if step > 0 and (vs, -vl) > best:
                best, state, best_step = (vs, -vl), copy.deepcopy(alg.network.state_dict()), step
    alg.network.load_state_dict(state)
    alg.eval()
    fit_s = time.time() - t0

    @torch.no_grad()
    def proba(Vraw):
        lg = alg.predict(torch.as_tensor(sc.transform(np.nan_to_num(Vraw)), dtype=torch.float32)).numpy()
        if d.multilabel:
            return 1 / (1 + np.exp(-lg))
        e = np.exp(lg - lg.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    out = {}
    for key, dv, idx in eval_keys(d, S, mod):
        out[key] = proba(T5.tab(dv, idx)).astype(np.float32)
    out["timing"] = np.array([fit_s, np.nan, fit_s, time.time() - t0])
    out["history"] = np.array(hist, dtype=np.float64)
    out["best_step"] = np.array([best_step])
    pdir = os.path.join(K.WORK, "preds", mod)
    os.makedirs(pdir, exist_ok=True)
    np.savez_compressed(os.path.join(pdir, f"{MODEL}_s{seed}.tmp.npz"), **out)
    os.replace(os.path.join(pdir, f"{MODEL}_s{seed}.tmp.npz"), os.path.join(pdir, f"{MODEL}_s{seed}.npz"))
    K.say(f"{mod} {MODEL} s{seed}: best step {best_step} (val score {best[0]:.4f}), envs {envs}, uniform-weight loader {small}, "
          f"fit {fit_s:.1f}s, total {time.time() - t0:.1f}s")
    return {"mod": mod, "seed": seed, "best_step": best_step, "fit_s": fit_s, "envs": envs}


def eval_keys(d, S, mod):
    """S5 evaluation arrays: fit/val/cal/test (+ D3 for E1) and the rate-0.5 intervened sets of E2/E3 (E1 intervened
    sets are rebuilt from raw events in S5 and are not part of the S6 comparison)."""
    from causalmal_tracex.s5.datasets import d3, intervened, set_names, view
    keys = [(k, d, S[s]) for k, s in (("fit", "fit"), ("val", "validation"), ("cal", "calibration"), ("test", "test"))]
    if mod == "E1":
        X3, L3, _, _ = d3()
        keys.append(("d3", view(d, X3, L3), np.arange(len(X3))))
    else:
        for name in set_names(mod):
            if name.endswith("@0.5"):
                X, L = intervened(mod, name)
                keys.append(("set:" + name, view(d, X, L), np.arange(len(X))))
    return keys


def _run(a):
    try:
        return job(*a)
    except Exception as exc:                                                      # noqa: BLE001
        import traceback
        K.say(f"FAILED {a}: {exc!r}\n{traceback.format_exc()}")


if __name__ == "__main__":
    import multiprocessing as mp
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    mods = sys.argv[2:] or ["E1", "E2", "E3"]
    jobs = [(m, s) for m in mods for s in K.SEEDS
            if not os.path.exists(os.path.join(K.WORK, "preds", m, f"{MODEL}_s{s}.npz"))]
    K.say(f"V-REx (DomainBed) {len(jobs)} jobs; hparams {hparams()}")
    with mp.get_context("fork").Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_run, jobs):
            pass
    K.say("finished")
