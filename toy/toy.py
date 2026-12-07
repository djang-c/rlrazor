"""
ParityMNIST / FashionMNIST toy reproduction of "RL's Razor" (Shenfeld, Pari, Agrawal 2025, App. B.3),
extended with the three follow-up questions:
  Q1  SFT on the model's own correct answers (rejection-sampling / "self-SFT") vs SFT vs RL
  Q2  robustness to label noise (SFT) vs reward noise (RL)
  Q3  mixing general (prior-domain) data into SFT

Model: MLP 785 -> 512 -> 256 -> 10. Input = flattened 28x28 image + task flag (+1 parity, -1 fashion).
Base: pretrained jointly on 500 ParityMNIST (label uniform among digits of the right parity) + 500 FashionMNIST.
Fine-tune on ParityMNIST only; forgetting = drop in FashionMNIST test accuracy.
KL = E_x KL(pi0(.|x) || pi(.|x)) on ParityMNIST test inputs (forward KL, the paper's predictor).
"""
import gzip, json, math, os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("TOY_THREADS", "2")))
DATA = os.environ.get("TOY_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
DEV = "cpu"


def _idx(path, images):
    with gzip.open(path, "rb") as f:
        b = f.read()
    if images:
        return np.frombuffer(b, np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255.0
    return np.frombuffer(b, np.uint8, offset=8).astype(np.int64)


def load():
    d = {}
    for pre in ["mnist", "fashion"]:
        d[pre] = dict(
            xtr=_idx(f"{DATA}/{pre}_train-images-idx3-ubyte.gz", True),
            ytr=_idx(f"{DATA}/{pre}_train-labels-idx1-ubyte.gz", False),
            xte=_idx(f"{DATA}/{pre}_t10k-images-idx3-ubyte.gz", True),
            yte=_idx(f"{DATA}/{pre}_t10k-labels-idx1-ubyte.gz", False),
        )
    return d


def with_flag(x, flag):
    x = torch.as_tensor(x)
    return torch.cat([x, torch.full((x.shape[0], 1), float(flag))], 1)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(785, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        return self.net(x)


PAR = torch.tensor([[1.0 if (j % 2) == (i % 2) else 0.0 for j in range(10)] for i in range(10)])  # PAR[digit] = correct-label mask


class Env:
    """Holds data splits, the base model and evaluation."""

    def __init__(self, seed=0, n_pre=500, n_eval=3000):
        g = np.random.RandomState(seed)
        d = load()
        m, f = d["mnist"], d["fashion"]
        perm_m = g.permutation(len(m["xtr"]))
        perm_f = g.permutation(len(f["xtr"]))
        pre_m, self.ft_idx = perm_m[:n_pre], perm_m[n_pre:]
        pre_f, self.gen_idx = perm_f[:n_pre], perm_f[n_pre:]  # gen_idx: disjoint FashionMNIST pool used for replay (Q3)
        self.m, self.f = m, f
        # pretraining labels for parity: uniform among correct-parity digits (fixed once)
        ypar = np.array([g.choice([k for k in range(10) if k % 2 == y % 2]) for y in m["ytr"][pre_m]])
        self.pre = (torch.cat([with_flag(m["xtr"][pre_m], 1), with_flag(f["xtr"][pre_f], -1)]),
                    torch.as_tensor(np.concatenate([ypar, f["ytr"][pre_f]])))
        te_m = g.permutation(len(m["xte"]))[:n_eval]
        te_f = g.permutation(len(f["xte"]))[:n_eval]
        self.xte_par, self.yte_par = with_flag(m["xte"][te_m], 1), torch.as_tensor(m["yte"][te_m])
        self.xte_fa, self.yte_fa = with_flag(f["xte"][te_f], -1), torch.as_tensor(f["yte"][te_f])
        self.xft_all = with_flag(m["xtr"][self.ft_idx], 1)
        self.yft_all = torch.as_tensor(m["ytr"][self.ft_idx])
        self.xgen = with_flag(f["xtr"][self.gen_idx], -1)
        self.ygen = torch.as_tensor(f["ytr"][self.gen_idx])
        self.base = None

    def pretrain(self, epochs=60, lr=1e-3, seed=0):
        torch.manual_seed(seed)
        model = MLP()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        X, Y = self.pre
        for ep in range(epochs):
            p = torch.randperm(len(X))
            for i in range(0, len(X), 64):
                b = p[i:i + 64]
                loss = F.cross_entropy(model(X[b]), Y[b])
                opt.zero_grad(); loss.backward(); opt.step()
        self.base = model.eval()
        with torch.no_grad():
            self.base_logp_par = F.log_softmax(self.base(self.xte_par), -1)
            self.base_logp_ft = F.log_softmax(self.base(self.xft_all), -1)
            self.base_logp_gen = F.log_softmax(self.base(self.xgen), -1)
        return self.evaluate(self.base)

    @torch.no_grad()
    def evaluate(self, model):
        model.eval()
        lp = F.log_softmax(model(self.xte_par), -1)
        pred = lp.argmax(-1)
        par_acc = ((pred % 2) == (self.yte_par % 2)).float().mean().item()
        # expected (sampling) accuracy on parity: prob mass on correct parity
        par_pmass = (lp.exp() * PAR[self.yte_par]).sum(-1).mean().item()
        fa_acc = (model(self.xte_fa).argmax(-1) == self.yte_fa).float().mean().item()
        b = self.base_logp_par
        fkl = (b.exp() * (b - lp)).sum(-1).mean().item()  # KL(pi0 || pi)
        rkl = (lp.exp() * (lp - b)).sum(-1).mean().item()  # KL(pi || pi0)
        tv = 0.5 * (lp.exp() - b.exp()).abs().sum(-1).mean().item()
        model.train()
        return dict(par_acc=par_acc, par_pmass=par_pmass, fa_acc=fa_acc, fkl=fkl, rkl=rkl, tv=tv)


def sft_targets(env, kind, idx, rng, noise=0.0, K=1, max_tries=16):
    """Return (X, target) where target is LongTensor of hard labels or FloatTensor soft distribution."""
    X = env.xft_all[idx]
    y = env.yft_all[idx]
    mask = PAR[y]
    if kind == "sft1":  # even->0, odd->1
        t = (y % 2).clone()
    elif kind == "sft2":  # even->{0,4}, odd->{1,5}
        t = (y % 2) + 4 * torch.as_tensor(rng.randint(0, 2, len(y)))
    elif kind == "oracle":  # samples from q* = pi0 restricted to correct labels (min-KL correct distribution)
        q = env.base_logp_ft[idx].exp() * mask
        q = q / q.sum(-1, keepdim=True)
        t = torch.multinomial(q, 1, generator=torch.Generator().manual_seed(int(rng.randint(1 << 30)))).squeeze(1)
    elif kind == "oracle_soft":  # train directly on the soft q* distribution
        q = env.base_logp_ft[idx].exp() * mask
        return X, q / q.sum(-1, keepdim=True), None
    elif kind == "self":  # rejection sampling from pi0: up to max_tries samples, keep the first K correct ones
        p = env.base_logp_ft[idx].exp()
        gen = torch.Generator().manual_seed(int(rng.randint(1 << 30)))
        S = torch.multinomial(p, max_tries, replacement=True, generator=gen)  # [n, tries]
        ok = mask.gather(1, S).bool()
        Xs, ts = [], []
        for k in range(K):
            # k-th correct sample per row (if it exists)
            cs = ok.cumsum(1)
            hit = (cs == k + 1) & ok
            has = hit.any(1)
            pos = hit.float().argmax(1)
            Xs.append(X[has]); ts.append(S[has, pos[has]])
        return torch.cat(Xs), torch.cat(ts), None
    else:
        raise ValueError(kind)
    if noise > 0:  # replace label with a WRONG-parity digit w.p. noise
        flip = torch.as_tensor(rng.rand(len(t)) < noise)
        wrong = (1 - (y % 2)) + 2 * torch.as_tensor(rng.randint(0, 5, len(y)))
        t = torch.where(flip, wrong, t)
    return X, t, None


def train(env, method, lr, steps, seed, bs=64, eval_every=50, n_ft=None, noise=0.0, mix=0.0,
          mix_kind="gt", kl_coef=0.0, G=8, K=1):
    """method in {sft1,sft2,oracle,oracle_soft,self,grpo,reinforce10}. Returns list of eval dicts."""
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    model = MLP(); model.load_state_dict(env.base.state_dict()); model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = len(env.ft_idx)
    idx = np.arange(N) if n_ft is None else rng.permutation(N)[:n_ft]
    onpolicy = method in ("grpo", "reinforce10")
    if not onpolicy:
        X, T, _ = sft_targets(env, method, torch.as_tensor(idx), rng, noise=noise, K=K)
        idx_ref = None
    else:
        X = env.xft_all[idx]; Y = env.yft_all[idx]; base_lp = env.base_logp_ft[idx]
    hist = []
    e0 = env.evaluate(model); e0["step"] = 0; hist.append(e0)
    n_mix = int(round(bs * mix / (1 - mix))) if mix > 0 else 0
    ptr, perm = 0, torch.randperm(len(X))
    for step in range(1, steps + 1):
        if ptr + bs > len(X):
            ptr, perm = 0, torch.randperm(len(X))
        b = perm[ptr:ptr + bs]; ptr += bs
        logits = model(X[b])
        lp = F.log_softmax(logits, -1)
        if not onpolicy:
            tgt = T[b]
            loss = -(tgt * lp).sum(-1).mean() if tgt.dtype.is_floating_point else F.nll_loss(lp, tgt)
        else:
            with torch.no_grad():
                a = torch.multinomial(lp.exp(), G, replacement=True)  # [B,G]
                r = PAR[Y[b]].gather(1, a)  # binary reward
                if noise > 0:  # flip reward w.p. noise
                    flip = (torch.rand(r.shape) < noise).float()
                    r = r * (1 - flip) + (1 - r) * flip
                if method == "grpo":
                    adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
                else:  # 1-0 REINFORCE = SFT on own correct samples, on-policy
                    adv = r
            loss = -(adv * lp.gather(1, a)).mean()
            if kl_coef > 0:  # KL(pi || pi0) penalty, exact for categorical
                loss = loss + kl_coef * (lp.exp() * (lp - base_lp[b])).sum(-1).mean()
        if n_mix > 0:  # general-data replay (FashionMNIST pool disjoint from pretrain/test)
            gi = torch.as_tensor(rng.randint(0, len(env.xgen), n_mix))
            glp = F.log_softmax(model(env.xgen[gi]), -1)
            if mix_kind == "gt":
                gl = F.nll_loss(glp, env.ygen[gi], reduction="sum")
            else:  # "distill": match the base model's own distribution on general inputs
                gl = -(env.base_logp_gen[gi].exp() * glp).sum()
            loss = (loss * bs + gl) / (bs + n_mix)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % eval_every == 0 or step == steps:
            e = env.evaluate(model); e["step"] = step; hist.append(e)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = Env(seed=0)
    b = env.pretrain()
    print("base", b, flush=True)
    LRS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    STEPS = 1500
    jobs = []
    if args.exp == "main":  # paper replication + Q1 (large data)
        for m in ["sft1", "sft2", "oracle", "oracle_soft", "self", "grpo", "reinforce10"]:
            for lr in LRS:
                jobs.append(dict(method=m, lr=lr))
        for lr in LRS:
            jobs.append(dict(method="grpo", lr=lr, kl_coef=0.1, tag="grpo_kl"))
            jobs.append(dict(method="self", lr=lr, K=8, tag="self_k8"))
    elif args.exp == "small":  # Q1: small prompt set, many epochs (memorisation regime, like multi-epoch LLM SFT)
        for m in ["sft1", "oracle", "oracle_soft", "self", "grpo", "reinforce10"]:
            for lr in LRS:
                jobs.append(dict(method=m, lr=lr, n_ft=2000, steps=3000))
        for lr in LRS:
            jobs.append(dict(method="self", lr=lr, K=8, n_ft=2000, steps=3000, tag="self_k8"))
    elif args.exp == "noise":  # Q2
        for p in [0.0, 0.1, 0.2, 0.3, 0.4]:
            for m in ["sft1", "oracle", "self", "grpo"]:
                for lr in LRS:
                    jobs.append(dict(method=m, lr=lr, noise=p, tag=f"{m}_n{p}"))
    elif args.exp == "mix":  # Q3
        for mx in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5]:
            for kind in ["gt", "distill"]:
                if mx == 0 and kind == "distill":
                    continue
                for lr in LRS:
                    jobs.append(dict(method="sft1", lr=lr, mix=mx, mix_kind=kind, tag=f"sft1_mix{mx}_{kind}"))
        for lr in LRS:
            jobs.append(dict(method="grpo", lr=lr, tag="grpo"))
    out = open(f"{args.out}/{args.exp}.jsonl", "a")
    t0 = time.time()
    for j, job in enumerate(jobs):
        for s in range(args.seeds):
            kw = dict(job); tag = kw.pop("tag", kw["method"])
            kw.setdefault("steps", STEPS)
            h = train(env, seed=1000 + s, **kw)
            out.write(json.dumps(dict(tag=tag, seed=s, cfg=job, base=b, hist=h)) + "\n"); out.flush()
        print(f"[{args.exp}] {j+1}/{len(jobs)} {tag} lr={job['lr']} final={h[-1]} t={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
