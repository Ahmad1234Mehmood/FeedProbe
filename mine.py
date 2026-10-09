"""Metrics, subgroup discovery (own implementation, WRAcc), held-out check, permutation test, figures."""
import json, sys, itertools, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

LOG = sys.argv[1] if len(sys.argv) > 1 else "logs.json"
BUBBLE = 0.7          # feed is a "bubble" if one topic has >= 70% of the 10 items
rng = np.random.default_rng(0)
d = json.load(open(LOG))
import os
if os.path.exists("logs_explore.json"):                      # second batch: exploration mitigation
    e = json.load(open("logs_explore.json"))
    for k in d: d[k] = d[k] + e[k]
imp = pd.DataFrame(d["impressions"], columns=["sid", "step", "pos", "aid", "cat"])
clk = pd.DataFrame(d["clicks"], columns=["sid", "step", "aid", "cat", "dwell"])
ses = pd.DataFrame(d["sessions"]).set_index("sid")

rows = []
for sid, g in imp.groupby("sid"):
    c = clk[clk.sid == sid]
    interest = ses.loc[sid, "interest"]
    for step, f in g.groupby("step"):
        share = f.cat.value_counts(normalize=True)
        prev = c[c.step < step].sort_values("step")
        last3 = prev.cat.tail(3).tolist()
        rows.append(dict(sid=sid, step=step, dom=share.iloc[0], interest_share=(f.cat == interest).mean(),
                         entropy=-(share * np.log2(share)).sum(),
                         prev_clicks=len(prev), streak3=len(last3) == 3 and len(set(last3)) == 1))
df = pd.DataFrame(rows).merge(ses.reset_index(), on="sid")
df["bubble"] = df.dom >= BUBBLE
df["step_bin"] = pd.cut(df.step, [0, 5, 10, 15, 20, 25, 30], labels=["01-05", "06-10", "11-15", "16-20", "21-25", "26-30"]).astype(str)
cr = df.prev_clicks / (df.step - 1).clip(lower=1)
df["click_rate_prev"] = pd.cut(cr, [-1, 0.5, 1.5, 99], labels=["<=0.5/feed", "0.5-1.5/feed", ">1.5/feed"]).astype(str)
df["streak3"] = df.streak3.map({True: "last3clicks_same_topic", False: "no_streak"})
df.to_csv("feed_rows.csv", index=False)

T = int(df.step.max())
def ttb(g):
    b = g.sort_values("step").bubble.values
    for i in range(len(b) - 1):
        if b[i] and b[i + 1]: return i + 1
    return np.nan
t = df.groupby("sid").apply(ttb, include_groups=False).rename("ttb").to_frame().join(ses)
t["reached"] = t.ttb.notna(); t["ttb_c"] = t.ttb.fillna(T + 1)
summ = t.groupby(["behavior", "rec"]).agg(n=("reached", "size"), reached=("reached", "mean"), median_ttb=("ttb_c", "median"))
summ.round(2).to_csv("summary_time_to_bubble.csv"); print(summ.round(2).to_string())
br = df[df.step >= 3].groupby(["behavior", "rec"]).bubble.mean().round(3).rename("bubble_rate_steps3plus")
br.to_csv("summary_bubble_rate.csv"); print(br.to_string())
last = df[df.step > T - 5].groupby(["behavior", "rec"]).agg(dom_share=("dom", "mean"), interest_share=("interest_share", "mean"), entropy=("entropy", "mean"))
last.round(3).to_csv("summary_last5_feeds.csv"); print(last.round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for a, b in zip(ax, ["focused", "curious", "random_clicker"]):
    for r, col in zip(["random", "content", "lsa_fast", "content_mmr", "content_explore"], ["#888", "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"]):
        m = df[(df.behavior == b) & (df.rec == r)].groupby("step").dom.mean()
        a.plot(m.index, m.values, label=r, color=col, lw=2)
    a.axhline(BUBBLE, ls=":", c="k"); a.set_title(b); a.set_xlabel("step (feed number)")
ax[0].set_ylabel("share of main topic in feed"); ax[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.savefig("fig_topic_share.png", dpi=150); plt.close()

feats = ["rec", "interest", "behavior", "dwell", "step_bin", "streak3", "click_rate_prev"]
class Rule:
    """A conjunction of  feature == value  conditions."""
    def __init__(self, conds): self.conds = conds
    def covers(self, data): 
        m = np.ones(len(data), bool)
        for f, v in self.conds: m &= (data[f] == v).values
        return m
    def __str__(self): return " AND ".join(f"{f}={v}" for f, v in self.conds)

def mine(data, k=8, depth=3, min_sup=None, redundancy=0.9):
    """Exhaustive subgroup discovery, quality = WRAcc = P(sg) * (P(target|sg) - P(target))."""
    n = len(data); min_sup = min_sup or max(30, int(0.01 * n)); y = data.bubble.values; p0 = y.mean()
    sel = {(f, v): (data[f] == v).values for f in feats for v in data[f].unique()}
    cand = []
    for d_ in range(1, depth + 1):
        for combo in itertools.combinations(feats, d_):
            for vals in itertools.product(*[data[f].unique() for f in combo]):
                m = np.ones(n, bool)
                for f, v in zip(combo, vals): m &= sel[(f, v)]
                s_ = m.sum()
                if s_ < min_sup: continue
                cand.append((s_ / n * (y[m].mean() - p0), Rule(list(zip(combo, vals))), m))
    cand.sort(key=lambda c: -c[0]); out = []
    for q, r, m in cand:                       # drop near-duplicate rules (same rows covered)
        if all((m & m2).sum() / (m | m2).sum() < redundancy for _, _, m2 in out): out.append((q, r, m))
        if len(out) == k: break
    return out

def table(res, data):
    return pd.DataFrame([dict(quality=q, rule=str(r), size=int(m.sum()), bubble_rate=data.bubble[m].mean(),
                              base_rate=data.bubble.mean(), lift=data.bubble[m].mean() / data.bubble.mean()) for q, r, m in res])

res = mine(df); top = table(res, df)
sids = np.array(df.sid.unique()); rng.shuffle(sids); A, B = set(sids[: len(sids) // 2]), set(sids[len(sids) // 2:])
dA, dB = df[df.sid.isin(A)], df[df.sid.isin(B)]
resA = mine(dA)
out = []
for q, r, m in resA:
    mask = r.covers(dB)
    out.append(dict(rule=str(r), wracc_A=round(q, 4), bubble_rate_A=round(dA.bubble[m].mean(), 3), support_B=int(mask.sum()),
                    bubble_rate_B=round(dB.bubble[mask].mean(), 3) if mask.any() else None, base_rate_B=round(dB.bubble.mean(), 3),
                    lift_B=round(dB.bubble[mask].mean() / dB.bubble.mean(), 2) if mask.any() else None))
val = pd.DataFrame(out); val.to_csv("subgroups_heldout.csv", index=False); print(val.to_string())
top.round(4).to_csv("subgroups_all_data.csv", index=False); print(top.round(3).to_string())

real = top.quality.iloc[0]
piv = df.sort_values(["sid", "step"]); S = piv.sid.unique()
tgt = {s: g.bubble.values for s, g in piv.groupby("sid")}
null = []
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 40
for _ in range(NPERM):
    perm = rng.permutation(len(S)); p = piv.copy()
    p["bubble"] = np.concatenate([tgt[S[j]] if len(tgt[S[j]]) == len(g) else g.bubble.values
                                  for j, (s, g) in zip(perm, piv.groupby("sid"))])
    null.append(mine(p, k=1)[0][0])
pval = (1 + sum(n >= real for n in null)) / (1 + len(null))
print(f"best WRAcc real={real:.4f} null max={max(null):.4f} p={pval:.3f}")
json.dump(dict(best_wracc=float(real), null_mean=float(np.mean(null)), null_max=float(max(null)), perms=NPERM, p_value=float(pval),
               n_sessions=int(len(S)), n_rows=int(len(df))), open("permutation.json", "w"))
