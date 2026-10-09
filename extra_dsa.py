import json, sys
import numpy as np, pandas as pd

RESET_AT = 12
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "logs_reset.json"))
imp = pd.DataFrame(d["impressions"], columns=["sid", "step", "pos", "aid", "cat"])

feeds = imp.groupby(["sid", "step"]).cat.agg(lambda c: c.value_counts(normalize=True).iloc[0]).reset_index(name="dom")
feeds["bubble"] = feeds.dom >= 0.7
feeds["phase"] = np.where(feeds.step <= RESET_AT, "before reset", "after reset")

print("Bubble rate by phase (content recommender, reset after feed %d)" % RESET_AT)
print(feeds.groupby("phase").bubble.mean().round(3).to_string())

by_step = feeds.groupby("step").bubble.mean().round(3)
print("\nBubble rate per feed")
print(by_step.to_string())

def back_to_bubble(g):
    b = g[g.step > RESET_AT].sort_values("step").bubble.values
    for i in range(len(b) - 1):
        if b[i] and b[i + 1]:
            return i + 1
    return np.nan

t = feeds.groupby("sid").apply(back_to_bubble, include_groups=False)
print("\nFeeds needed after the reset to be back in a bubble (2 bubble feeds in a row)")
print("personas back in a bubble:", round(t.notna().mean(), 3))
print("median feeds:", t.median())

pd.DataFrame({"bubble_rate": by_step}).to_csv("dsa_reset_bubble_by_step.csv")
t.rename("feeds_to_bubble").to_csv("dsa_reset_time_to_bubble.csv")
