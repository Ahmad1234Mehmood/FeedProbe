import json, sys
import pandas as pd
from recommenders import load_corpus

WORDS = ["war", "killed", "attack", "bomb", "dead", "death", "terror", "crisis", "violence", "hostage",
         "suicide", "murder", "shooting", "explosion", "troops", "soldiers", "victims", "disaster"]

df = load_corpus()
df["sensitive"] = df.text.str.lower().str.contains(r"\b(?:" + "|".join(WORDS) + r")\b")
print("Sensitive articles in the corpus:", round(df.sensitive.mean(), 3))
print(df.groupby("cat").sensitive.mean().round(3).to_string())

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "logs.json"))
e = json.load(open("logs_explore.json"))
imp = pd.DataFrame(d["impressions"] + e["impressions"], columns=["sid", "step", "pos", "aid", "cat"])
ses = pd.DataFrame(d["sessions"] + e["sessions"])
imp["sensitive"] = df.sensitive.values[imp.aid.values]
imp = imp.merge(ses, on="sid")

late = imp[imp.step > 10]
table = late.groupby(["interest", "rec"]).sensitive.mean().unstack().round(3)
print("\nShare of sensitive articles in feeds 11 to 25")
print(table.to_string())
table.to_csv("risk_share_by_interest_and_rec.csv")

summary = late.groupby("rec").sensitive.mean().round(3)
print("\nAll personas")
print(summary.to_string())
summary.to_csv("risk_share_by_rec.csv")
