"""Corpus + 4 recommenders (random control, content-based, fast-adapting LSA, diversity re-ranked)."""
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import scipy.sparse as sp

CLASSES = {1: "World", 2: "Sports", 3: "Business", 4: "SciTech"}
RECS = ["random", "content", "lsa_fast", "content_mmr", "content_explore"]


def load_corpus(path="data/train.csv", per_class=5000, seed=0):
    df = pd.read_csv(path, header=None, names=["label", "title", "desc"])
    df = df.groupby("label").sample(per_class, random_state=seed).reset_index(drop=True)
    df["cat"] = df["label"].map(CLASSES)
    df["text"] = df["title"].str.strip() + ". " + df["desc"].fillna("").str.replace("\\", " ", regex=False)
    return df


class Engine:
    def __init__(self, df, seed=0):
        self.df = df
        self.n = len(df)
        tf = TfidfVectorizer(stop_words="english", max_features=20000, sublinear_tf=True, min_df=3)
        self.X = tf.fit_transform(df["text"]).tocsr()                     # unit-norm rows
        svd = TruncatedSVD(100, random_state=seed)
        self.Z = normalize(svd.fit_transform(self.X))                    # dense LSA, unit rows
        self.cats = df["cat"].values

    def new_state(self):
        return {"p_sp": None, "p_ls": np.zeros(self.Z.shape[1]), "seen": set(), "nclick": 0}

    def update(self, st, aid, w):
        x = self.X[aid]
        st["p_sp"] = x * w if st["p_sp"] is None else st["p_sp"] + x * w
        st["p_ls"] = 0.7 * st["p_ls"] + w * self.Z[aid]
        st["nclick"] += 1

    def _random(self, st, rng, k):
        pool = rng.choice(self.n, size=k * 5, replace=False)
        return [int(a) for a in pool if a not in st["seen"]][:k]

    def recommend(self, rec, st, rng, k=10):
        if rec == "random" or st["nclick"] == 0:        # cold start = random for everybody
            out = self._random(st, rng, k)
        else:
            if rec == "lsa_fast":
                s = self.Z @ st["p_ls"]
            else:
                s = np.asarray(self.X.dot(st["p_sp"].T).todense()).ravel()
            s[list(st["seen"])] = -1e9
            if rec == "content_explore":                  # mitigation: 3 of 10 slots are random articles
                top7 = [int(a) for a in np.argsort(-s)[:7]]
                st["seen"].update(top7)
                out = top7 + self._random(st, rng, 3)
            elif rec == "content_mmr":
                cand = np.argsort(-s)[:50]
                out = self._mmr(cand, s[cand], k, lam=0.7)
            else:
                out = [int(a) for a in np.argsort(-s)[:k]]
        st["seen"].update(out)
        return out

    def _mmr(self, cand, rel, k, lam):
        C = self.X[cand]
        S = (C @ C.T).toarray()
        rel = rel / (rel.max() + 1e-9)
        chosen = [int(np.argmax(rel))]
        while len(chosen) < k:
            mx = S[:, chosen].max(axis=1)
            score = lam * rel - (1 - lam) * mx
            score[chosen] = -1e9
            chosen.append(int(np.argmax(score)))
        return [int(cand[i]) for i in chosen]
