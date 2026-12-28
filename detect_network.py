"""Coordinated-template ("pink slime") network detection.

Pipeline: load articles -> mask entities and numbers -> pairwise similarity
features (raw TF-IDF, masked TF-IDF, POS-skeleton TF-IDF, stylometry, max peer
similarity) -> Random Forest predicts whether a pair belongs to the same
template network -> connected components give candidate clusters.

Run from the project root:

    python -m src.detect_network
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from src.features import STYLE_KEYS, stylometric_vector
from src.preprocess import extract_pos_skeleton, mask_entities_and_numbers

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "sample_news_articles.csv"
MODEL_PATH = ROOT / "models" / "forensics_clf.joblib"
RESULTS_DIR = ROOT / "results"

AUTHENTIC = "authentic"
RANDOM_STATE = 42
PAIR_DECISION_THRESHOLD = 0.5
APP_OVERLAP_THRESHOLD = 0.65  # the Streamlit app's "High Structural Overlap" cut-off

FEATURE_COLUMNS = [
    "raw_sim", "masked_sim", "pos_sim", "template_gain", "max_peer_min", "max_peer_max",
] + [f"style_diff_{key}" for key in STYLE_KEYS]
METRICS = ("precision", "recall", "f1", "accuracy")


# ---------------------------------------------------------------- vectorizers
# The app imports these factories so the live tabs and the trained model use
# identical settings.

def raw_vectorizer():
    return TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b")


def lexical_vectorizer():
    # Stopwords are deliberately kept: transition words form the template's backbone.
    return TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\[[a-z]+\]|\b\w+\b")


def pos_vectorizer():
    return TfidfVectorizer(ngram_range=(2, 4), token_pattern=r"\S+", lowercase=False)


# ---------------------------------------------------------------- data

def prepare_frame(df):
    """Add the masked text and POS skeleton columns used by every later step."""
    df = df.copy()
    df["text"] = df["text"].fillna("")
    df["masked"] = df["text"].map(mask_entities_and_numbers)
    df["skeleton"] = df["text"].map(extract_pos_skeleton)
    return df.reset_index(drop=True)


def load_articles(path=DEFAULT_DATA):
    df = pd.read_csv(path)
    missing = {"article_id", "outlet", "title", "text", "family"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    df["title"] = df["title"].fillna("")
    df["label"] = (df["family"] != AUTHENTIC).astype(int)
    return prepare_frame(df)


def fit_vectorizers(df):
    return {
        "raw": raw_vectorizer().fit(df["text"]),
        "masked": lexical_vectorizer().fit(df["masked"]),
        "pos": pos_vectorizer().fit(df["skeleton"]),
    }


# ---------------------------------------------------------------- features

def pair_feature_table(df, vecs):
    """One row per unordered article pair, with similarity and style features."""
    if len(df) < 2:
        raise ValueError("need at least two articles to compare")
    sims = {
        "raw": cosine_similarity(vecs["raw"].transform(df["text"])),
        "masked": cosine_similarity(vecs["masked"].transform(df["masked"])),
        "pos": cosine_similarity(vecs["pos"].transform(df["skeleton"])),
    }
    style = np.array([stylometric_vector(t) for t in df["text"]], dtype=float)

    # Max peer similarity: how close each article is to its nearest neighbour.
    peer = sims["masked"].copy()
    np.fill_diagonal(peer, -np.inf)
    max_peer = peer.max(axis=1)

    ids = df["article_id"].tolist()
    families = df["family"].tolist()
    rows = []
    for i, j in combinations(range(len(df)), 2):
        row = {
            "article_a": ids[i],
            "article_b": ids[j],
            "family_a": families[i],
            "family_b": families[j],
            "raw_sim": float(sims["raw"][i, j]),
            "masked_sim": float(sims["masked"][i, j]),
            "pos_sim": float(sims["pos"][i, j]),
            "template_gain": float(sims["masked"][i, j] - sims["raw"][i, j]),
            "max_peer_min": float(min(max_peer[i], max_peer[j])),
            "max_peer_max": float(max(max_peer[i], max_peer[j])),
            "label": int(families[i] == families[j] and families[i] != AUTHENTIC),
        }
        for k, key in enumerate(STYLE_KEYS):
            row[f"style_diff_{key}"] = float(abs(style[i, k] - style[j, k]))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- model

def make_classifier():
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def _metrics(y_true, y_pred):
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def evaluate(df, n_repeats=20, test_size=0.3):
    """Article-level hold-out evaluation, repeated over random splits.

    Each split fits the vectorizers on the training articles only, then scores
    every pair among the held-out articles. Splitting by article (not by pair)
    avoids the leakage a pair-level split would cause.
    """
    records = []
    indices = np.arange(len(df))
    for seed in range(n_repeats):
        tr, te = train_test_split(
            indices, test_size=test_size, stratify=df["family"], random_state=seed
        )
        train_df = df.iloc[tr].reset_index(drop=True)
        test_df = df.iloc[te].reset_index(drop=True)
        vecs = fit_vectorizers(train_df)
        train_pairs = pair_feature_table(train_df, vecs)
        test_pairs = pair_feature_table(test_df, vecs)
        if train_pairs["label"].sum() == 0 or test_pairs["label"].sum() == 0:
            continue

        clf = make_classifier().fit(train_pairs[FEATURE_COLUMNS], train_pairs["label"])
        y = test_pairs["label"].to_numpy()
        predictions = {
            "random_forest": (clf.predict_proba(test_pairs[FEATURE_COLUMNS])[:, 1]
                              >= PAIR_DECISION_THRESHOLD).astype(int),
            "rule_masked_sim_gt_0.65": (test_pairs["masked_sim"]
                                        > APP_OVERLAP_THRESHOLD).astype(int).to_numpy(),
            "rule_raw_sim_gt_0.65": (test_pairs["raw_sim"]
                                     > APP_OVERLAP_THRESHOLD).astype(int).to_numpy(),
        }
        for name, pred in predictions.items():
            records.append({"seed": seed, "method": name, **_metrics(y, pred)})

    if not records:
        raise RuntimeError("no split had positive pairs; add more template articles")
    cv_df = pd.DataFrame(records)
    summary = cv_df.groupby("method")[list(METRICS)].mean().round(3)
    return cv_df, summary


def fit_full(df):
    """Fit vectorizers and classifier on every article and score every pair."""
    vecs = fit_vectorizers(df)
    pairs = pair_feature_table(df, vecs)
    clf = make_classifier().fit(pairs[FEATURE_COLUMNS], pairs["label"])
    pairs["probability"] = clf.predict_proba(pairs[FEATURE_COLUMNS])[:, 1]
    pairs["predicted_same_network"] = (pairs["probability"] >= PAIR_DECISION_THRESHOLD).astype(int)
    bundle = {
        "classifier": clf,
        "vectorizers": vecs,
        "feature_columns": FEATURE_COLUMNS,
        "style_keys": list(STYLE_KEYS),
        "decision_threshold": PAIR_DECISION_THRESHOLD,
    }
    return bundle, pairs


def score_articles(df, bundle):
    """Score all pairs in a new batch of articles with a saved bundle.

    Max-peer features are computed within the batch, so score a batch of
    related articles together rather than one pair at a time.
    """
    df = prepare_frame(df)
    if "family" not in df.columns:
        df["family"] = "unlabelled"  # only the unused "label" column depends on it
    pairs = pair_feature_table(df, bundle["vectorizers"])
    pairs["probability"] = bundle["classifier"].predict_proba(
        pairs[bundle["feature_columns"]]
    )[:, 1]
    return pairs


# ---------------------------------------------------------------- outputs

def find_clusters(article_ids, pairs, threshold=PAIR_DECISION_THRESHOLD):
    """Connected components of pairs scored at or above ``threshold``."""
    parent = {a: a for a in article_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    linked = pairs[pairs["probability"] >= threshold]
    for a, b in zip(linked["article_a"], linked["article_b"]):
        parent[find(a)] = find(b)

    groups = {}
    for a in article_ids:
        groups.setdefault(find(a), []).append(a)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def ablation_table(pairs):
    """Mean raw vs entity-masked similarity for each kind of article pair."""
    def category(row):
        a, b = row["family_a"], row["family_b"]
        if a == AUTHENTIC and b == AUTHENTIC:
            return "authentic vs authentic"
        if a == AUTHENTIC or b == AUTHENTIC:
            return "template vs authentic"
        if a == b:
            return "same template network"
        return "different template networks"

    labelled = pairs.assign(category=pairs.apply(category, axis=1))
    table = labelled.groupby("category").agg(
        pairs=("masked_sim", "size"),
        mean_raw_sim=("raw_sim", "mean"),
        mean_masked_sim=("masked_sim", "mean"),
        mean_template_gain=("template_gain", "mean"),
    )
    return table.round(3).reset_index()


def save_outputs(df, bundle, pairs, cv_df, cv_summary, out_dir=RESULTS_DIR, model_path=MODEL_PATH):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(bundle, model_path)

    pairs.round(4).to_csv(out_dir / "pair_scores.csv", index=False)

    clusters = find_clusters(df["article_id"].tolist(), pairs)
    lookup = df.set_index("article_id")
    cluster_rows = []
    for cid, members in enumerate(clusters, start=1):
        for aid in members:
            cluster_rows.append({
                "cluster_id": cid,
                "cluster_size": len(members),
                "article_id": aid,
                "outlet": lookup.at[aid, "outlet"],
                "title": lookup.at[aid, "title"],
                "known_family": lookup.at[aid, "family"],
            })
    pd.DataFrame(cluster_rows).to_csv(out_dir / "detected_clusters.csv", index=False)

    ablation_table(pairs).to_csv(out_dir / "ablation.csv", index=False)
    cv_df.round(4).to_csv(out_dir / "evaluation_by_split.csv", index=False)

    summary = {
        "articles": int(len(df)),
        "template_articles": int((df["family"] != AUTHENTIC).sum()),
        "pairs": int(len(pairs)),
        "clusters_found": len(clusters),
        "in_sample_pair_metrics": _metrics(pairs["label"], pairs["predicted_same_network"]),
        "held_out_mean_metrics": {
            method: {m: float(row[m]) for m in METRICS}
            for method, row in cv_summary.iterrows()
        },
        "held_out_splits": int(cv_df["seed"].nunique()),
    }
    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and run the template-network detector.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="labelled articles CSV")
    parser.add_argument("--repeats", type=int, default=20, help="held-out evaluation splits")
    args = parser.parse_args(argv)

    df = load_articles(args.data)
    cv_df, cv_summary = evaluate(df, n_repeats=args.repeats)
    bundle, pairs = fit_full(df)
    summary = save_outputs(df, bundle, pairs, cv_df, cv_summary)

    print(f"Articles: {summary['articles']} ({summary['template_articles']} template)")
    print(f"Pairs: {summary['pairs']}  clusters found: {summary['clusters_found']}")
    print("Held-out mean metrics:")
    print(cv_summary.to_string())
    print("Model saved to", MODEL_PATH)
    print("Results written to", RESULTS_DIR)


if __name__ == "__main__":
    main()
