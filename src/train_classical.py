"""Fit TF-IDF + ridge, tune on sessions 61–68, and evaluate sessions 69–77."""
import json
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from common import ROOT, load_panel, country_mean, metrics

def main():
    d = load_panel(); train=d[d.split.eq("train")]; val=d[d.split.eq("validation")]; test=d[d.split.eq("test")]
    print(f"train={len(train)} validation={len(val)} test={len(test)}")
    baseline = {s: metrics(f.alignment, country_mean(train, f)) for s,f in [("validation",val),("test",test)]}
    vec = TfidfVectorizer(ngram_range=(1,2), min_df=3, max_features=100000, sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    x_train=vec.fit_transform(train.text); x_val=vec.transform(val.text); x_test=vec.transform(test.text)
    best = None
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        model=Ridge(alpha=alpha)
        model.fit(x_train, train.alignment)
        score=metrics(val.alignment, model.predict(x_val))
        print("validation alpha", alpha, score)
        key=(score["spearman_rho"] if np.isfinite(score["spearman_rho"]) else -2, -score["mae"])
        if best is None or key > best[0]: best=(key,alpha,model)
    _, alpha, model=best
    results={"split":{"train_sessions":"1-60","validation_sessions":"61-68","test_planned_sessions":"69-77","test_observed_sessions":"69-74 (vote source ends at session 74)"},"baseline":baseline,"ridge_alpha":alpha,"ridge":{}}
    for name, frame, x in [("validation",val,x_val),("test",test,x_test)]:
        results["ridge"][name]=metrics(frame.alignment, model.predict(x))
    results["ridge"]["test"]["rho_gain_vs_country_mean"] = results["ridge"]["test"]["spearman_rho"] - baseline["test"]["spearman_rho"]
    (ROOT/"results").mkdir(exist_ok=True)
    joblib.dump({"vectorizer":vec,"ridge":model}, ROOT/"results"/"tfidf_ridge.joblib")
    with open(ROOT/"results"/"classical_metrics.json","w") as f: json.dump(results,f,indent=2,allow_nan=True)
    print(json.dumps(results,indent=2,allow_nan=True))
if __name__ == "__main__": main()
