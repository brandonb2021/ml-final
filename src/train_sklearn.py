
# src/train_sklearn.py
from preprocess import load_and_split
from eval_utils import summarize, plot_confmat
from time import perf_counter
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

def fit_eval(model, splits, name):
    t0 = perf_counter(); model.fit(splits.X_train, splits.y_train); t_fit = perf_counter()-t0
    t1 = perf_counter(); y_dev = model.predict(splits.X_dev); t_pred = perf_counter()-t1
    m_dev = summarize(splits.y_dev, y_dev, f"{name} (dev)")
    plot_confmat(splits.y_dev, y_dev, outpath=f"../reports/figures/{name}_confmat_dev.png", title=f"{name} (dev)")
    y_test = model.predict(splits.X_test)
    m_test = summarize(splits.y_test, y_test, f"{name} (test)")
    plot_confmat(splits.y_test, y_test, outpath=f"../reports/figures/{name}_confmat_test.png", title=f"{name} (test)")
    print(f"{name} times: fit={t_fit:.4f}s  predict_dev={t_pred:.4f}s")
    return {"dev": m_dev, "test": m_test}

def main():
    # Linear SVM with TF-IDF bigrams
    splits_tfidf = load_and_split("../data/raw/sms_spam.tsv", use_tfidf=True, ngram=(1,2))
    svm = LinearSVC(C=1.0)
    res_svm = fit_eval(svm, splits_tfidf, "LinearSVC")

    # Random Forest prefers counts
    splits_counts = load_and_split("../data/raw/sms_spam.tsv", use_tfidf=False, ngram=(1,2))
    rf = RandomForestClassifier(n_estimators=500, max_depth=None, n_jobs=-1, random_state=42)
    res_rf = fit_eval(rf, splits_counts, "RandomForest")

    print("SVM:", res_svm)
    print("RF:", res_rf)

if __name__ == "__main__":
    main()
