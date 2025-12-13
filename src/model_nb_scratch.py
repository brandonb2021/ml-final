
# src/model_nb_scratch.py
import numpy as np
from scipy import sparse
from time import perf_counter

from preprocess import load_and_split
from eval_utils import summarize, plot_confmat

class MultinomialNBFromScratch:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        assert sparse.isspmatrix_csr(X), "Use CSR sparse matrix."
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_log_prior_ = np.log(counts / counts.sum())
        V = X.shape[1]
        self.feature_log_prob_ = np.zeros((len(self.classes_), V))
        for ci, c in enumerate(self.classes_):
            rows = X[y==c]
            class_counts = np.asarray(rows.sum(axis=0)).ravel()
            smoothed = (class_counts + self.alpha) / (class_counts.sum() + self.alpha * V)
            self.feature_log_prob_[ci] = np.log(smoothed)
        return self

    def predict(self, X):
        assert sparse.isspmatrix_csr(X), "Use CSR sparse matrix."
        preds = np.empty(X.shape[0], dtype=self.classes_.dtype)
        for i in range(X.shape[0]):
            row = X.getrow(i)
            idx, data = row.indices, row.data
            scores = self.class_log_prior_ + (self.feature_log_prob_[:, idx] * data).sum(axis=1)
            preds[i] = self.classes_[np.argmax(scores)]
        return preds

def time_fit_predict(model, X_train, y_train, X_eval):
    t0 = perf_counter(); model.fit(X_train, y_train); t_fit = perf_counter()-t0
    t1 = perf_counter(); y_hat = model.predict(X_eval); t_pred = perf_counter()-t1
    return y_hat, t_fit, t_pred


def run_default_experiment(data_path="../data/raw/sms_spam.tsv", alpha=1.0):
    """
    Convenience runner so `python src/model_nb_scratch.py` prints metrics and saves confusion matrices.
    """
    splits = load_and_split(data_path, use_tfidf=False, ngram=(1, 1))
    nb = MultinomialNBFromScratch(alpha=alpha)

    y_dev, t_fit, t_pred = time_fit_predict(nb, splits.X_train, splits.y_train, splits.X_dev)
    m_dev = summarize(splits.y_dev, y_dev, "NB-from-scratch (dev)")
    plot_confmat(splits.y_dev, y_dev, outpath="../reports/figures/nb_confmat_dev.png", title="NB (dev)")

    y_test = nb.predict(splits.X_test)
    m_test = summarize(splits.y_test, y_test, "NB-from-scratch (test)")
    plot_confmat(splits.y_test, y_test, outpath="../reports/figures/nb_confmat_test.png", title="NB (test)")

    print(f"Times: fit={t_fit:.4f}s  predict_dev={t_pred:.4f}s")
    print("Dev metrics:", m_dev)
    print("Test metrics:", m_test)


if __name__ == "__main__":
    run_default_experiment()
