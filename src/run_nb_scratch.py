
# src/run_nb_scratch.py
from preprocess import load_and_split
from model_nb_scratch import MultinomialNBFromScratch, time_fit_predict
from eval_utils import summarize, plot_confmat

def main():
    # Use CountVectorizer unigrams for NB
    splits = load_and_split("../data/raw/sms_spam.tsv", use_tfidf=False, ngram=(1,1))
    nb = MultinomialNBFromScratch(alpha=1.0)

    # dev
    y_hat_dev, t_fit, t_pred = time_fit_predict(nb, splits.X_train, splits.y_train, splits.X_dev)
    metrics_dev = summarize(splits.y_dev, y_hat_dev, "NB-from-scratch (dev)")
    plot_confmat(splits.y_dev, y_hat_dev, outpath="../reports/figures/nb_confmat_dev.png", title="NB (dev)")

    # test
    y_hat_test = nb.predict(splits.X_test)
    metrics_test = summarize(splits.y_test, y_hat_test, "NB-from-scratch (test)")
    plot_confmat(splits.y_test, y_hat_test, outpath="../reports/figures/nb_confmat_test.png", title="NB (test)")

    print(f"Times: fit={t_fit:.4f}s  predict_dev={t_pred:.4f}s")
    print("Dev metrics:", metrics_dev)
    print("Test metrics:", metrics_test)

if __name__ == "__main__":
    main()
