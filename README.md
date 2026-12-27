# Credit risk prediction and customer segmentation

Final project for the *Essential Machine Learning for Data-driven Decisions* course (UPC–BSC AI Factory). The case study focuses on Ralet, a fictional bank that wants to estimate customers' probability of default in the following month and identify financial behaviour profiles for more targeted risk monitoring.

## Data and methodology

The [Default of Credit Card Clients dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) contains 30,000 Taiwanese credit card customers and their payment history from April to September 2005. The binary target records default in the following month. The original source is the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).

- Exploratory analysis and feature engineering: 19 financial variables reduced to nine interpretable features reflecting credit utilization, payment intensity and repayment delays.
- Classification: Logistic Regression and Random Forest, with stratified 80/20 train/test splitting and three-fold cross-validation to minimize the Brier score.
- Clustering: K-Means and DBSCAN, using standardized financial features. PCA is used for visualization, not for fitting the clusters.

## Results

| Classification metric (test set) | Logistic Regression | Random Forest |
| --- | ---: | ---: |
| Accuracy | 81.6% | 81.9% |
| Precision | 66.1% | 66.7% |
| Recall | 34.4% | 36.3% |
| F1 score | 0.452 | 0.470 |
| ROC-AUC | 0.749 | 0.775 |
| Brier score | 0.141 | 0.135 |

Random Forest achieved the best probability prediction performance among the tested models. K-Means identified three customer profiles, including a segment with persistent repayment difficulties (58.4% observed default rate within the training segment). Its silhouette score was 0.327. DBSCAN assigned 64.49% of training customers to noise, limiting its usefulness for comprehensive segmentation.

The recommended combination is Random Forest for individual risk estimates and K-Means for customer profiling. This is an educational proof of concept: low recall at the default threshold, imperfect cluster separation and the age/geography of the data limit real-world applicability.

## Files and reproduction

- [`credit_risk_and_customer_segmentation.ipynb`](./credit_risk_and_customer_segmentation.ipynb): original project notebook, including saved results and visualizations.
- [`project_report.docx`](./project_report.docx): original written report and business conclusions.

Open the notebook in Google Colab, download the dataset CSV from the Kaggle link above, rename it `Credit_Card.csv`, upload it when prompted, and run the notebook cells in order. The notebook uses Python, pandas, NumPy, Matplotlib, seaborn and scikit-learn.

Dataset attribution: Yeh, I.-C. (2009), *Default of Credit Card Clients*, UCI Machine Learning Repository, https://doi.org/10.24432/C55S3H.
