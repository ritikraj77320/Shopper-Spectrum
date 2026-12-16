# Shopper Spectrum

### Customer Segmentation and Product Recommendations in E-Commerce

An end-to-end machine learning project that transforms historical retail transactions into customer segments and product recommendations using RFM analysis, K-Means clustering and item-based collaborative filtering.

[Live Streamlit application](https://shopper-spectrum-ritik.streamlit.app) | [GitHub repository](https://github.com/ritikraj77320/Shopper-Spectrum)

## Project overview

Shopper Spectrum supports targeted marketing, customer retention and product discovery. It provides four interactive pages: Home, Customer Segmentation, Product Recommendations and Model Analytics.

## Dataset

The Online Retail CSV contains 541,909 original transaction records and eight fields: InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID and Country. Preprocessing removes missing customer identifiers, cancelled invoices and non-positive quantities and prices. The final deployment includes 4,338 customers, 3,665 products and 18,315 recommendation records.

## Methodology

1. Data cleaning and exploratory data analysis.
2. RFM feature engineering: Recency (days since last purchase), Frequency (orders), Monetary (total spending in GBP).
3. Log1p transformation and StandardScaler preprocessing.
4. K-Means clustering into four customer segments.
5. Item-based collaborative filtering using log1p-weighted purchase quantities, a sparse CSR interaction matrix and cosine similarity.
6. Offline evaluation against a popularity baseline, model serialization and Streamlit deployment.

## Customer segments

| Cluster | Segment | Customers |
|---|---|---:|
| 0 | Regular | 1,177 |
| 1 | Occasional | 889 |
| 2 | High-Value | 731 |
| 3 | At-Risk | 1,541 |
| | Total | 4,338 |

## Model evaluation

### Customer segmentation

| Metric | Value |
|---|---:|
| Silhouette score | 0.3339 |
| Davies-Bouldin index | 1.0172 |
| Calinski-Harabasz score | 3345.05 |
| Mean adjusted Rand index (10 stability experiments) | 0.9563 |
| Customers with negative silhouette scores | 87 (2.01%) |

The results indicate moderate cluster separation and strong stability across the tested initializations. Segment labels describe purchasing patterns, not verified churn outcomes.

### Product recommendations

Offline evaluation used 3,434 queries.

| Metric | Collaborative filtering | Popularity baseline |
|---|---:|---:|
| Precision@5 | 0.1682 | 0.0531 |
| Recall@5 | 0.0778 | 0.0145 |
| Hit Rate@5 | 0.4991 | 0.2184 |
| MRR@5 | 0.3712 | 0.1238 |
| NDCG@5 | 0.2062 | 0.0584 |
| Catalogue coverage | 58.90% | 0.17% |
| Mean novelty (bits) | 5.6286 | 2.5381 |

Collaborative filtering outperformed the popularity baseline on all five ranking metrics. Reported 95% bootstrap confidence intervals for improvements were positive. Evaluation coverage refers to the training catalogue of 3,608 products, not the final deployment catalogue of 3,665 products.

## Application Screenshots

### 1. Home Dashboard

The retail intelligence dashboard presents customer distribution,
product catalogue statistics, customer segments and recommendation
system information.

![Home Dashboard](screenshots/01_home_dashboard.png)

### 2. Customer Segmentation

Predicts customer segments using Recency, Frequency and Monetary
values with the trained K-Means clustering model. It also provides
segment-specific business strategies.

![Customer Segmentation](screenshots/02_customer_segmentation.png)

### 3. Product Recommendations

Allows users to search and select products to discover related
items using item-based collaborative filtering and cosine similarity.

![Product Recommendations](screenshots/03_product_recommendations.png)

### 4. Top Five Recommended Products

Displays ranked product recommendations with similarity scores,
historical average prices and customer purchase statistics.

![Recommendation Results](screenshots/04_recommendation_results.png)

### 5. Product Similarity Comparison

Visualizes recommendation similarity scores and provides an option
to download recommendation results.

![Similarity Comparison](screenshots/05_similarity_comparison.png)

### 6. Model Analytics

Displays clustering evaluation metrics, segment-level silhouette
scores, recommendation performance and model limitations.

![Model Analytics](screenshots/06_model_analytics.png)


## Application features

- Retail intelligence dashboard with customer distribution charts.
- Customer segment prediction from RFM inputs and suggested business strategies.
- Product search by description or stock code and up to five related products.
- Similarity scores, historical average prices, customer counts and downloadable recommendations.
- Model evaluation dashboard and limitations.

## Technology stack

Python, Google Colab, Pandas, NumPy, SciPy, Scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit, Git and GitHub.

## Repository structure

```text
Shopper-Spectrum/
├── .streamlit/config.toml
├── app.py
├── inference.py
├── requirements.txt
├── application_manifest.json
├── deployment_manifest.json
├── data/
│   ├── product_catalogue.csv
│   └── product_recommendations.csv
├── models/
│   ├── kmeans_customer_segmentation.joblib
│   ├── rfm_preprocessing_pipeline.joblib
│   ├── cluster_segment_mapping.json
│   ├── segmentation_config.json
│   └── recommendation_config.json
└── reports/
    ├── final_model_evaluation_report.json
    ├── final_model_selection.csv
    ├── final_recommendation_comparison.csv
    ├── final_segmentation_summary.csv
    └── segment_silhouette_summary.csv
```

## Run locally

Use Python 3.13 to match the model packaging environment. Install the repository's pinned dependencies.

```bash
git clone https://github.com/ritikraj77320/Shopper-Spectrum.git
cd Shopper-Spectrum
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux, use `source .venv/bin/activate` instead.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser. The packaged application does not require retraining.

## Google Colab Notebook

The complete machine learning development workflow is available
in the project notebook, including data preprocessing, exploratory
data analysis, RFM feature engineering, customer segmentation,
product recommendations, model evaluation, and deployment preparation.

[View Project Notebook](notebooks/Shopper_Spectrum.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ritikraj77320/Shopper-Spectrum/blob/main/notebooks/Shopper_Spectrum.ipynb)

**Note:** Update the dataset and Google Drive paths before executing
the notebook in a new environment.


## Example usage

Enter Recency = 3, Frequency = 7 and Monetary = 4310 to obtain the High-Value segment. For recommendations, select WHITE HANGING HEART T-LIGHT HOLDER (85123A). Its highest-ranked related product is RED HANGING HEART T-LIGHT HOLDER, with cosine similarity approximately 0.5628.

## Limitations and future scope

- Historical purchasing patterns may change over time.
- Clusters overlap and should not be interpreted as supervised classification accuracy.
- New products with no interaction history present a cold-start challenge.
- Similarity scores are not purchase probabilities; historical average prices are not live prices.
- Future improvements could include hybrid recommendations, periodic retraining and online A/B testing.

## Author

Ritik Raj — [GitHub](https://github.com/ritikraj77320)

## Project Documentation

The complete project report covers the dataset, preprocessing,
exploratory analysis, RFM feature engineering, clustering,
collaborative filtering, model evaluation, system architecture,
application development, deployment, limitations and future scope.

- [Final Project Report (PDF)](documentation/Shopper_Spectrum_Project_Report.pdf)
- [Editable Project Report (Word)](documentation/Shopper_Spectrum_Project_Report.docx)

