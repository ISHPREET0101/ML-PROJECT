# RetailPulse AI — Customer Segmentation & Revenue Intelligence

An end-to-end machine learning project built from **250,000 retail orders**, **40,000 customers**, and **2,000 products**.

The project converts relational retail data into actionable customer segments using RFM and behavioral feature engineering, objective clustering-model comparison, interpretable customer personas, and a supervised deployment model.

## Project highlights

- Relational data validation across customers, products, and sales
- Exploratory analysis with business-focused visualizations
- Responsible exclusion of PII and leakage-prone source totals
- Comparison of K-Means, Gaussian Mixture, and BIRCH across 12 configurations
- Data-driven customer personas and segment-specific actions
- Deployment classifier with **98.33% holdout accuracy** and **0.987 macro-F1**
- Exported customer assignments, profiles, comparison evidence, and trained model bundle
- Fully executed notebook with all results embedded

## Main notebook

Open [`Retail_Customer_Intelligence_ML_Project.ipynb`](Retail_Customer_Intelligence_ML_Project.ipynb).

## Repository structure

```text
.
├── archive/                       # add the three source CSV files locally
├── outputs/
│   ├── model_comparison.csv
│   ├── retail_segmentation_bundle.joblib
│   └── segment_profiles.csv
├── Retail_Customer_Intelligence_ML_Project.ipynb
├── requirements.txt
└── README.md
```

## Run locally

The raw dataset is intentionally excluded from GitHub. Before running the notebook,
create an `archive` directory and place these files inside it:

- `customers.csv`
- `products.csv`
- `sales.csv`

Running the notebook also creates `outputs/customer_segments.csv`. This row-level
artifact remains local and is intentionally excluded from the public repository.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Retail_Customer_Intelligence_ML_Project.ipynb
```

## Modeling note

The clustering metrics measure geometric separation, while the supervised accuracy measures fidelity to the selected segmentation model. Neither should be interpreted as causal campaign lift. The recommended next step is a randomized segment-level campaign with holdout groups.
