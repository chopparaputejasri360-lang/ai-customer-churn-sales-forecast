# AI-Powered Customer Churn & Sales Forecast Dashboard

A professional **Data Analytics + Business Analytics + AI/ML** portfolio project that forecasts retail sales, predicts customer churn risk, and converts model outputs into retention and revenue recommendations.

> The dataset is synthetic and created for learning/portfolio use. It contains 3,000 retail orders and 1,800 customer profiles with realistic Indian cities, categories, channels, discounts, returns and seasonal demand.

## Live Dashboard

GitHub Pages dashboard: `index.html` in this repository.

## Business Problems Solved

1. What revenue can the business expect in the next three months?
2. Which customers are most likely to churn?
3. How much historical revenue is exposed to high churn risk?
4. Which customer behaviours influence churn most?
5. Which categories and regions drive revenue and profit?
6. What retention and planning actions should the business take?

## AI / Machine Learning Approach

- **Sales forecasting:** ridge-regularised linear regression using trend and monthly seasonality.
- **Churn prediction:** logistic regression trained on recency, frequency, revenue, profit, discounts, returns, ratings, category breadth, channel breadth and average order value.
- **Validation:** hold-out test set with accuracy, precision, recall, F1-score, ROC-AUC and forecast MAPE.
- **Explainability:** ranked model coefficients show the strongest churn drivers.

## Tools & Skills

Python, Pandas, NumPy, Matplotlib, SQL, SQLite, machine learning, KPI design, customer segmentation, data visualisation, business recommendations and HTML/CSS dashboard development.

## How to Run

```bash
pip install -r requirements.txt
python src/analysis.py
```

Then open `index.html` in a browser.

## Project Structure

```text
ai-customer-churn-sales-forecast/
├── index.html                         # live dashboard
├── dashboard.html                     # dashboard copy
├── data/retail_sales.csv              # 3,000 synthetic orders
├── data/customer_churn.csv            # 1,800 synthetic customer profiles
├── src/analysis.py                    # cleaning, ML models, SQL, charts, dashboard
├── sql/queries.sql                    # business SQL queries
├── reports/                           # forecasts, risk scores, metrics, charts, SQLite DB
├── docs/project_report.md             # method, findings and recommendations
├── docs/interview_questions.md        # interview preparation
├── docs/resume_bullets.md             # resume-ready project lines
├── notebooks/exploration.ipynb        # exploratory analysis notebook
└── tests/test_analysis_outputs.py     # output validation checks
```

## Key Outputs

- `reports/sales_forecast.csv` — next-three-month revenue forecast
- `reports/customer_churn_risk.csv` — customer-level churn probability and risk segment
- `reports/risk_segments.csv` — customers and revenue exposure by risk level
- `reports/churn_feature_importance.csv` — ranked churn drivers
- `reports/model_metrics.json` — forecast and churn-model performance
- `reports/analytics.db` — SQLite database with orders, customer risk and SQL outputs
- `reports/*.png` — dashboard charts

## Resume Value

This project demonstrates the complete analytics workflow: business problem framing, data cleaning, SQL analysis, predictive modelling, model validation, visualisation, live dashboard delivery and decision-focused recommendations.
