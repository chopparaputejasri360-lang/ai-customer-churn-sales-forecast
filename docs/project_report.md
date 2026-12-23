# Project Report

## Objective
Forecast retail revenue and identify customers at risk of churn so the business can plan inventory, campaigns and retention offers.

## Method
Orders were cleaned and aggregated monthly for forecasting. Customer features were built from behaviour before a 90-day observation window; customers with no later purchase were labelled churned. Logistic regression produced churn probabilities, while trend-and-seasonality regression produced a three-month sales forecast.

## Recommendations
- Contact high-risk, high-revenue customers first with relevant retention offers.
- Refresh forecasts monthly and compare predicted versus actual revenue.
- Reduce return and low-rating drivers before relying on deeper discounts.
- Use category and regional performance to guide inventory and marketing spend.

## Limitations
The dataset is synthetic. Real deployment would require longer customer history, campaign data, product margins, external seasonality and ongoing model monitoring.
