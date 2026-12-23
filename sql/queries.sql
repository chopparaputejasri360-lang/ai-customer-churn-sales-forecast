-- Top customers by historical revenue and churn risk
SELECT customer_id, ROUND(revenue, 2) AS revenue,
       ROUND(churn_probability, 4) AS churn_probability
FROM customer_risk
ORDER BY revenue DESC
LIMIT 10;

-- Revenue exposure by churn-risk segment
SELECT risk_segment, COUNT(*) AS customers,
       ROUND(SUM(revenue), 2) AS revenue
FROM customer_risk
GROUP BY risk_segment;

-- Monthly revenue trend
SELECT substr(order_date, 1, 7) AS month, COUNT(*) AS orders,
       ROUND(SUM(revenue), 2) AS revenue
FROM orders
GROUP BY month
ORDER BY month;
