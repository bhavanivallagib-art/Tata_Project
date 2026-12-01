SELECT COUNT(*) AS total_subscribers
FROM subscribers;
SELECT city, COUNT(*) AS  total_subscribers
FROM subscribers
GROUP BY city
ORDER By total_subscribers DESC;
SELECT COUNT(*) AS churned_subscribers
FROM subscribers
WHERE churned = 1;
SELECT status, SUM(amount_inr) AS total_recharge_amount
FROM recharges
GROUP BY status;
