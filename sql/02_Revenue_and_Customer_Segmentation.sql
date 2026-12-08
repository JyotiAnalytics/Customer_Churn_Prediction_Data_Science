-- =====================================================
-- PROJECT: CUSTOMER CHURN PREDICTION
-- DATABASE: Customer_Churn_DB
-- FILE: 02_Revenue_and_Customer_Segmentation.sql
-- =====================================================

USE Customer_Churn_DB;
GO

-- =====================================================
-- 1. TOTAL MONTHLY REVENUE
-- =====================================================

SELECT
    SUM(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges))
    AS Total_Monthly_Revenue
FROM dbo.Telco_Churn;


-- =====================================================
-- 2. AVERAGE MONTHLY CHARGES
-- =====================================================

SELECT
    AVG(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges))
    AS Average_Monthly_Charges
FROM dbo.Telco_Churn;


-- =====================================================
-- 3. AVERAGE MONTHLY CHARGES BY CHURN
-- =====================================================

SELECT
    Churn,
    AVG(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges))
    AS Average_Monthly_Charges
FROM dbo.Telco_Churn
GROUP BY Churn;


-- =====================================================
-- 4. TOTAL CHARGES BY CHURN
-- =====================================================

SELECT
    Churn,
    SUM(TRY_CONVERT(DECIMAL(10,2), TotalCharges))
    AS Total_Revenue
FROM dbo.Telco_Churn
GROUP BY Churn;


-- =====================================================
-- 5. MAXIMUM MONTHLY CHARGES
-- =====================================================

SELECT
    MAX(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges))
    AS Maximum_Monthly_Charges
FROM dbo.Telco_Churn;


-- =====================================================
-- 6. MINIMUM MONTHLY CHARGES
-- =====================================================

SELECT
    MIN(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges))
    AS Minimum_Monthly_Charges
FROM dbo.Telco_Churn;


-- =====================================================
-- 7. CUSTOMERS WITH HIGH MONTHLY CHARGES
-- =====================================================

SELECT
    customerID,
    MonthlyCharges,
    Churn
FROM dbo.Telco_Churn
WHERE TRY_CONVERT(DECIMAL(10,2), MonthlyCharges) > 100
ORDER BY TRY_CONVERT(DECIMAL(10,2), MonthlyCharges) DESC;


-- =====================================================
-- 8. REVENUE BY CONTRACT TYPE
-- =====================================================

SELECT
    Contract,

    COUNT(*) AS Total_Customers,

    SUM(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges))
    AS Total_Monthly_Revenue,

    AVG(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges))
    AS Average_Monthly_Charges

FROM dbo.Telco_Churn
GROUP BY Contract
ORDER BY Total_Monthly_Revenue DESC;


-- =====================================================
-- 9. REVENUE BY INTERNET SERVICE
-- =====================================================

SELECT
    InternetService,

    COUNT(*) AS Total_Customers,

    SUM(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges))
    AS Total_Revenue

FROM dbo.Telco_Churn
GROUP BY InternetService;


-- =====================================================
-- 10. CUSTOMER TENURE SEGMENTATION
-- =====================================================

SELECT
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE 'Above 48 Months'
    END AS Tenure_Group,

    COUNT(*) AS Total_Customers

FROM dbo.Telco_Churn

GROUP BY
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE 'Above 48 Months'
    END

ORDER BY MIN(tenure);


-- =====================================================
-- 11. CHURN BY TENURE GROUP
-- =====================================================

SELECT
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE 'Above 48 Months'
    END AS Tenure_Group,

    Churn,

    COUNT(*) AS Total_Customers

FROM dbo.Telco_Churn

GROUP BY
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE 'Above 48 Months'
    END,
    Churn

ORDER BY MIN(tenure), Churn;


-- =====================================================
-- 12. CHURN RATE BY CONTRACT
-- =====================================================

SELECT
    Contract,

    COUNT(*) AS Total_Customers,

    SUM(
        CASE
            WHEN Churn = 1 THEN 1
            ELSE 0
        END
    ) AS Churned_Customers,

    ROUND(
        SUM(
            CASE
                WHEN Churn = 1 THEN 1.0
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS Churn_Rate

FROM dbo.Telco_Churn

GROUP BY Contract

ORDER BY Churn_Rate DESC;

-- =====================================================
-- 13. CHURN RATE BY PAYMENT METHOD
-- =====================================================
SELECT
    PaymentMethod,

    COUNT(*) AS Total_Customers,

    SUM(
        CASE
            WHEN Churn = 1 THEN 1
            ELSE 0
        END
    ) AS Churned_Customers,

    ROUND(
        SUM(
            CASE
                WHEN Churn = 1 THEN 1.0
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS Churn_Rate

FROM dbo.Telco_Churn

GROUP BY PaymentMethod

ORDER BY Churn_Rate DESC;

-- =====================================================
-- 14. CHURN RATE BY INTERNET SERVICE
-- =====================================================



SELECT
    InternetService,

    COUNT(*) AS Total_Customers,

    SUM(
        CASE
            WHEN Churn = 1 THEN 1
            ELSE 0
        END
    ) AS Churned_Customers,

    ROUND(
        SUM(
            CASE
                WHEN Churn = 1 THEN 1.0
                ELSE 0
            END
        ) * 100.0 / COUNT(*),
        2
    ) AS Churn_Rate

FROM dbo.Telco_Churn

GROUP BY InternetService

ORDER BY Churn_Rate DESC;
-- =====================================================
-- 15. CHURN BY ONLINE SECURITY
-- =====================================================

SELECT
    OnlineSecurity,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY OnlineSecurity, Churn
ORDER BY OnlineSecurity;


-- =====================================================
-- 16. CHURN BY TECH SUPPORT
-- =====================================================

SELECT
    TechSupport,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY TechSupport, Churn
ORDER BY TechSupport;


-- =====================================================
-- 17. CUSTOMERS WITH MULTIPLE SERVICES
-- =====================================================

SELECT
    customerID,
    PhoneService,
    MultipleLines,
    InternetService,
    OnlineSecurity,
    OnlineBackup,
    DeviceProtection,
    TechSupport,
    StreamingTV,
    StreamingMovies,
    Churn
FROM dbo.Telco_Churn
WHERE InternetService = 'Fiber optic';


-- =====================================================
-- 18. HIGH VALUE CUSTOMERS
-- =====================================================

SELECT
    customerID,
    tenure,
    MonthlyCharges,
    TotalCharges,
    Churn
FROM dbo.Telco_Churn
WHERE TRY_CONVERT(DECIMAL(10,2), TotalCharges) > 5000
ORDER BY TRY_CONVERT(DECIMAL(10,2), TotalCharges) DESC;


-- =====================================================
-- 19. CUSTOMERS WITH LOW TENURE AND HIGH CHARGES
-- =====================================================

SELECT
    customerID,
    tenure,
    MonthlyCharges,
    Contract,
    Churn
FROM dbo.Telco_Churn
WHERE tenure <= 12
AND TRY_CONVERT(DECIMAL(10,2), MonthlyCharges) > 70
ORDER BY MonthlyCharges DESC;


-- =====================================================
-- 20. BUSINESS INSIGHTS: CHURN SUMMARY
-- =====================================================

SELECT
    COUNT(*) AS Total_Customers,

    SUM(CASE WHEN Churn = 1 THEN 1 ELSE 0 END)
        AS Churned_Customers,

    SUM(CASE WHEN Churn = 0 THEN 1 ELSE 0 END)
        AS Retained_Customers,

    ROUND(
        SUM(CASE WHEN Churn = 1 THEN 1.0 ELSE 0 END)
        * 100.0 / COUNT(*),
        2
    ) AS Overall_Churn_Rate,

    ROUND(
        AVG(TRY_CONVERT(DECIMAL(10,2), MonthlyCharges)),
        2
    ) AS Average_Monthly_Charges

FROM dbo.Telco_Churn;


-- =====================================================
-- END OF FILE 2
-- =====================================================