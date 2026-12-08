-- =====================================================
-- PROJECT: CUSTOMER CHURN PREDICTION
-- DATABASE: Customer_Churn_DB
-- FILE: 01_Basic_and_Churn_Analysis.sql
-- =====================================================

USE Customer_Churn_DB;
GO

-- =====================================================
-- 1. DISPLAY ALL RECORDS
-- =====================================================

SELECT *
FROM dbo.Telco_Churn;


-- =====================================================
-- 2. DISPLAY FIRST 10 RECORDS
-- =====================================================

SELECT TOP 10 *
FROM dbo.Telco_Churn;


-- =====================================================
-- 3. COUNT TOTAL CUSTOMERS
-- =====================================================

SELECT
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn;


-- =====================================================
-- 4. COUNT DISTINCT CUSTOMERS
-- =====================================================

SELECT
    COUNT(DISTINCT customerID) AS Unique_Customers
FROM dbo.Telco_Churn;


-- =====================================================
-- 5. CHECK TABLE STRUCTURE
-- =====================================================

SELECT
    COLUMN_NAME,
    DATA_TYPE,
    CHARACTER_MAXIMUM_LENGTH
FROM INFORMATION_SCHEMA.COLUMNS
WHERE TABLE_NAME = 'Telco_Churn';


-- =====================================================
-- 6. CHECK DUPLICATE CUSTOMERS
-- =====================================================

SELECT
    customerID,
    COUNT(*) AS Duplicate_Count
FROM dbo.Telco_Churn
GROUP BY customerID
HAVING COUNT(*) > 1;


-- =====================================================
-- 7. CHECK NULL VALUES
-- =====================================================

SELECT
    COUNT(*) AS Total_Rows,
    COUNT(customerID) AS Non_Null_CustomerID,
    COUNT(tenure) AS Non_Null_Tenure,
    COUNT(MonthlyCharges) AS Non_Null_MonthlyCharges,
    COUNT(TotalCharges) AS Non_Null_TotalCharges
FROM dbo.Telco_Churn;


-- =====================================================
-- 8. CHURN AND NON-CHURN CUSTOMERS
-- =====================================================

SELECT
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY Churn;


-- =====================================================
-- 9. CHURN PERCENTAGE
-- =====================================================

SELECT
    Churn,
    COUNT(*) AS Total_Customers,

    ROUND(
        COUNT(*) * 100.0 /
        (SELECT COUNT(*) FROM dbo.Telco_Churn),
        2
    ) AS Churn_Percentage

FROM dbo.Telco_Churn
GROUP BY Churn;


-- =====================================================
-- 10. CHURN BY GENDER
-- =====================================================

SELECT
    gender,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY gender, Churn
ORDER BY gender, Churn;


-- =====================================================
-- 11. CHURN BY SENIOR CITIZEN
-- =====================================================

SELECT
    SeniorCitizen,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY SeniorCitizen, Churn
ORDER BY SeniorCitizen;


-- =====================================================
-- 12. CHURN BY CONTRACT TYPE
-- =====================================================

SELECT
    Contract,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY Contract, Churn
ORDER BY Contract;


-- =====================================================
-- 13. CHURN BY INTERNET SERVICE
-- =====================================================

SELECT
    InternetService,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY InternetService, Churn
ORDER BY InternetService;


-- =====================================================
-- 14. CHURN BY PAYMENT METHOD
-- =====================================================

SELECT
    PaymentMethod,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY PaymentMethod, Churn
ORDER BY PaymentMethod;


-- =====================================================
-- 15. CHURN BY PAPERLESS BILLING
-- =====================================================

SELECT
    PaperlessBilling,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY PaperlessBilling, Churn
ORDER BY PaperlessBilling;


-- =====================================================
-- 16. CHURN BY PARTNER
-- =====================================================

SELECT
    Partner,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY Partner, Churn;


-- =====================================================
-- 17. CHURN BY DEPENDENTS
-- =====================================================

SELECT
    Dependents,
    Churn,
    COUNT(*) AS Total_Customers
FROM dbo.Telco_Churn
GROUP BY Dependents, Churn;


-- =====================================================
-- 18. CUSTOMERS WITH MONTH-TO-MONTH CONTRACT
-- =====================================================

SELECT *
FROM dbo.Telco_Churn
WHERE Contract = 'Month-to-month';


-- =====================================================
-- 19. DISPLAY ALL CHURNED CUSTOMERS
-- =====================================================

SELECT
    customerID,
    gender,
    tenure,
    Contract,
    MonthlyCharges,
    Churn
FROM dbo.Telco_Churn
WHERE Churn = 1;


-- =====================================================
-- 20. DISPLAY TOP 10 CUSTOMERS BY TENURE
-- =====================================================

SELECT TOP 10
    customerID,
    tenure,
    MonthlyCharges,
    Churn
FROM dbo.Telco_Churn
ORDER BY tenure DESC;


-- =====================================================
-- END OF FILE 1
-- =====================================================