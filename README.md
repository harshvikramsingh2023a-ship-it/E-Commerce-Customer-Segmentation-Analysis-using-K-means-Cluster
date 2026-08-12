# 🛒 E-Commerce Customer Segmentation: RFM Analysis & K-Means Clustering

This repository contains an end-to-end data analytics portfolio project demonstrating how to segment e-commerce customers into actionable marketing personas.

## 🎯 Problem Statement
In the competitive e-commerce landscape, treating all customers identically leads to inefficient marketing spend and lower retention rates. The goal of this project is to analyze historical transactional data to identify distinct customer segments based on their purchasing behavior. By understanding these segments, the business can shift from generic mass marketing to targeted, personalized campaigns that maximize Customer Lifetime Value (CLV) and reduce churn.

## 🔬 Methodology
The project leverages the **Online Retail II** dataset (from the UCI Machine Learning Repository), encompassing two years of transactional data (Dec 2009 - Dec 2011) for a UK-based online retailer.

The end-to-end analytical pipeline includes:
1. **Data Cleaning**: Handling missing customer IDs, removing cancelled orders, dropping duplicates, and filtering out negative/zero quantities and prices.
2. **RFM Calculation**: Calculating behavioral metrics for 5,878 unique customers:
   - **Recency (R)**: Days since the last purchase.
   - **Frequency (F)**: Total number of unique invoices.
   - **Monetary (M)**: Total spend per customer.
3. **Preprocessing**: Applying logarithmic transformations (`np.log1p`) to correct severe right-skewness, followed by standard scaling (`StandardScaler`).
4. **Clustering & Evaluation**: Utilizing the **Elbow Method** and **Silhouette Scores** to determine the optimal number of clusters ($k=4$). Validated against a Hierarchical Clustering dendrogram.
5. **Modeling & Profiling**: Fitting the **K-Means** algorithm and translating statistical cluster centroids into strategic business personas. 

## 📊 Key Findings

The clustering algorithm successfully identified 4 distinct customer personas from the 5,878 unique customers:

| Persona | % of Customers | % of Total Revenue | Avg Recency | Avg Frequency | Avg Monetary |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Champions** | 20.35% | 73.87% | 28 days | 19.3 orders | $10,731 |
| **Loyal Customers** | 24.82% | 16.36% | 230 days | 5.1 orders | $1,948 |
| **New / Recent Buyers** | 21.27% | 6.17% | 28 days | 3.1 orders | $857 |
| **At Risk / Hibernating** | 33.57% | 3.60% | 395 days | 1.4 orders | $317 |

* **Insight 1**: The **Champions** segment follows the Pareto Principle closely—making up just ~20% of the customer base but driving nearly **74% of total revenue**.
* **Insight 2**: The **At Risk / Hibernating** segment is the largest group by volume (~34%) but contributes marginally to revenue (3.6%), indicating a high historic churn rate after initial purchases.

## 💡 Strategic Marketing Recommendations

Based on the behavioral profiles of each segment, I recommend the following targeted interventions:

### 1. Champions 🏆
* **Action**: Implement an exclusive VIP tier or Loyalty Program offering early access to new products, free expedited shipping, and personalized rewards.
* **Objective**: Retention and advocacy. Do not over-discount, as they are already highly engaged.
* **KPI to Track**: Customer Lifetime Value (CLV) & Net Promoter Score (NPS).

### 2. Loyal Customers 🤝
* **Action**: Launch automated cross-sell/upsell campaigns recommending products complementary to their previous purchases. Offer volume-based discounts.
* **Objective**: Increase Average Order Value (AOV) and transition them into the Champions tier.
* **KPI to Track**: Cross-Sell Conversion Rate & Average Order Value (AOV).

### 3. New / Recent Buyers 👋
* **Action**: Trigger a structured onboarding email sequence welcoming them to the brand, combined with a time-sensitive discount (e.g., "15% off your second order within 14 days").
* **Objective**: Drive the crucial second purchase and establish a buying habit.
* **KPI to Track**: 30-Day Second Order Repurchase Rate.

### 4. At Risk / Hibernating ⚠️
* **Action**: Deploy aggressive win-back campaigns. Send personalized "We miss you" emails featuring significant threshold discounts (e.g., "$20 off your next order of $50+").
* **Objective**: Reactivate dormant users before they churn permanently.
* **KPI to Track**: Win-Back Reactivation Rate.

## 🛠️ Project Structure

- `data_loader.py`: Ingestion script handling automated downloading, merging of annual sheets, and rigorous data cleaning.
- `rfm_segmentation.py`: Core machine learning pipeline performing RFM extraction, log transformation, K-Means clustering, and generating PCA/3D scatter visualizations.
- `customer_segmentation_notebook.ipynb`: An interactive, well-commented Jupyter Notebook perfect for step-by-step review of the analysis.
- `*.png`: Exported publication-quality charts (Elbow curves, Dendrograms, 3D/2D Projections, Profile Bar Charts).
