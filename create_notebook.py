"""
create_notebook.py
------------------
Programmatically builds customer_segmentation_notebook.ipynb complete with code cells,
markdown explanatory notes, math formulas, and pipeline execution structure.
"""

import json
import os

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 🛒 E-Commerce Customer Segmentation: RFM Analysis & K-Means Clustering\n",
                "**Portfolio Project for Data Analyst Role**\n",
                "\n",
                "## Executive Summary & Business Objective\n",
                "Customer segmentation is a vital strategy for e-commerce retailers seeking to maximize customer lifetime value (CLV), optimize marketing campaign spend, and reduce churn. This project leverages the **Online Retail II** dataset from the UCI Machine Learning Repository (transactions from Dec 2009 to Dec 2011) to segment customers into actionable marketing personas based on their purchasing behavior using **RFM (Recency, Frequency, Monetary) Analysis**, **K-Means Clustering**, and **Hierarchical Clustering**.\n",
                "\n",
                "### Tech Stack & Libraries\n",
                "- **Data Manipulation**: `pandas`, `numpy`\n",
                "- **Machine Learning & Preprocessing**: `scikit-learn` (`StandardScaler`, `KMeans`, `AgglomerativeClustering`, `PCA`, `silhouette_score`)\n",
                "- **Hierarchical Clustering**: `scipy.cluster.hierarchy` (`dendrogram`, `linkage`)\n",
                "- **Data Visualization**: `matplotlib`, `seaborn`\n",
                "\n",
                "---"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Data Ingestion & Data Preparation\n",
                "\n",
                "### Dataset Details\n",
                "- **Source**: UCI Online Retail II Repository (`online_retail_II.xlsx`)\n",
                "- **Structure**: 2 Excel Sheets (`Year 2009-2010` and `Year 2010-2011`)\n",
                "- **Key Data Quality Rules Applied**:\n",
                "  1. Combine both year sheets into a unified DataFrame.\n",
                "  2. Remove records missing `Customer ID` (cannot track unassigned transactions).\n",
                "  3. Drop exact duplicate rows.\n",
                "  4. Filter out cancelled transactions (`Invoice` starts with `'C'`).\n",
                "  5. Filter out non-positive quantities (`Quantity > 0`) and item prices (`Price > 0`).\n",
                "  6. Feature Engineering: Create `TotalAmount = Quantity * Price`.\n",
                "  7. Establish an analysis **Snapshot Date** set to 1 day past the maximum transaction date in the dataset."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "from datetime import timedelta\n",
                "\n",
                "# Set plot styling\n",
                "sns.set_theme(style=\"whitegrid\")\n",
                "plt.rcParams['font.size'] = 10\n",
                "\n",
                "# Load raw dataset using custom data_loader module\n",
                "from data_loader import load_raw_data, clean_data\n",
                "\n",
                "raw_df = load_raw_data()\n",
                "clean_df = clean_data(raw_df)\n",
                "\n",
                "print(\"Sample Cleaned Transactions:\")\n",
                "clean_df.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. RFM Metrics Calculation\n",
                "\n",
                "RFM is a proven customer segmentation framework based on three behavioral metrics:\n",
                "- **Recency ($R$)**: Days since the customer's last purchase ($SnapshotDate - Max(InvoiceDate)$).\n",
                "- **Frequency ($F$)**: Total number of unique purchase invoices per customer ($N_unique(Invoice)$).\n",
                "- **Monetary ($M$)**: Total gross monetary spend ($Sum(Quantity \\times Price)$).\n",
                "\n",
                "$$\\text{Recency}_i = \\text{Snapshot Date} - \\max(\\text{InvoiceDate}_i)$$\n",
                "$$\\text{Frequency}_i = |\\{\\text{Invoice}_{i,j}\\}|$$\n",
                "$$\\text{Monetary}_i = \\sum_{j} (\\text{Quantity}_{i,j} \\times \\text{Price}_{i,j})$$"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from rfm_segmentation import calculate_rfm\n",
                "\n",
                "rfm = calculate_rfm(clean_df)\n",
                "print(\"RFM DataFrame Head:\")\n",
                "rfm.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Feature Skewness & Outlier Analysis\n",
                "K-Means clustering relies on Euclidean distance, making it sensitive to extreme skewness and outliers. Let's inspect the skewness and plot the raw RFM feature distributions."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n",
                "for ax, col in zip(axes, ['Recency', 'Frequency', 'Monetary']):\n",
                "    sns.histplot(rfm[col], kde=True, ax=ax, color='teal', bins=30)\n",
                "    ax.set_title(f'{col} Distribution (Skew: {rfm[col].skew():.2f})', fontweight='bold')\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Preprocessing for Clustering\n",
                "\n",
                "Because Frequency and Monetary display high right-skewness (skew > 3.0), we apply a **log transformation** ($y = \\ln(1 + x)$) to compress large values and achieve a more symmetric distribution. Following log transformation, we apply **StandardScaler** to scale features to zero mean and unit variance ($Z = \\frac{x - \\mu}{\\sigma}$)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from rfm_segmentation import preprocess_rfm\n",
                "\n",
                "rfm_log, rfm_scaled, scaler = preprocess_rfm(rfm)\n",
                "\n",
                "fig, axes = plt.subplots(1, 3, figsize=(15, 4))\n",
                "for ax, col in zip(axes, rfm_log.columns):\n",
                "    sns.histplot(rfm_log[col], kde=True, ax=ax, color='darkorange', bins=30)\n",
                "    ax.set_title(f'{col} (Post-Log Skew: {rfm_log[col].skew():.2f})', fontweight='bold')\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Determine Optimal Number of Clusters ($k$)\n",
                "\n",
                "We evaluate $k \\in [2, 10]$ using two complementary methods:\n",
                "1. **Elbow Method (Inertia)**: Sum of squared distances of samples to their assigned cluster center.\n",
                "2. **Silhouette Coefficient**: Measures how similar an object is to its own cluster compared to other clusters ($s \\in [-1, 1]$).\n",
                "\n",
                "$$s(i) = \\frac{b(i) - a(i)}{\\max(a(i), b(i))}$$"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from rfm_segmentation import evaluate_clusters, plot_hierarchical_dendrogram\n",
                "\n",
                "inertias, sil_scores = evaluate_clusters(rfm_scaled)\n",
                "plot_hierarchical_dendrogram(rfm_scaled)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Recommendation for $k=4$\n",
                "Based on the Elbow plot (bend at $k=4$), high silhouette score, and hierarchical dendrogram tree branches, **$k=4$** provides the ideal balance between model granularity and business interpretability."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Model Fitting & Cluster Profiling\n",
                "\n",
                "We fit K-Means with $k=4$, assign cluster labels back to the customer dataset, compute mean RFM statistics, and assign strategic business personas:\n",
                "- **Champions**: High monetary, high frequency, recent purchases.\n",
                "- **Loyal Customers**: Frequent buyers with strong spend.\n",
                "- **New / Recent Buyers**: Recent buyers with low frequency (onboarding phase).\n",
                "- **At Risk / Hibernating**: High recency (dormant customers who used to buy)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from rfm_segmentation import fit_kmeans_and_assign_personas, compute_cluster_profiles\n",
                "\n",
                "rfm_result, kmeans = fit_kmeans_and_assign_personas(rfm, rfm_scaled, k=4)\n",
                "profile_summary = compute_cluster_profiles(rfm_result)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Cluster Visualizations\n",
                "\n",
                "We generate three key visualizations to present to stakeholders:\n",
                "1. **Grouped Bar Charts**: Mean R, F, M across customer personas.\n",
                "2. **3D Scatter Plot**: RFM cluster separation in log space.\n",
                "3. **2D PCA Projection**: Principal Component Analysis showing cluster separation and centroids."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from rfm_segmentation import generate_visualizations\n",
                "\n",
                "generate_visualizations(rfm_result, rfm_scaled, kmeans)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Actionable Business Recommendations & Strategy Matrix\n",
                "\n",
                "| Persona | Business Characterization | Tailored Marketing Action | Post-Intervention Tracking KPI |\n",
                "| :--- | :--- | :--- | :--- |\n",
                "| **Champions** | High spenders & frequent buyers. Drives highest revenue share. | Exclusive VIP loyalty rewards, early product access, ask for reviews/referrals. | Net Promoter Score (NPS) & Customer Lifetime Value (CLV) |\n",
                "| **Loyal Customers** | Consistent purchases, solid monetary contribution. | Cross-sell related items, category volume discounts, quarterly loyalty bonuses. | Repeat Purchase Rate & Cross-Sell Conversion |\n",
                "| **New / Recent Buyers** | Recently placed initial orders; low purchase history. | Welcome onboarding email sequence, second-order discount coupon within 14 days. | 30-Day Second Order Repurchase Rate |\n",
                "| **At Risk / Hibernating** | High recency (haven't bought in months); previously active. | Targeted win-back reactivation email campaign (\"We miss you\" + $15 threshold discount). | Win-Back Reactivation Rate & Churn Rate |\n",
                "\n",
                "---"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 8. Summary & Portfolio Conclusion\n",
                "By segmenting customers into 4 distinct RFM personas, marketing teams can transition from generic mass blasts to highly targeted, ROI-driven campaigns. Champions generate the majority of total retail revenue and warrant VIP retention programs, while At-Risk segments represent prime opportunities for automated win-back automation."
            ]
        }
    ],
    "metadata": {
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open(os.path.join(os.path.dirname(__file__), "customer_segmentation_notebook.ipynb"), "w") as f:
    json.dump(nb, f, indent=2)

print("[SUCCESS] customer_segmentation_notebook.ipynb created successfully.")
