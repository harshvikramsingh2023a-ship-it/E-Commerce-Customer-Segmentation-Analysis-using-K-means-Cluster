"""
rfm_segmentation.py
-------------------
End-to-End Customer Segmentation using RFM Analysis and K-Means / Hierarchical Clustering.

Performs:
1. RFM calculation & distribution metrics
2. Log transformation & Standard Scaling
3. Elbow Method & Silhouette Score analysis
4. Hierarchical Clustering (Dendrogram) & K-Means fitting
5. Cluster profiling, business persona mapping, and revenue breakdown
6. Visualization: Bar charts, 3D scatter plot, and 2D PCA projection
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

# Import custom data loader
from data_loader import load_raw_data, clean_data

# Set styling for publication-quality charts
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

def calculate_rfm(df):
    """
    Computes Recency, Frequency, and Monetary (RFM) values per customer.
    Snapshot date is set to 1 day after the latest transaction in the dataset.
    """
    print("\n--- 1. CALCULATING RFM METRICS ---")
    snapshot_date = df['InvoiceDate'].max() + timedelta(days=1)
    print(f"Dataset Latest Transaction Date: {df['InvoiceDate'].max().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Analysis Snapshot Date: {snapshot_date.strftime('%Y-%m-%d %H:%M:%S')}")

    rfm = df.groupby('Customer ID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days, # Recency
        'Invoice': 'nunique',                                     # Frequency
        'TotalAmount': 'sum'                                     # Monetary
    }).reset_index()

    rfm.rename(columns={
        'InvoiceDate': 'Recency',
        'Invoice': 'Frequency',
        'TotalAmount': 'Monetary'
    }, inplace=True)

    # Sanity check: drop non-positive Monetary if any rounding anomalies occurred
    rfm = rfm[rfm['Monetary'] > 0].copy()

    print(f"Calculated RFM for {len(rfm):,} unique customers.")
    print("\nRFM Table Summary Statistics:")
    print(rfm.describe().round(2))
    
    print("\nFeature Skewness Check (Raw):")
    for col in ['Recency', 'Frequency', 'Monetary']:
        print(f"  {col}: {rfm[col].skew():.2f}")
        
    return rfm

def preprocess_rfm(rfm):
    """
    Preprocesses RFM features:
    1. Log transformation (log1p) to reduce right skewness
    2. Standardization (StandardScaler) for equal feature weighting
    """
    print("\n--- 2. PREPROCESSING FOR CLUSTERING ---")
    rfm_log = rfm[['Recency', 'Frequency', 'Monetary']].apply(np.log1p)
    rfm_log.columns = ['Recency_Log', 'Frequency_Log', 'Monetary_Log']
    
    print("Feature Skewness Check (Post Log-Transformation):")
    for col in rfm_log.columns:
        print(f"  {col}: {rfm_log[col].skew():.2f}")

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)
    rfm_scaled_df = pd.DataFrame(rfm_scaled, columns=['Recency_Scaled', 'Frequency_Scaled', 'Monetary_Scaled'])
    
    return rfm_log, rfm_scaled_df, scaler

def evaluate_clusters(rfm_scaled):
    """
    Evaluates optimal number of clusters k using Elbow Method (Inertia)
    and Silhouette Scores for k = 2..10.
    Generates and saves evaluation plot.
    """
    print("\n--- 3. CLUSTER EVALUATION (ELBOW & SILHOUETTE) ---")
    k_range = range(2, 11)
    inertias = []
    silhouette_scores = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(rfm_scaled)
        inertias.append(kmeans.inertia_)
        sil_score = silhouette_score(rfm_scaled, kmeans.labels_)
        silhouette_scores.append(sil_score)
        print(f"  k={k:2d} | Inertia: {kmeans.inertia_:10.2f} | Silhouette Score: {sil_score:.4f}")

    # Plot Elbow and Silhouette curves
    fig, ax1 = plt.subplots(figsize=(10, 5))

    color = '#1f77b4'
    ax1.set_xlabel('Number of Clusters (k)', fontweight='bold')
    ax1.set_ylabel('Inertia (Sum of Squared Errors)', color=color, fontweight='bold')
    ax1.plot(k_range, inertias, marker='o', color=color, linewidth=2, label='Inertia (Elbow)')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xticks(k_range)

    ax2 = ax1.twinx()
    color = '#ff7f0e'
    ax2.set_ylabel('Silhouette Score', color=color, fontweight='bold')
    ax2.plot(k_range, silhouette_scores, marker='s', color=color, linewidth=2, linestyle='--', label='Silhouette Score')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('K-Means Cluster Evaluation: Elbow Method & Silhouette Scores', fontsize=14, fontweight='bold', pad=15)
    fig.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "rfm_clustering_elbow_silhouette.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[SAVED] Elbow & Silhouette evaluation plot -> {plot_path}")

    return inertias, silhouette_scores

def plot_hierarchical_dendrogram(rfm_scaled):
    """
    Fits Hierarchical Agglomerative Clustering and renders dendrogram.
    """
    print("\n--- 4. HIERARCHICAL CLUSTERING & DENDROGRAM ---")
    # Take sample if dataset is large to maintain readable dendrogram
    sample_size = min(500, len(rfm_scaled))
    np.random.seed(42)
    sample_indices = np.random.choice(len(rfm_scaled), size=sample_size, replace=False)
    scaled_sample = rfm_scaled.iloc[sample_indices]

    linked = linkage(scaled_sample, method='ward')

    plt.figure(figsize=(12, 6))
    dendrogram(
        linked,
        orientation='top',
        distance_sort='descending',
        show_leaf_counts=True,
        truncate_mode='lastp',
        p=30,
        leaf_rotation=90.,
        leaf_font_size=10.
    )
    plt.title('Hierarchical Clustering Dendrogram (Ward Linkage)', fontsize=14, fontweight='bold')
    plt.xlabel('Cluster Size / Sample Index', fontweight='bold')
    plt.ylabel('Euclidean Distance', fontweight='bold')
    plt.tight_layout()
    plot_path = os.path.join(OUTPUT_DIR, "rfm_dendrogram.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[SAVED] Hierarchical Dendrogram -> {plot_path}")

def fit_kmeans_and_assign_personas(rfm, rfm_scaled, k=4):
    """
    Fits K-Means with chosen k=4 and maps cluster metrics to strategic business personas.
    """
    print(f"\n--- 5. FITTING K-MEANS CLUSTERING (k={k}) ---")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(rfm_scaled)

    rfm_result = rfm.copy()
    rfm_result['Cluster'] = cluster_labels

    # Compute mean R, F, M per cluster to understand cluster characteristics
    cluster_means = rfm_result.groupby('Cluster').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'Customer ID': 'count'
    }).rename(columns={'Customer ID': 'Count'}).reset_index()

    print("\nCluster Means Raw RFM:")
    print(cluster_means.round(2))

    # Dynamically rank clusters to consistently map business personas regardless of cluster ID indexing:
    # Champions: Lowest Recency + Highest Monetary
    # Loyal Customers: High Frequency + Moderate/High Monetary
    # Potential / New: Low Recency + Low Frequency
    # At-Risk / Hibernating: High Recency
    
    # Calculate composite score for mapping persona names logically
    # Rank by Recency ascending (lower recency = higher rank) and Monetary descending
    cluster_means['R_Rank'] = cluster_means['Recency'].rank(ascending=True)
    cluster_means['F_Rank'] = cluster_means['Frequency'].rank(ascending=False)
    cluster_means['M_Rank'] = cluster_means['Monetary'].rank(ascending=False)
    
    # Define Persona rules based on ranked positions
    persona_map = {}
    for idx, row in cluster_means.iterrows():
        c_id = int(row['Cluster'])
        r, f, m = row['Recency'], row['Frequency'], row['Monetary']
        
        # High Monetary & High Frequency & Low Recency
        if row['M_Rank'] <= 2 and row['R_Rank'] <= 2:
            persona_map[c_id] = "Champions"
        elif row['F_Rank'] <= 2 or (row['M_Rank'] <= 2 and row['R_Rank'] > 2):
            persona_map[c_id] = "Loyal Customers"
        elif row['R_Rank'] <= 2 and row['F_Rank'] > 2:
            persona_map[c_id] = "New / Recent Buyers"
        else:
            persona_map[c_id] = "At Risk / Hibernating"

    # Ensure all 4 unique names are assigned (handle tie edge cases)
    assigned_names = list(persona_map.values())
    if len(set(assigned_names)) < k:
        # Fallback ranking by Monetary
        sorted_clusters = cluster_means.sort_values(by=['Monetary', 'Recency'], ascending=[False, True])['Cluster'].tolist()
        default_personas = ["Champions", "Loyal Customers", "New / Recent Buyers", "At Risk / Hibernating"]
        persona_map = {cluster_id: persona for cluster_id, persona in zip(sorted_clusters, default_personas)}

    rfm_result['Persona'] = rfm_result['Cluster'].map(persona_map)
    print("\nAssigned Persona Mapping:")
    for c_id, persona in persona_map.items():
        print(f"  Cluster {c_id} -> {persona}")

    return rfm_result, kmeans

def compute_cluster_profiles(rfm_result):
    """
    Computes comprehensive profile summary table per cluster persona including revenue contributions.
    """
    print("\n--- 6. CLUSTER PROFILING & REVENUE BREAKDOWN ---")
    total_revenue = rfm_result['Monetary'].sum()
    total_customers = len(rfm_result)

    profile = rfm_result.groupby(['Cluster', 'Persona']).agg(
        Customer_Count=('Customer ID', 'count'),
        Customer_Pct=('Customer ID', lambda x: len(x) / total_customers * 100),
        Recency_Mean=('Recency', 'mean'),
        Frequency_Mean=('Frequency', 'mean'),
        Monetary_Mean=('Monetary', 'mean'),
        Monetary_Median=('Monetary', 'median'),
        Total_Revenue=('Monetary', 'sum'),
        Revenue_Share=('Monetary', lambda x: x.sum() / total_revenue * 100)
    ).reset_index()

    profile = profile.round(2)
    print(profile.to_string(index=False))
    return profile

def generate_visualizations(rfm_result, rfm_scaled, kmeans):
    """
    Generates publication-quality visualizations:
    1. Grouped Bar Charts comparing RFM metrics across personas
    2. 3D Scatter Plot (Recency vs Frequency vs Monetary)
    3. 2D PCA Projection with cluster centroids
    """
    print("\n--- 7. GENERATING VISUALIZATIONS ---")
    
    # Palette definition
    palette = sns.color_palette("Set2", n_colors=rfm_result['Persona'].nunique())
    persona_order = rfm_result.groupby('Persona')['Monetary'].mean().sort_values(ascending=False).index.tolist()

    # 1. Bar Charts
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    metrics = [('Recency', 'Days Since Last Order (Lower is Better)'),
               ('Frequency', 'Average Order Count (Higher is Better)'),
               ('Monetary', 'Average Spend ($) (Higher is Better)')]

    for ax, (metric, ylabel) in zip(axes, metrics):
        sns.barplot(
            data=rfm_result,
            x='Persona',
            y=metric,
            order=persona_order,
            ax=ax,
            palette='crest',
            errorbar=None
        )
        ax.set_title(f'Mean {metric} by Persona', fontweight='bold', fontsize=12)
        ax.set_ylabel(ylabel, fontweight='bold')
        ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=25)
        
        # Add values on top of bars
        for p in ax.patches:
            height = p.get_height()
            ax.annotate(f'{height:,.1f}',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=9, xytext=(0, 3),
                        textcoords='offset points')

    plt.suptitle('Customer Persona RFM Profile Comparison', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    bar_path = os.path.join(OUTPUT_DIR, "rfm_cluster_profiles_barchart.png")
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] Persona Profile Bar Charts -> {bar_path}")

    # 2. 3D Scatter Plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Use log values for clear 3D visualization without extreme spatial crowding
    log_rec = np.log1p(rfm_result['Recency'])
    log_freq = np.log1p(rfm_result['Frequency'])
    log_mon = np.log1p(rfm_result['Monetary'])
    
    personas = rfm_result['Persona'].unique()
    colors = sns.color_palette("tab10", len(personas))
    
    for persona, color in zip(personas, colors):
        mask = rfm_result['Persona'] == persona
        ax.scatter(
            log_rec[mask],
            log_freq[mask],
            log_mon[mask],
            label=persona,
            s=40,
            alpha=0.7,
            edgecolor='k',
            linewidth=0.3,
            color=color
        )
        
    ax.set_xlabel('Log(Recency)', fontweight='bold', labelpad=8)
    ax.set_ylabel('Log(Frequency)', fontweight='bold', labelpad=8)
    ax.set_zlabel('Log(Monetary)', fontweight='bold', labelpad=8)
    ax.set_title('3D Customer Segments (Log RFM Feature Space)', fontsize=14, fontweight='bold', pad=15)
    ax.legend(title='Persona', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plot_3d_path = os.path.join(OUTPUT_DIR, "rfm_3d_clusters.png")
    plt.savefig(plot_3d_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] 3D Scatter Plot -> {plot_3d_path}")

    # 3. 2D PCA Projection
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(rfm_scaled)
    pca_df = pd.DataFrame(pca_coords, columns=['PC1', 'PC2'])
    pca_df['Persona'] = rfm_result['Persona'].values
    
    # Compute centers in PCA space
    centers_pca = pca.transform(kmeans.cluster_centers_)
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=pca_df,
        x='PC1',
        y='PC2',
        hue='Persona',
        palette='Set1',
        alpha=0.7,
        s=50,
        edgecolor='none'
    )
    
    # Plot centroids
    plt.scatter(
        centers_pca[:, 0],
        centers_pca[:, 1],
        s=250,
        c='yellow',
        marker='X',
        edgecolors='black',
        linewidth=1.5,
        label='Cluster Centroids',
        zorder=10
    )
    
    var_exp = pca.explained_variance_ratio_ * 100
    plt.title(f'2D PCA Projection of Customer Segments\n(Explained Variance: PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}%)', 
              fontsize=13, fontweight='bold')
    plt.xlabel(f'Principal Component 1 ({var_exp[0]:.1f}% var)', fontweight='bold')
    plt.ylabel(f'Principal Component 2 ({var_exp[1]:.1f}% var)', fontweight='bold')
    plt.legend(title='Persona / Centroid', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    pca_path = os.path.join(OUTPUT_DIR, "rfm_2d_pca.png")
    plt.savefig(pca_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] 2D PCA Projection -> {pca_path}")

def run_pipeline():
    """Executes the complete customer segmentation pipeline end-to-end."""
    print("=========================================================")
    print("  CUSTOMER SEGMENTATION PIPELINE (RFM + K-MEANS)")
    print("=========================================================")
    
    # Data Loading & Cleaning
    raw_df = load_raw_data()
    clean_df = clean_data(raw_df)
    
    # RFM Calculation
    rfm = calculate_rfm(clean_df)
    
    # Preprocessing
    rfm_log, rfm_scaled, scaler = preprocess_rfm(rfm)
    
    # Model Evaluation
    evaluate_clusters(rfm_scaled)
    plot_hierarchical_dendrogram(rfm_scaled)
    
    # Model Fitting & Persona Assignment
    rfm_result, kmeans = fit_kmeans_and_assign_personas(rfm, rfm_scaled, k=4)
    
    # Cluster Profiling
    profile_summary = compute_cluster_profiles(rfm_result)
    
    # Visualizations
    generate_visualizations(rfm_result, rfm_scaled, kmeans)
    
    # Export Final Data Table
    csv_out = os.path.join(OUTPUT_DIR, "customer_rfm_segments.csv")
    rfm_result.to_csv(csv_out, index=False)
    print(f"\n[EXPORT] Processed RFM & Cluster table saved -> {csv_out}")
    print("=========================================================")
    print("  PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=========================================================")

if __name__ == "__main__":
    run_pipeline()
