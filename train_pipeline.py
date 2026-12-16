import os
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

def run_pipeline(csv_path="online_retail.csv"):
    os.makedirs("artifacts", exist_ok=True)
    print("1. Loading dataset...")
    df = pd.read_csv(csv_path, encoding="ISO-8859-1")

    print("2. Preprocessing data...")
    df_clean = df.dropna(subset=["CustomerID", "Description"]).copy()
    df_clean["InvoiceNo"] = df_clean["InvoiceNo"].astype(str)
    df_clean = df_clean[~df_clean["InvoiceNo"].str.startswith("C")]
    df_clean = df_clean[(df_clean["Quantity"] > 0) & (df_clean["UnitPrice"] > 0)]
    df_clean["Description"] = df_clean["Description"].str.strip().str.upper()
    df_clean["CustomerID"] = df_clean["CustomerID"].astype(int)
    df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"])
    df_clean["TotalPrice"] = df_clean["Quantity"] * df_clean["UnitPrice"]

    print(f"   Cleaned rows: {len(df_clean):,} | Customers: {df_clean['CustomerID'].nunique():,}")

    print("3. Computing RFM features...")
    snapshot_date = df_clean["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df_clean.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum")
    ).reset_index()

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

    print("4. Evaluating K-Means (K=2..8)...")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(rfm_scaled)
        print(f"   K={k} -> Inertia: {km.inertia_:,.2f} | Silhouette: {silhouette_score(rfm_scaled, labels):.4f}")

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

    cluster_means = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    sorted_clusters = cluster_means.sort_values("Monetary", ascending=False).index.tolist()
    seg_names = ["High-Value", "Regular", "Occasional", "At-Risk"]
    cluster_label_map = {int(c): seg_names[i] for i, c in enumerate(sorted_clusters)}
    rfm["Segment"] = rfm["Cluster"].map(cluster_label_map)

    print("5. Building Item-Based Collaborative Filtering Similarity Matrix...")
    user_item = df_clean.pivot_table(
        index="CustomerID", columns="Description", values="Quantity", aggfunc="sum", fill_value=0
    )
    item_sim = cosine_similarity(user_item.T)
    item_sim_df = pd.DataFrame(item_sim, index=user_item.columns, columns=user_item.columns)

    print("6. Saving model artifacts...")
    with open("artifacts/rfm_kmeans_model.pkl", "wb") as f:
        pickle.dump(kmeans, f)
    with open("artifacts/rfm_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("artifacts/cluster_label_map.pkl", "wb") as f:
        pickle.dump(cluster_label_map, f)
    with open("artifacts/item_similarity_df.pkl", "wb") as f:
        pickle.dump(item_sim_df, f)
    rfm.to_csv("artifacts/rfm_segmented.csv", index=False)
    print("Done! Run `streamlit run app.py` to launch the app.")

if __name__ == "__main__":
    run_pipeline()
