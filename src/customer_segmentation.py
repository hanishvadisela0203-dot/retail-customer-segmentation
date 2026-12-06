from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "Online Retail.xlsx"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def main():
    print("Loading transactions...")
    data = pd.read_excel(DATA_FILE)

    # Keep identified customers and completed, positive-value purchases.
    valid_rows = (
        data["CustomerID"].notna()
        & ~data["InvoiceNo"].astype(str).str.startswith("C")
        & data["Quantity"].gt(0)
        & data["UnitPrice"].gt(0)
    )
    sales = data.loc[valid_rows].copy()
    sales["Sales"] = sales["Quantity"] * sales["UnitPrice"]

    # Use the day after the final transaction as the analysis snapshot.
    snapshot_date = sales["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    # Build one RFM row per customer.
    rfm = sales.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda dates: (snapshot_date - dates.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Sales", "sum"),
    )

    # Log transform reduces the influence of unusually large values.
    model_data = rfm[["Recency", "Frequency", "Monetary"]].copy()
    model_data["Recency"] = model_data["Recency"].clip(lower=0)
    model_data = np.log1p(model_data)

    # Standardize the features so they are on comparable scales.
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(model_data)

    # Group customers into four clusters.
    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm["Cluster"] = model.fit_predict(scaled_features)

    # Save customer-level results and a cluster summary.
    OUTPUT_DIR.mkdir(exist_ok=True)
    rfm.to_csv(OUTPUT_DIR / "customer_segments.csv")

    summary = rfm.groupby("Cluster").agg(
        Customers=("Recency", "size"),
        Avg_Recency_Days=("Recency", "mean"),
        Avg_Invoices=("Frequency", "mean"),
        Avg_Spend=("Monetary", "mean"),
    ).round(2)
    summary.to_csv(OUTPUT_DIR / "cluster_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    summary["Customers"].plot(kind="bar", ax=axes[0], color="steelblue")
    axes[0].set_title("Customers in Each Cluster")
    axes[0].set_xlabel("Cluster")
    axes[0].set_ylabel("Number of customers")
    axes[0].tick_params(axis="x", rotation=0)

    summary["Avg_Spend"].plot(kind="bar", ax=axes[1], color="seagreen")
    axes[1].set_title("Average Spend by Cluster")
    axes[1].set_xlabel("Cluster")
    axes[1].set_ylabel("Average spend")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cluster_summary.png", dpi=150)
    plt.close()

    print(f"Snapshot date: {snapshot_date.date()}")
    print(f"Customers analyzed: {len(rfm):,}")
    print("\nCluster summary:")
    print(summary)
    print(f"\nSaved results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()