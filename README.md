# Retail Customer Segmentation

A customer segmentation project using Python, RFM analysis, and K-means clustering on the UCI Online Retail dataset.

## Dataset

The dataset contains historical transactions from a UK-based online retailer between December 2010 and December 2011. It was downloaded from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online-retail).

The workbook is stored at `data/Online Retail.xlsx`.

## Project workflow

1. Exclude transactions without a customer ID, cancellations, and rows with non-positive quantity or unit price.
2. Calculate sales as quantity multiplied by unit price.
3. Create one RFM profile per customer:
   - **Recency:** days since the customer's last purchase
   - **Frequency:** number of distinct invoices
   - **Monetary:** total customer spend
4. Apply a log transformation and standard scaling to the RFM values.
5. Use K-means to group customers into four clusters.

## Results

After filtering, the analysis kept **397,884 transaction rows** from **4,338 customers**, totaling **£8,911,407.90** in sales.

The cluster summary shows four different customer patterns:

| Cluster | Customers | Average days since last purchase | Average invoices | Average spend (£) |
|---:|---:|---:|---:|---:|
| 0 | 1,622 | 180.77 | 1.32 | 341.58 |
| 1 | 810 | 17.33 | 2.14 | 547.77 |
| 2 | 713 | 11.45 | 13.73 | 8,086.12 |
| 3 | 1,193 | 70.36 | 4.09 | 1,800.73 |

Cluster 2 has the highest average invoice count and spend. Cluster 0 is the largest group and has the lowest average invoice count and spend. Cluster numbers are model labels; they do not imply a ranking.

## Project files

- `src/customer_segmentation.py` — data cleaning, RFM calculation, clustering, and chart generation
- `data/Online Retail.xlsx` — source workbook
- `outputs/customer_segments.csv` — RFM values and cluster assignment for each customer
- `outputs/cluster_summary.csv` — average RFM values and customer counts by cluster
- `outputs/cluster_summary.png` — chart of cluster sizes and average spend

## Run the project

From the project folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe src\customer_segmentation.py