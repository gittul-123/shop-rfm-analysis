import pandas as pd
import numpy as np
import gzip

class DataAnalyzer:
    def __init__(self, data_paths):
        self.data_paths = data_paths
        self.df = None

    def load_data(self, drop_overlap=True):
        first = pd.read_csv(self.data_paths[0])
        second = pd.read_csv(self.data_paths[1])
        if drop_overlap:
            second = second[~second["Invoice"].isin(first["Invoice"])]

        self.df = pd.concat([first, second], ignore_index=True)
        self.df["InvoiceDate"] = pd.to_datetime(self.df["InvoiceDate"])
        self.df["amount"] = self.df["Quantity"] * self.df["Price"]
        return self.df

    def handle_missing_values(self, group_col="StockCode", target_col="Description"):
        before = self.df[target_col].isna().sum()
        s = self.df.groupby(group_col)[target_col].transform("first")
        
        self.df[target_col] = self.df[target_col].fillna(s)
        self.df[target_col] = self.df[target_col].fillna("UNKNOWN")
        
        after = self.df[target_col].isna().sum()
        print(before, after)
        return self.df
    
    def handle_missing(self, group_col="StockCode", target_col="Description"):
        return self.handle_missing_values(group_col=group_col, target_col=target_col)

    def detect_outliers(self, column, threshold=1.5):
        lower, upper = self._iqr_bounds(column, threshold)
        mask = (self.df[column] < lower ) | (self.df[column] > upper)
        return self.df[mask]
    
    def calculate_rfm(self, n_bins=5, snapshot_date=None):
        valid = self.df[(self.df["Quantity"] > 0) & (self.df["Price"] > 0) & (self.df["Customer ID"].notna())]

        if snapshot_date is None:
            snapshot = valid["InvoiceDate"].max() + pd.Timedelta(days=1)
        else:
            snapshot = pd.Timestamp(snapshot_date)
            valid = valid[valid["InvoiceDate"] < snapshot]
        
        rfm = valid.groupby("Customer ID").agg(
            last_date=("InvoiceDate", "max"),
            Frequency=("Invoice", "nunique"),
            Monetary=("amount", "sum"),
        )
        rfm["Recency"] = (snapshot - rfm["last_date"]).dt.days

        rfm["R_score"] = pd.qcut(rfm["Recency"], n_bins, labels=list(range(n_bins,0,-1)))
        rfm["F_score"] = pd.qcut(rfm["Frequency"].rank(method="first"), n_bins, labels=list(range(1,n_bins+1)))
        rfm["M_score"] = pd.qcut(rfm["Monetary"], n_bins, labels=list(range(1,n_bins+1)))

        r = rfm["R_score"].astype(int)
        f = rfm["F_score"].astype(int)
        conditions = [
            (r >= 4) & (f >= 4),
            (r <= 2) & (f <= 2),
            (r >= 4) & (f <= 2),
        ]
        names = ["VIP", "Churned", "New"]
        rfm["Segment"] = np.select(conditions, names, default="Loyal")

        return rfm[["Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score", "Segment"]]

    def add_text_features(self, column="Description"):
        self.df["desc_len"] = self.df[column].str.len()
        self.df["word_count"] = self.df[column].str.split().str.len()
        return self.df

    def summarize_segments(self, rfm):
        summary = rfm.groupby("Segment").agg(
            Customers=("Recency", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
        )
        return summary

    def add_image_features(self, image_path, seed=42, image_size=28, header_offset=16):
        with gzip.open(image_path, "rb") as f:
            images = np.frombuffer(f.read(), dtype=np.uint8, offset=header_offset).reshape(-1, image_size, image_size)

        codes = self.df["StockCode"].unique()
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(images), size=len(codes))
        picked = images[idx]

        img_mean = pd.Series(picked.mean(axis=(1, 2)), index=codes)
        img_std = pd.Series(picked.std(axis=(1, 2)), index=codes)

        self.df["img_mean"] = self.df["StockCode"].map(img_mean)
        self.df["img_std"] = self.df["StockCode"].map(img_std)
        return self.df
    
    def clip_outliers(self, column, threshold=1.5):
        lower, upper = self._iqr_bounds(column, threshold)
        self.df[column + "_clipped"] = self.df[column].clip(lower, upper)
        return self.df

    def _iqr_bounds(self, column, threshold=1.5):
        q1 = self.df[column].quantile(0.25)
        q3 = self.df[column].quantile(0.75)
        iqr = q3 - q1
        return q1 - threshold * iqr, q3 + threshold * iqr