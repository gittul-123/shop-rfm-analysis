import pandas as pd
import numpy as np

class DataAnalyzer:
    def __init__(self, data_paths):
        self.data_paths = data_paths
        self.df = None

    def load_data(self):
        first = pd.read_csv(self.data_paths[0])
        second = pd.read_csv(self.data_paths[1])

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
    

    def detect_outliers(self, column, threshold=1.5):
        q1 = self.df[column].quantile(0.25)
        q3 = self.df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        mask = (self.df[column] < lower ) | (self.df[column] > upper)
        return self.df[mask]
    
    def calculate_rfm(self):
        valid = self.df[(self.df["Quantity"] > 0) & (self.df["Customer ID"].notna())]
        snapshot = valid["InvoiceDate"].max() + pd.Timedelta(days=1)
        rfm = valid.groupby("Customer ID").agg(
            last_date=("InvoiceDate", "max"),
            Frequency=("Invoice", "nunique"),
            Monetary=("amount", "sum"),
        )
        rfm["Recency"] = (snapshot - rfm["last_date"]).dt.days

        rfm["R_score"] = pd.qcut(rfm["Recency"], 5, labels=[5,4,3,2,1])
        rfm["F_score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1,2,3,4,5])
        rfm["M_score"] = pd.qcut(rfm["Monetary"], 5, labels=[1,2,3,4,5])

        conditions = [
            (rfm["R_score"] >= 4) & (rfm["F_score"] >= 4),
            (rfm["R_score"] <= 2) & (rfm["F_score"] <= 2),
            (rfm["R_score"] >= 4) & (rfm["F_score"] <= 2),
        ]
        names = ["VIP", "Churned", "New"]
        rfm["Segment"] = np.select(conditions, names, default="Loyal")

        return rfm[["Recency", "Frequency", "Monetary", "R_score", "F_score", "M_score", "Segment"]]

    

    