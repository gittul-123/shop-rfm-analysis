import pandas as pd


class DataAnalyzer:
    def __init__(self, data_paths):
        self.data_paths = data_paths
        self.df = None

    def load_data(self):
        first = pd.read_csv(self.data_paths[0])
        second = pd.read_csv(self.data_paths[1])

        self.df = pd.concat([first, second], ignore_index=True)
        self.df["InvoiceDate"] = pd.to_datetime(self.df["InvoiceDate"])
        return self.df


