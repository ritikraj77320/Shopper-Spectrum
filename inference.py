
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


class ShopperSpectrumEngine:

    def __init__(self):

        self.model = joblib.load(
            MODEL_DIR / "kmeans_customer_segmentation.joblib"
        )

        self.preprocessor = joblib.load(
            MODEL_DIR / "rfm_preprocessing_pipeline.joblib"
        )

        self.cluster_mapping = load_json(
            MODEL_DIR / "cluster_segment_mapping.json"
        )

        self.segmentation_config = load_json(
            MODEL_DIR / "segmentation_config.json"
        )

        self.recommendation_config = load_json(
            MODEL_DIR / "recommendation_config.json"
        )

        self.catalogue = pd.read_csv(
            DATA_DIR / "product_catalogue.csv",
            dtype={"StockCode": str}
        )

        self.recommendations = pd.read_csv(
            DATA_DIR / "product_recommendations.csv",
            dtype={
                "Input_StockCode": str,
                "StockCode": str
            }
        )

        self.evaluation_report = load_json(
            REPORT_DIR / "final_model_evaluation_report.json"
        )

        self.product_lookup = (
            self.catalogue.set_index("StockCode")
        )

        self.recommendation_lookup = {
            str(code): group.sort_values("Rank")
            for code, group in self.recommendations.groupby(
                "Input_StockCode"
            )
        }


    def predict_segment(
        self,
        recency,
        frequency,
        monetary
    ):

        values = np.asarray(
            [recency, frequency, monetary],
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError("RFM values must be finite.")

        recency, frequency, monetary = values

        if recency < 0:
            raise ValueError(
                "Recency cannot be negative."
            )

        if frequency < 1:
            raise ValueError(
                "Frequency must be at least 1."
            )

        if monetary <= 0:
            raise ValueError(
                "Monetary value must be positive."
            )

        if recency % 1 != 0 or frequency % 1 != 0:
            raise ValueError(
                "Recency and Frequency must be whole numbers."
            )

        features = self.segmentation_config["features"]

        input_df = pd.DataFrame(
            [[recency, frequency, monetary]],
            columns=features
        )

        transformed = self.preprocessor.transform(
            input_df
        )

        # Restore feature names expected by K-Means.
        # This resolves the sklearn feature-name warning.

        if hasattr(self.model, "feature_names_in_"):

            expected_names = list(
                self.model.feature_names_in_
            )

            if isinstance(transformed, pd.DataFrame):

                if list(transformed.columns) != expected_names:
                    raise ValueError(
                        "Transformed feature names do not match model."
                    )

            else:

                transformed = pd.DataFrame(
                    transformed,
                    columns=expected_names
                )

        cluster = int(
            self.model.predict(transformed)[0]
        )

        segment = self.cluster_mapping[str(cluster)]

        return {
            "Recency": int(recency),
            "Frequency": int(frequency),
            "Monetary": float(monetary),
            "Cluster": cluster,
            "Segment": segment
        }


    def get_product(self, stock_code):

        stock_code = str(stock_code).strip().upper()

        if stock_code not in self.product_lookup.index:
            raise ValueError("Product not found.")

        product = self.product_lookup.loc[stock_code]

        return {
            "StockCode": stock_code,
            "Description": product["Description"],
            "Average_Unit_Price": float(
                product["Average_Unit_Price"]
            ),
            "Total_Customers": int(
                product["Total_Customers"]
            ),
            "Total_Quantity": int(
                product["Total_Quantity"]
            )
        }


    def recommend_products(
        self,
        stock_code,
        top_n=5
    ):

        stock_code = str(stock_code).strip().upper()

        if not isinstance(top_n, int):
            raise ValueError("top_n must be an integer.")

        if not 1 <= top_n <= 5:
            raise ValueError(
                "top_n must be between 1 and 5."
            )

        if stock_code not in self.product_lookup.index:
            raise ValueError("Product not found.")

        results = self.recommendation_lookup.get(
            stock_code
        )

        if results is None:
            return self.recommendations.iloc[0:0].copy()

        return (
            results.head(top_n)
            .reset_index(drop=True)
            .copy()
        )


    def search_products(self, query=""):

        query = str(query).strip()

        if not query:
            return self.catalogue.copy()

        matches = (
            self.catalogue["Description"].str.contains(
                query,
                case=False,
                regex=False,
                na=False
            )
            |
            self.catalogue["StockCode"].str.contains(
                query,
                case=False,
                regex=False,
                na=False
            )
        )

        return self.catalogue.loc[matches].copy()


    def get_project_summary(self):

        return {
            "Total_Customers": int(
                self.segmentation_config["total_customers"]
            ),
            "Total_Products": len(self.catalogue),
            "Customer_Segments": int(
                self.model.n_clusters
            ),
            "Recommendation_Records": len(
                self.recommendations
            )
        }
