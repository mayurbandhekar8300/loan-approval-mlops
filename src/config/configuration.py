import os

from src.entity.config_entity import DataIngestionConfig


class ConfigurationManager:

    def get_data_ingestion_config(self) -> DataIngestionConfig:

        os.makedirs("artifacts", exist_ok=True)

        config = DataIngestionConfig(
            train_data_path="artifacts/train.csv",
            test_data_path="artifacts/test.csv",
            raw_data_path="data/raw/train.csv",
        )

        return config