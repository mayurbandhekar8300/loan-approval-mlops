import os

from src.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig
)


class ConfigurationManager:

    def get_data_ingestion_config(self) -> DataIngestionConfig:

        os.makedirs("artifacts", exist_ok=True)

        config = DataIngestionConfig(
            train_data_path="artifacts/train.csv",
            test_data_path="artifacts/test.csv",
            raw_data_path="data/raw/train.csv",
        )

        return config

    def get_data_validation_config(self) -> DataValidationConfig:

        config = DataValidationConfig(
            train_data_path="artifacts/train.csv",
            test_data_path="artifacts/test.csv",
            validation_status_file="artifacts/status.txt"
        )

        return config
    
    def get_data_transformation_config(self):

        return DataTransformationConfig(
            preprocessor_obj_file_path="artifacts/preprocessor.pkl",
            # transformed_train_file_path="artifacts/train.npy",
            # transformed_test_file_path="artifacts/test.npy"
        )
        
    def get_model_trainer_config(self):

        return ModelTrainerConfig(
            trained_model_file_path="artifacts/model.pkl"
        )    