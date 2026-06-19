from dataclasses import dataclass

@dataclass
class DataIngestionConfig:
    train_data_path: str
    test_data_path: str
    raw_data_path: str


@dataclass
class DataValidationConfig:
    train_data_path: str
    test_data_path: str
    validation_status_file: str
    
@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str
    # transformed_train_file_path: str
    # transformed_test_file_path: str  

@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str    