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