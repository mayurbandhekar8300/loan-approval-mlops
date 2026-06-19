from src.config.configuration import ConfigurationManager
from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

config = ConfigurationManager()

# Data Ingestion
data_ingestion_config = config.get_data_ingestion_config()

data_ingestion = DataIngestion(data_ingestion_config)

train_path, test_path = data_ingestion.initiate_data_ingestion()

print(train_path)
print(test_path)

# Data Validation
data_validation_config = config.get_data_validation_config()

data_validation = DataValidation(data_validation_config)

status = data_validation.validate_all_columns()

print("Validation Status :", status)

# Data Transformation
transformation_config = config.get_data_transformation_config()

data_transformation = DataTransformation(transformation_config)

train_arr, test_arr, preprocessor_path = (
    data_transformation.initiate_data_transformation(
        train_path,
        test_path
    )
)

print("Train Shape :", train_arr.shape)
print("Test Shape :", test_arr.shape)
print("Preprocessor :", preprocessor_path)

model_trainer_config = config.get_model_trainer_config()

model_trainer = ModelTrainer(model_trainer_config)

report = model_trainer.initiate_model_trainer(
    train_arr,
    test_arr
)

print(report)