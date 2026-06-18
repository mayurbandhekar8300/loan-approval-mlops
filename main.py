from src.config.configuration import ConfigurationManager
from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation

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

transformation_config = config.get_data_transformation_config()

data_transformation = DataTransformation(transformation_config)

preprocessor = data_transformation.get_data_transformer_object()

print(preprocessor)