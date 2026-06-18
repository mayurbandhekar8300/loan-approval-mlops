import os
import sys

import pandas as pd

from src.exception import CustomException
from src.logger import logger
from src.entity.config_entity import DataValidationConfig


class DataValidation:

    def __init__(self, config: DataValidationConfig):
        self.config = config

    def validate_all_columns(self):

        try:
            train_df = pd.read_csv(self.config.train_data_path)
            test_df = pd.read_csv(self.config.test_data_path)

            validation_status = True

            if train_df.empty:
                validation_status = False

            if test_df.empty:
                validation_status = False

            with open(self.config.validation_status_file, "w") as f:
                f.write(f"Validation Status: {validation_status}")

            logger.info("Data Validation Completed")

            return validation_status

        except Exception as e:
            raise CustomException(e, sys)