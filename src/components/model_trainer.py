import sys
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from src.logger import logger
from src.exception import CustomException
from src.utils.common import save_object, evaluate_models
from src.entity.config_entity import ModelTrainerConfig


class ModelTrainer:

    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def initiate_model_trainer(self, train_array, test_array):

        try:

            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            models = {

                "Logistic Regression": LogisticRegression(),

                "Decision Tree": DecisionTreeClassifier(),

                "Random Forest": RandomForestClassifier(),

                "XGBoost": XGBClassifier(
                    use_label_encoder=False,
                    eval_metric="logloss"
                )

            }

            model_report = evaluate_models(
                X_train,
                y_train,
                X_test,
                y_test,
                models
            )

            best_model_name = max(
                model_report,
                key=model_report.get
            )

            best_model = models[best_model_name]

            save_object(
                self.config.trained_model_file_path,
                best_model
            )

            logger.info(f"Best Model : {best_model_name}")

            logger.info(f"Accuracy : {model_report[best_model_name]}")

            return model_report

        except Exception as e:

            raise CustomException(e, sys)