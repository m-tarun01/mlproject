
import sys
import os

import pandas as pd

from src.exception import Custom_Exception
from src.utils import load_object
from src.logger import logging


class Predict_Pipeline:

    def __init__(self):
        pass


    # --------------------------------------------------
    # 1. PREDICTION METHOD
    # --------------------------------------------------

    def predict(self, features):

        try:

            logging.info("========== PREDICTION STARTED ==========")

            # Load model and preprocessor

            logging.info("Loading trained model.")

            model_path = os.path.join("artifacts", "model.pkl")

            preprocessor_path = os.path.join("artifacts", "preprocessor.pkl")

            model = load_object(file_path=model_path)

            logging.info("Trained model loaded successfully.")

            preprocessor = load_object(file_path=preprocessor_path)

            logging.info("Preprocessor loaded successfully.")


            # Validate input features

            required_features = [
                "parental_level_of_education",
                "lunch",
                "test_preparation_course"
            ]

            missing_features = [
                column for column in required_features
                if column not in features.columns
            ]

            if missing_features:

                raise ValueError(
                    f"Missing input features: {missing_features}"
                )

            features = features[required_features]

            logging.info("Input features validated successfully.")

            logging.info(f"Input Data:\n{features}")


            # Transform input data

            logging.info("Transforming input features.")

            data_transformed = preprocessor.transform(features)

            logging.info("Input features transformed successfully.")


            # Generate prediction

            logging.info("Generating performance prediction.")

            predictions = model.predict(data_transformed)

            logging.info(
                f"Predicted Performance: {predictions[0]}"
            )


            # Generate probabilities

            probabilities = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(data_transformed)

                logging.info(
                    f"Prediction Probabilities: {probabilities}"
                )

            else:
                logging.info("Selected model does not support predict_proba().")


            logging.info("========== PREDICTION COMPLETED ==========")

            return predictions, probabilities


        except Exception as e:
            logging.error("Error occurred during prediction.")
            raise Custom_Exception(e, sys)


    # --------------------------------------------------
    # 2. CLASS PROBABILITY METHOD
    # --------------------------------------------------

    def get_class_probabilities(self, features):

        try:

            model = load_object(file_path="artifacts/model.pkl")

            preprocessor = load_object(file_path="artifacts/preprocessor.pkl")

            transformed_data = preprocessor.transform(features)

            if not hasattr(model, "predict_proba"):
                return None

            probabilities = model.predict_proba(transformed_data)

            return {
                class_name: round(float(probability) * 100, 2)
                for class_name, probability in zip(model.classes_, probabilities[0])
            }


        except Exception as e:

            raise Custom_Exception(e, sys)



# --------------------------------------------------
# 3. CUSTOM DATA CLASS
# --------------------------------------------------

class CustomData:

    def __init__(self,
                 parental_level_of_education: str,
                 lunch: str,
                 test_preparation_course: str
                ):

        self.parental_level_of_education = (parental_level_of_education)

        self.lunch = lunch

        self.test_preparation_course = (test_preparation_course)


    def get_data_as_data_frame(self):

        try:

            custom_data_input_dict = {

                "parental_level_of_education": [self.parental_level_of_education],
                "lunch": [self.lunch],
                "test_preparation_course": [self.test_preparation_course]

            }

            return pd.DataFrame(custom_data_input_dict)


        except Exception as e:
            raise Custom_Exception(e, sys)
