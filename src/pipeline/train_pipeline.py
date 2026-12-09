
import sys

from src.exception import Custom_Exception
from src.logger import logging

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import Data_Transformation
from src.components.model_trainer import Model_Trainer


class TrainPipeline:

    def __init__(self):
        pass

    def initiate_train_pipeline(self):

        try:

            # --------------------------------------------------
            # 1. DATA INGESTION
            # --------------------------------------------------

            logging.info("========== DATA INGESTION STARTED ==========")

            data_ingestion = DataIngestion()

            train_data_path, test_data_path = (data_ingestion.initiate_data_ingestion())

            logging.info("========== DATA INGESTION COMPLETED ==========")


            # --------------------------------------------------
            # 2. DATA TRANSFORMATION
            # --------------------------------------------------

            logging.info("========== DATA TRANSFORMATION STARTED ==========")

            data_transformation = Data_Transformation()

            train_arr, test_arr, preprocessor_path = (
                data_transformation.initiate_data_transformation(
                    train_path=train_data_path,
                    test_path=test_data_path
                )
            )

            logging.info(f"Preprocessor saved at: {preprocessor_path}")

            logging.info("========== DATA TRANSFORMATION COMPLETED ==========")


            # --------------------------------------------------
            # 3. MODEL TRAINING
            # --------------------------------------------------

            logging.info("========== MODEL TRAINING STARTED ==========")

            model_trainer = Model_Trainer()

            test_macro_f1 = model_trainer.initiate_model_trainer(
                train_array=train_arr,
                test_array=test_arr
            )

            logging.info(
                f"Final Test Macro F1 Score: {test_macro_f1:.4f}"
            )

            logging.info("========== MODEL TRAINING COMPLETED ==========")

            return test_macro_f1


        except Exception as e:

            logging.error("Error occurred during Training Pipeline.")

            raise Custom_Exception(e, sys)


if __name__ == "__main__":

    pipeline = TrainPipeline()

    pipeline.initiate_train_pipeline()
