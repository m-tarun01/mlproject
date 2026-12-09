
import os
import sys
from pathlib import Path
from dataclasses import dataclass

import pandas as pd

from sklearn.model_selection import train_test_split

from src.exception import Custom_Exception
from src.logger import logging

from src.components.data_transformation import Data_Transformation


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DataIngestionConfig:

    source_data_path: Path = (PROJECT_ROOT / "notebook" / "data" / "stud.csv")

    train_data_path: Path = (PROJECT_ROOT / "artifacts" / "train.csv")

    test_data_path: Path = (PROJECT_ROOT / "artifacts" / "test.csv")

    raw_data_path: Path = (PROJECT_ROOT / "artifacts" / "raw.csv")


class DataIngestion:

    def __init__(self):

        self.ingestion_config = DataIngestionConfig()
        self.data_transformation = Data_Transformation()


    # --------------------------------------------------
    # 1. DATA VALIDATION
    # --------------------------------------------------

    def validate_dataset(self, df):

        try:

            if df.empty:
                raise ValueError("Dataset is empty.")


            score_columns = [
                "math_score",
                "reading_score",
                "writing_score"
            ]


            # Check whether required score columns exist

            missing_columns = [column for column in score_columns if column not in df.columns]


            if missing_columns:
                raise ValueError(f"Missing score columns: {missing_columns}")


            # Convert score columns into numeric format

            for column in score_columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")


            # Check missing or non-numeric values

            if df[score_columns].isna().any().any():
                raise ValueError(
                    "Missing or non-numeric values found in subject score columns."
                )


            # Validate score range

            invalid_scores = (
                (df[score_columns] < 0) |
                (df[score_columns] > 100)
            )


            if invalid_scores.any().any():
                raise ValueError("Subject scores must be between 0 and 100.")


            if df.empty:
                raise ValueError("Dataset is empty.")


            return df


        except Exception as e:

            raise Custom_Exception(e, sys)



    # --------------------------------------------------
    # 2. INITIATE DATA INGESTION
    # --------------------------------------------------

    def initiate_data_ingestion(self):

        logging.info("Entered the Data Ingestion Component.")


        try:

            # Read the source dataset

            source_path = (self.ingestion_config.source_data_path)


            if not source_path.is_file():
                raise FileNotFoundError(f"Dataset not found at: {source_path}")


            df = pd.read_csv(source_path)


            logging.info("Source Dataset Loaded Successfully.")


            # Save the original raw dataset

            raw_path = (self.ingestion_config.raw_data_path)


            raw_path.parent.mkdir(parents=True, exist_ok=True)


            df.to_csv(raw_path, index=False, header=True)


            logging.info("Raw Dataset Saved Successfully.")


            # Validate the dataset

            df = self.validate_dataset(df)


            logging.info("Dataset Validation Completed.")


            # Create the classification target

            df = self.data_transformation.create_performance_indicator(df)


            target_column = (self.data_transformation.target_column)


            logging.info("Performance Indicator Created Successfully.")


            # Check target class distribution

            class_distribution = (df[target_column].value_counts())


            logging.info(
                f"Performance Class Distribution:\n{class_distribution}"
            )


            # Check whether every class has enough samples

            if (class_distribution < 2).any():
                raise ValueError(
                    "Every performance category must have at least 2 samples for stratified splitting."
                )


            # --------------------------------------------------
            # TRAIN TEST SPLIT
            # --------------------------------------------------

            logging.info("Train Test Split Initiated.")


            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42, stratify=df[target_column])


            # Save training dataset

            train_path = (self.ingestion_config.train_data_path)


            train_path.parent.mkdir(parents=True, exist_ok=True)


            train_set.to_csv(train_path, index=False, header=True)


            # Save testing dataset

            test_path = (self.ingestion_config.test_data_path)


            test_path.parent.mkdir(parents=True, exist_ok=True)


            test_set.to_csv(test_path, index=False, header=True)


            logging.info("Training and Testing Datasets Saved Successfully.")


            logging.info(f"Training Dataset Shape: {train_set.shape}")


            logging.info(f"Testing Dataset Shape: {test_set.shape}")


            logging.info("Data Ingestion Completed Successfully.")


            return (
                str(train_path),
                str(test_path)
            )


        except Exception as e:
            logging.error("Error occurred during Data Ingestion.")
            raise Custom_Exception(e, sys)



if __name__ == "__main__":
    obj = DataIngestion()
    obj.initiate_data_ingestion()
