
import sys
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.exception import Custom_Exception
from src.logger import logging
from src.utils import save_object


@dataclass
class Data_Tranformation_Config:

    preprocessor_obj_file_path: str = os.path.join(
        "artifacts", "preprocessor.pkl"
    )


class Data_Transformation:

    numerical_features = []

    categorical_features = [
        "parental_level_of_education",
        "lunch",
        "test_preparation_course"
    ]

    target_column = "performance_indicator"

    score_columns = [
        "math_score",
        "reading_score",
        "writing_score"
    ]

    performance_categories = [
        "Needs Improvement",
        "Developing",
        "Proficient",
        "Advanced"
    ]

    def __init__(self):

        self.data_transformation_config = Data_Tranformation_Config()


    def create_performance_indicator(self, df):

        """
        Create the target column using the average of
        math, reading and writing scores.

        This is a rule-based target creation step,
        not a machine learning prediction.
        """

        try:

            missing_columns = [
                column for column in self.score_columns
                if column not in df.columns
            ]

            if missing_columns:

                raise ValueError(
                    f"Missing Score Columns: {missing_columns}"
                )


            # Convert subject score columns into numeric values

            scores = df[self.score_columns].apply(pd.to_numeric, errors="coerce")


            # Validate missing or non-numeric values

            if scores.isna().any().any():
                raise ValueError("Missing or non-numeric subject scores found.")


            # Calculate average subject score

            average_score = scores.mean(axis=1)

            if average_score.isna().any():
                raise ValueError("Missing or Invalid Subject Score Found!")


            # Create performance categories

            expected_indicator = pd.cut(
                average_score,
                bins=[-np.inf, 40, 60, 80, np.inf],
                labels=self.performance_categories,
                right=False
            ).astype(str)


            # Validate existing target column if present

            if self.target_column in df.columns:
                existing_indicator = df[self.target_column].astype(str)

                if not existing_indicator.equals(expected_indicator):
                    raise ValueError(
                        "Existing performance_indicator does not match the defined score thresholds."
                    )

            else:
                df[self.target_column] = expected_indicator


            return df


        except Exception as e:
            raise Custom_Exception(e, sys)



    def get_data_transformer_object(self):

        """
        Create the preprocessing object.

        Numerical features:
            None in the primary model.

        Categorical features:
            Most frequent imputation.
            One-hot encoding.
        """

        try:

            logging.info(f"Categorical Features: {self.categorical_features}")

            logging.info(f"Numerical Features: {self.numerical_features}")


            cat_pipeline = Pipeline(
                steps=[
                    ("Imputer", SimpleImputer(strategy="most_frequent")),
                    ("One_Hot_Encoder", OneHotEncoder(handle_unknown="ignore"))
                ]
            )


            preprocessor = ColumnTransformer(
                [
                    ("Cat_Pipeline", cat_pipeline, self.categorical_features)
                ],
                remainder="drop"
            )


            return preprocessor


        except Exception as e:
            raise Custom_Exception(e, sys)



    def initiate_data_transformation(self, train_path, test_path):

        try:

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)


            logging.info("Training and Testing Data Loaded Successfully.")


            # Create or validate performance indicator

            train_df = self.create_performance_indicator(train_df)
            test_df = self.create_performance_indicator(test_df)


            logging.info("Performance Indicator Target Created/Validated.")


            # Validate required categorical features

            required_features = self.categorical_features

            for dataset_name, dataset in [("Training", train_df),
                                          ("Testing", test_df)]:

                missing_features = [column for column in required_features
                                    if column not in dataset.columns
                                    ]

                if missing_features:
                    raise ValueError(
                        f"{dataset_name} dataset is missing "
                        f"features: {missing_features}"
                    )


            # Separate input features and target

            input_feature_train_df = train_df[self.categorical_features]

            target_feature_train_df = train_df[self.target_column]


            input_feature_test_df = test_df[self.categorical_features]

            target_feature_test_df = test_df[self.target_column]


            logging.info("Input Features and Target Separated.")


            # Create preprocessing object

            preprocessor_obj = self.get_data_transformer_object()


            logging.info("Fitting Preprocessor on Training Data.")


            # Fit only on training data

            input_feature_train_arr = (preprocessor_obj.fit_transform(input_feature_train_df))


            # Transform testing data using fitted preprocessor

            input_feature_test_arr = (preprocessor_obj.transform(input_feature_test_df))


            # Convert sparse matrices to dense arrays

            if hasattr(input_feature_train_arr, "toarray"):
                input_feature_train_arr = (input_feature_train_arr.toarray())


            if hasattr(input_feature_test_arr, "toarray"):
                input_feature_test_arr = (input_feature_test_arr.toarray())


            # Keep X and y separate

            # This is important because target labels are strings.

            train_arr = (np.asarray(input_feature_train_arr),
                         target_feature_train_df.to_numpy()
            )


            test_arr = (np.asarray(input_feature_test_arr),
                        target_feature_test_df.to_numpy()
            )


            # Save fitted preprocessing object

            save_object(

                file_path=(self.data_transformation_config.preprocessor_obj_file_path),
                obj=preprocessor_obj
            )


            logging.info("Saved Preprocessing Object...!")


            logging.info(f"Training Feature Shape: {train_arr[0].shape}")

            logging.info(f"Testing Feature Shape: {test_arr[0].shape}")

            logging.info(f"Training Target Shape: {train_arr[1].shape}")

            logging.info(f"Testing Target Shape: {test_arr[1].shape}")


            return (train_arr,
                    test_arr,
                    self.data_transformation_config.preprocessor_obj_file_path
            )


        except Exception as e:

            raise Custom_Exception(e, sys)
