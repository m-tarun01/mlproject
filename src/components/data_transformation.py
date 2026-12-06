import sys
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.exception import Custom_Exception
from src.logger import logging
from src.utils import save_object


@dataclass
class Data_Tranformation_Config:
    preprocessor_obj_file_path = os.path.join('artifacts', "preprocessor.pkl")
    
class Data_Transformation:
    def __init__(self):
        self.data_transformation_config = Data_Tranformation_Config()
        
        
    def get_data_transformer_object(self):
        
        '''
        This Function is responsible for Data Tranformation....
        
        '''
        
        
        try:
            numerical_feature = ["reading_score" , "writing_score"]
            categorical_feature = [
                "gender",
                "race_ethnicity",
                "parental_level_of_education",
                "lunch",
                "test_preparation_course"
            ]
            
            num_pipeline = Pipeline(
                steps=[
                    ("Imputer", SimpleImputer(strategy="median")),
                    ("Scaler", StandardScaler())
                ]
            )
            
            cat_pipeline = Pipeline(
                steps=[
                    ("Imputer", SimpleImputer(strategy="most_frequent")),
                    ("One_Hot_Encoder" , OneHotEncoder()),
                    ("Scaling" , StandardScaler(with_mean=False))
                ]
            )
            
            logging.info(f"Categorical Column: {categorical_feature}")
            
            logging.info(f"Numerical Column: {numerical_feature}")
            
            preprocessor = ColumnTransformer(
                [
                    ("Num_Pipeline" , num_pipeline, numerical_feature),
                    ("Cat_Pipeline", cat_pipeline, categorical_feature)
                ]
            )
            
            
            return preprocessor
            
        except Exception as e:
            raise Custom_Exception(e, sys)
        
        
    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            
            logging.info("Read Train and Test Data is Completed...!")
            
            logging.info("Obtaining Preprocessing Object...!")
            
            preprocessor_obj = self.get_data_transformer_object()
            
            target_columns_name = "math_score"
            numerical_columns = ["reading_score" , "writing_score"]
            
            
            input_feature_train_df = train_df.drop(columns = [target_columns_name])
            target_feature_train_df = train_df[target_columns_name]
            
            
            input_feature_test_df= test_df.drop(columns=[target_columns_name])
            target_feature_test_df= test_df[target_columns_name]
            
            
            logging.info(f"Applying preprocessing object on training dataframe and testing dataframe...")
            
            
            
            input_feature_train_arr = preprocessor_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor_obj.transform(input_feature_test_df)
            
            
            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            
            test_arr = np.c_[
                input_feature_test_arr, np.array(target_feature_test_df)
            ]
            
            
            logging.info(f"Saved Preprocessing Object...!")
            
            
            save_object(
                file_path = self.data_transformation_config.preprocessor_obj_file_path,
                obj = preprocessor_obj
            )
            
            
            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )
            
            
        except Exception as e:
            raise Custom_Exception(e, sys)