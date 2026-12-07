import os
import sys
from dataclasses import dataclass

from catboost import CatBoostRegressor

from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.exception import Custom_Exception
from src.logger import logging
from src.utils import save_object, evaluate_models


@dataclass
class Model_Trainer_Config:
    trained_model_file_path = os.path.join('artifacts' , 'model.pkl')
    

class Model_Trainer:
    def __init__(self):
        self.model_trainer_config = Model_Trainer_Config()
        
        
    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting Training and Testing Input Data.....")
            X_train, Y_train, X_test, Y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )
            
            models = {
                "Linear Regression": LinearRegression(),
                "Gradient Boosting" : GradientBoostingRegressor(),
                "K-Neighbors Regressor": KNeighborsRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Random Forest Regressor": RandomForestRegressor(),
                "XGBRegressor": XGBRegressor(), 
                "CatBoosting Regressor": CatBoostRegressor(verbose=False),
                "AdaBoost Regressor": AdaBoostRegressor()
            }    
        
            model_report:dict = evaluate_models(xtrain = X_train , ytrain = Y_train,
                                               xtest = X_test , ytest = Y_test,
                                               models = models)
            
            
            logging.info("Model Report:")
            
            for model_name, score in model_report.items():
                logging.info(f"{model_name}: {score:.4f}")
            
            ## To get Best Model Score from Dict
            best_model_score = max(sorted(model_report.values()))
            
            ## To get Best Model Name from Dict
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            
            best_model = models[best_model_name]
            
            if best_model_score < 0.6:
                raise Custom_Exception("No Best Model Found....")
            logging.info("Best found Model on both Traning and Testing dataset....")
            
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )
            
            
            predicted = best_model.predict(X_test)
            
            r2_square = r2_score(Y_test, predicted)
            return r2_square
            
        except Exception as e:
            raise Custom_Exception(e, sys)