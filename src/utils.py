import os
import sys
from src.exception import Custom_Exception


import dill
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV



def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        
        os.makedirs(dir_path, exist_ok=True)
        
        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
            
            
    except Exception as e:
        raise Custom_Exception(e, sys)
    
    
    
# def evaluate_models(xtrain, ytrain, xtest, ytest, models, param):
#     try:
#         report = {}
        
#         for i in range(len(list(models))):
#             model = list(models.values())[i]
#             para=param[list(models.keys())[i]]
            
#             # gs = GridSearchCV()
#             # gs.fit(xtrain , ytrain)
            
#             gs = GridSearchCV(
#                 estimator=model,
#                 param_grid=para,
#                 cv=3,
#                 scoring='r2',
#                 n_jobs=-1
#             )
            
#             gs.fit(xtrain,ytrain)
            
#             model.set_params(**gs.best_params_)
            
#             model.fit(xtrain , ytrain)
            
#             # model.fit(xtrain, ytrain)  # Train model

#             y_train_pred = model.predict(xtrain)

#             y_test_pred = model.predict(xtest)

#             train_model_score = r2_score(ytrain, y_train_pred)

#             test_model_score = r2_score(ytest, y_test_pred)

#             report[list(models.keys())[i]] = test_model_score
            
#         return report
            
            
#     except Exception as e:
#         raise Custom_Exception(e, sys)
    

def load_object(file_path):
    try:
        with open(file_path, 'rb') as file_obj:
            return dill.load(file_obj)
    except Exception as e:
        raise Custom_Exception(e, sys)