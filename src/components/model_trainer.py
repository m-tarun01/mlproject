import os
import sys
from dataclasses import dataclass
import json


from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.exception import Custom_Exception
from src.logger import logging
from src.utils import save_object


@dataclass
class Model_Trainer_Config:

    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")
    evaluation_report_file_path: str = os.path.join("artifacts", "evaluation_report.json")


class Model_Trainer:

    def __init__(self):
        self.model_trainer_config = Model_Trainer_Config()


    def initiate_model_trainer(self, train_array, test_array):

        try:

            logging.info("Splitting Training and Testing Input Data.")


            # --------------------------------------------------
            # 1. SEPARATE INPUT FEATURES AND TARGET
            # --------------------------------------------------

            X_train, Y_train = train_array

            X_test, Y_test = test_array


            logging.info(f"Training Features Shape: {X_train.shape}")

            logging.info(f"Training Target Shape: {Y_train.shape}")

            logging.info(f"Testing Features Shape: {X_test.shape}")

            logging.info(f"Testing Target Shape: {Y_test.shape}")


            # Validate training and testing data

            if len(X_train) != len(Y_train):
                raise ValueError(
                    "Training features and targets have different numbers of samples."
                )


            if len(X_test) != len(Y_test):
                raise ValueError(
                    "Testing features and targets have different numbers of samples."
                )


            # --------------------------------------------------
            # 2. DEFINE CLASSIFICATION MODELS
            # --------------------------------------------------

            models = {

                "Logistic Regression": LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced"
                ),

                "Decision Tree": DecisionTreeClassifier(
                    random_state=42,
                    class_weight="balanced"
                ),

                "Random Forest": RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1
                ),

                "K-Neighbors Classifier": KNeighborsClassifier(),

                "Support Vector Classifier": SVC(
                    class_weight="balanced",
                    probability=True,
                    random_state=42
                ),

                "Gradient Boosting": GradientBoostingClassifier(
                    random_state=42
                )

            }


            # --------------------------------------------------
            # 3. DEFINE HYPERPARAMETER GRIDS
            # --------------------------------------------------

            params = {

                "Logistic Regression": {
                    "C": [0.1, 1, 10],
                    "solver": ["lbfgs"]
                },


                "Decision Tree": {
                    "criterion": ["gini", "entropy"],
                    "max_depth": [None, 5, 10],
                    "min_samples_split": [2, 5]
                },


                "Random Forest": {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 10],
                    "min_samples_split": [2, 5]
                },


                "K-Neighbors Classifier": {
                    "n_neighbors": [3, 5, 7, 9],
                    "weights": ["uniform", "distance"],
                    "metric": ["euclidean", "manhattan"]
                },


                "Support Vector Classifier": {
                    "C": [0.1, 1, 10],
                    "kernel": ["linear", "rbf"]
                },


                "Gradient Boosting": {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [2, 3]
                }

            }


            # --------------------------------------------------
            # 4. STRATIFIED CROSS-VALIDATION
            # --------------------------------------------------

            logging.info("Initializing Stratified Cross Validation.")


            class_counts = {}

            for label in set(Y_train):
                class_counts[label] = sum(Y_train == label)


            minimum_class_samples = min(class_counts.values())


            if minimum_class_samples < 5:
                raise ValueError(
                    "Each training class needs at least 5 samples for 5-fold cross-validation."
                )


            cv_strategy = StratifiedKFold(
                n_splits=5, shuffle=True, random_state=42
            )


            # --------------------------------------------------
            # 5. MODEL TRAINING AND HYPERPARAMETER TUNING
            # --------------------------------------------------

            model_report = {}

            best_estimators = {}


            for model_name, model in models.items():
                logging.info(f"Training Model: {model_name}")


                grid_search = GridSearchCV(
                    estimator=model,
                    param_grid=params[model_name],
                    scoring="f1_macro",
                    cv=cv_strategy,
                    n_jobs=-1,
                    verbose=0,
                    refit=True
                )


                grid_search.fit(X_train, Y_train)


                # Store best cross-validation score

                model_report[model_name] = (grid_search.best_score_)


                # Store the best fitted estimator

                best_estimators[model_name] = (grid_search.best_estimator_)


                logging.info(
                    f"{model_name} Best CV Macro F1: "
                    f"{grid_search.best_score_:.4f}"
                )


                logging.info(
                    f"{model_name} Best Parameters: "
                    f"{grid_search.best_params_}"
                )


            # --------------------------------------------------
            # 6. COMPARE MODELS
            # --------------------------------------------------

            logging.info("Model Comparison Report:")


            for model_name, score in model_report.items():
                logging.info(
                    f"{model_name}: {score:.4f}"
                )


            # Select best model using macro F1

            best_model_name = max(
                model_report,
                key=model_report.get
            )


            best_model_score = model_report[best_model_name]


            best_model = best_estimators[best_model_name]


            logging.info(
                f"Best Model Selected: {best_model_name}"
            )


            logging.info(
                f"Best Cross Validation Macro F1: "
                f"{best_model_score:.4f}"
            )


            # --------------------------------------------------
            # 7. FINAL TEST DATA EVALUATION
            # --------------------------------------------------

            logging.info("Evaluating Best Model on Testing Dataset.")


            predicted = best_model.predict(X_test)


            accuracy = accuracy_score(Y_test,predicted)


            precision = precision_score(
                Y_test,
                predicted,
                average="macro",
                zero_division=0
            )


            recall = recall_score(
                Y_test,
                predicted,
                average="macro",
                zero_division=0
            )


            macro_f1 = f1_score(
                Y_test,
                predicted,
                average="macro",
                zero_division=0
            )


            weighted_f1 = f1_score(
                Y_test,
                predicted,
                average="weighted",
                zero_division=0
            )


            logging.info(
                f"Test Accuracy: {accuracy:.4f}"
            )

            logging.info(
                f"Test Macro Precision: {precision:.4f}"
            )

            logging.info(
                f"Test Macro Recall: {recall:.4f}"
            )

            logging.info(
                f"Test Macro F1: {macro_f1:.4f}"
            )

            logging.info(
                f"Test Weighted F1: {weighted_f1:.4f}"
            )


            # Classification report

            report = classification_report(
                Y_test,
                predicted,
                output_dict=True,
                zero_division=0
                )

            logging.info(
                f"Classification Report:\n"
                f"{classification_report(Y_test, predicted, zero_division=0)}"
            )


            # Confusion matrix
            matrix = confusion_matrix(
                        Y_test,
                        predicted,
                        labels=best_model.classes_
                    )

            logging.info(f"Confusion Matrix:\n{matrix}")
            
            

            # --------------------------------------------------
            # SAVE MODEL EVALUATION REPORT
            # --------------------------------------------------

            evaluation_results = {

                "selected_model": best_model_name,

                "cross_validation_macro_f1": float(best_model_score),

                "test_metrics": {
                    "accuracy": float(accuracy),
                    "macro_precision": float(precision),
                    "macro_recall": float(recall),
                    "macro_f1": float(macro_f1),
                    "weighted_f1": float(weighted_f1)
                },

                "classification_report": report,

                "confusion_matrix": {
                    "labels": [str(label) for label in best_model.classes_],
                    "matrix": matrix.tolist()
                }
            }

            os.makedirs(
                os.path.dirname(
                self.model_trainer_config.evaluation_report_file_path
                ),
                exist_ok=True
            )

            with open(
                self.model_trainer_config.evaluation_report_file_path,"w",encoding="utf-8") as file:
                json.dump(evaluation_results,
                          file, indent=4
                        )

            logging.info("Evaluation Report Saved Successfully.")


            logging.info(f"Confusion Matrix:\n{matrix}")


            # --------------------------------------------------
            # 8. SAVE BEST MODEL
            # --------------------------------------------------

            save_object(
                file_path=(
                self.model_trainer_config.trained_model_file_path),
                obj=best_model
            )


            logging.info("Best Classification Model Saved Successfully.")


            logging.info("Model Training and Evaluation Completed.")


            # Return final test Macro F1 score

            return macro_f1


        except Exception as e:

            raise Custom_Exception(e, sys)
