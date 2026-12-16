# Student Performance Indicator 🎓

An End-to-End Machine Learning Classification Project that predicts a student's overall academic performance category using demographic and educational background features.

The project demonstrates a complete machine learning workflow, including data ingestion, preprocessing, model training, hyperparameter tuning, evaluation, model serialization, and deployment-ready web application development using Flask.

---

## 📌 Project Overview

The **Student Performance Indicator** is a machine learning application designed to estimate a student's overall performance category based on selected educational and background characteristics.

Instead of predicting individual subject scores, the application classifies students into four performance categories.

### Performance Categories

| Category | Average Score |
|---|---|
| Needs Improvement | Below 40 |
| Developing | 40 – 59.99 |
| Proficient | 60 – 79.99 |
| Advanced | 80 – 100 |

**Note:** These thresholds are project-defined categories for educational and exploratory purposes. They are not official academic grading standards.

---

## 🎯 Project Objectives

- Develop an end-to-end machine learning classification pipeline.
- Perform data validation, preprocessing, and feature engineering.
- Compare multiple classification algorithms.
- Implement hyperparameter tuning using GridSearchCV.
- Evaluate models using classification metrics.
- Build a reusable prediction pipeline.
- Develop an interactive web application using Flask.
- Generate a dynamic model performance dashboard.
- Prepare the application for cloud deployment.

---

## 📊 Dataset Information

**Dataset:** Students Performance in Exams

**Source:** [Kaggle – Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)

The dataset contains 1,000 student records and the following features:

| Feature | Description |
|---|---|
| gender | Gender of the student |
| race_ethnicity | Ethnicity group |
| parental_level_of_education | Parent's highest education level |
| lunch | Type of lunch |
| test_preparation_course | Test preparation status |
| math_score | Mathematics score |
| reading_score | Reading score |
| writing_score | Writing score |

### Target Variable Engineering

The target variable, `performance_indicator`, is generated using the average of the three subject scores.

\[
AverageScore = \frac{Math + Reading + Writing}{3}
\]

The average score is then mapped into one of the four performance categories.

**Important:** Subject scores are excluded from model input features because they are used to generate the target variable. This prevents target leakage.

### Features Used for Prediction

The primary model uses three categorical input features:

- `parental_level_of_education`
- `lunch`
- `test_preparation_course`

Gender and ethnicity are excluded from the primary prediction model.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Dill |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Development Environment | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

---

## 🤖 Machine Learning Workflow

The project follows a modular end-to-end machine learning architecture.

### 1. Data Ingestion

- Load the original dataset.
- Validate required columns and data types.
- Check missing values and score ranges.
- Generate the target variable.
- Perform stratified train-test splitting.
- Save training, testing, and raw datasets.

### 2. Data Transformation

- Separate input features and target variable.
- Handle missing categorical values using SimpleImputer.
- Apply OneHotEncoder.
- Use ColumnTransformer for preprocessing.
- Fit preprocessing only on training data.
- Transform training and testing datasets.

### 3. Model Training

The following classification algorithms are evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors
- Support Vector Classifier (SVC)
- Gradient Boosting Classifier

### 4. Hyperparameter Tuning

GridSearchCV is used to optimize model hyperparameters.

Configuration:

- Cross-validation: StratifiedKFold
- Number of folds: 5
- Scoring metric: Macro F1-score
- Random state: 42

The best-performing model is selected based on cross-validation Macro F1-score.

### 5. Model Evaluation

The selected model is evaluated on the held-out test dataset.

Evaluation metrics include:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Classification Report
- Confusion Matrix

The evaluation results are exported to a JSON file for use in the Flask dashboard.

### 6. Prediction Pipeline

The prediction pipeline loads the saved preprocessing object and trained model to process new inputs and generate predictions.

### 7. Flask Web Application

The application provides:

- Student performance prediction form.
- Input validation.
- Prediction result display.
- Category-specific explanations.
- Model performance dashboard.
- Navigation between prediction and performance pages.

---

## 📈 Model Evaluation

The current selected model is **Support Vector Classifier (SVC)**.

### Current Evaluation Results

| Metric | Score |
|---|---:|
| Cross-Validation Macro F1 | 33.36% |
| Test Accuracy | 34.50% |
| Test Macro Precision | 29.59% |
| Test Macro Recall | 40.81% |
| Test Macro F1 | 28.97% |
| Test Weighted F1 | 35.76% |

These results represent the current experimental model and may change after further development and retraining.

### Important Observations

- The model currently has limited predictive performance.
- The input dataset has an imbalanced target distribution.
- The smallest performance category has very few observations.
- Three categorical input features provide limited information for predicting overall academic performance.

The results should be interpreted cautiously. Further experiments involving feature analysis, baseline comparison, class imbalance investigation, and model improvements are necessary.

---

## 🖥️ Application Interface

The application contains two main interfaces:

### 1. Student Performance Prediction

Users can enter the required student information and receive a predicted performance category.

### 2. Model Performance Dashboard

The dashboard presents:

- Selected machine learning model.
- Cross-validation Macro F1-score.
- Test evaluation metrics.
- Class-wise classification report.
- Confusion matrix.
- Model limitations.

---

## 📂 Project Structure

```text
ml-project/
│
├── artifacts/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   ├── train.csv
│   ├── test.csv
│   ├── raw.csv
│   └── evaluation_report.json
│
├── logs/
│
├── notebook/
│   ├── data/
│   │   └── stud.csv
│   └── ...
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── pipeline/
│   │   └── predict_pipeline.py
│   │
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
│
├── pipeline/
│   └── train_pipeline.py
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── app.js
│   └── images/
│
├── templates/
│   ├── home.html
│   └── performance.html
│
├── temporary/
│   └── test_prediction.py
│
├── application.py
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure above represents the main project components. Update filenames if your final repository differs.*

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/student-performance-indicator.git
```

### 2. Navigate to the Project Directory

```bash
cd student-performance-indicator
```

### 3. Create a Virtual Environment

```bash
python -m venv ml_venv
```

### 4. Activate the Environment

**Windows CMD:**

```cmd
ml_venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Training Pipeline

```bash
python pipeline/train_pipeline.py
```

This executes the training workflow and generates the required model artifacts and evaluation report.

### 7. Start the Flask Application

```bash
python application.py
```

Open your browser:

**Prediction Application:** http://127.0.0.1:5000/

**Model Performance Dashboard:** http://127.0.0.1:5000/performance

---

## 🔮 Future Improvements

- Improve predictive performance through additional feature investigation.
- Establish and compare majority-class and other baseline models.
- Investigate class imbalance and minority-class performance.
- Add automated unit and integration testing.
- Improve model interpretability using feature importance and explainability techniques.
- Implement continuous integration and deployment (CI/CD).
- Deploy the Flask application on AWS Cloud.
- Improve monitoring, logging, and application reliability.

---

## ⚠️ Disclaimer

This project is developed for educational, experimental, and portfolio demonstration purposes.

The predictions are estimates based on a limited dataset and selected categorical features. They should not be used as definitive judgments of student ability or for high-stakes educational decisions.

The performance categories are project-defined and do not represent official academic standards.

---

## 👨‍💻 Author

**Tarun Mahor**

B.Com (Hons.) | Data Science & Machine Learning Enthusiast

Interested in Machine Learning, Applied AI, Data Science, and Cloud Technologies.

- GitHub: [Your GitHub Profile](https://github.com/m-tarun01)
- LinkedIn: [Your LinkedIn Profile](https://www.linkedin.com/in/tarun-mahor/)
- Portfolio: [Data Science Portfolio](https://www.datascienceportfol.io/tmahor507)

---

⭐ If you find this project interesting, consider giving the repository a star.

**Built with Python, Machine Learning, and Flask.**
