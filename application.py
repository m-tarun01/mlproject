import json
import os


from flask import Flask, request, render_template

from src.pipeline.predict_pipeline import CustomData, Predict_Pipeline

application = Flask(__name__)

app = application

ALLOWED_VALUES = {
    "parental_level_of_education": [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ],

    "lunch": [
        "standard",
        "free/reduced"
    ],

    "test_preparation_course": [
        "none",
        "completed"
    ]
}


def load_evaluation_report():

    report_path = os.path.join(
        "artifacts",
        "evaluation_report.json"
    )

    if not os.path.exists(report_path):
        return None

    with open(report_path, "r", encoding="utf-8") as file:
        return json.load(file)


# Route for Home Page
@app.route('/')
def index():
    return render_template('home.html')


# Route for Prediction
@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():

    if request.method == 'GET':
        return render_template('home.html')

    try:
        # Collect form data
        form_data = {
            "parental_level_of_education":
                request.form.get("parental_level_of_education", "").strip(),

            "lunch":
                request.form.get("lunch", "").strip(),

            "test_preparation_course":
                request.form.get("test_preparation_course", "").strip()
        }

        # Backend validation
        for field, allowed_values in ALLOWED_VALUES.items():

            if not form_data[field]:
                return render_template(
                    'home.html',
                    error=f"Please select {field.replace('_', ' ')}."
                )

            if form_data[field] not in allowed_values:
                return render_template(
                    'home.html',
                    error=f"Invalid value selected for {field.replace('_', ' ')}."
                )

        # Create prediction input
        data = CustomData(**form_data)

        pred_df = data.get_data_as_data_frame()

        # Generate prediction
        predict_pipeline = Predict_Pipeline()
        predictions, probabilities = predict_pipeline.predict(pred_df)

        result = predictions[0]

        return render_template(
            'home.html',
            results=result
        )

    except Exception:
        application.logger.exception("Prediction request failed.")

        return render_template(
            'home.html',
            error="Unable to generate prediction. Please try again."
        ), 500


@app.route('/performance')
def model_performance():

    evaluation_report = load_evaluation_report()

    if evaluation_report is None:
        return "Evaluation report not found. Train the model first.", 404

    return render_template(
        "performance.html",
        report=evaluation_report
    )



if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)
