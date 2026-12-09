
from src.pipeline.predict_pipeline import (
    CustomData,
    Predict_Pipeline
)


# Create sample student input

student_data = CustomData(
    parental_level_of_education="bachelor's degree",
    lunch="standard",
    test_preparation_course="completed"
)


# Convert input into DataFrame

student_df = student_data.get_data_as_data_frame()

print("Input Data:")
print(student_df)


# Initialize prediction pipeline

predict_pipeline = Predict_Pipeline()


# Generate prediction

predictions, probabilities = predict_pipeline.predict(
    student_df
)


print("\nPredicted Performance:")
print(predictions[0])


if probabilities is not None:

    print("\nClass Probabilities:")

    model_classes = predict_pipeline

    print(probabilities)
