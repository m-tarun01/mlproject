
from src.components.data_transformation import Data_Transformation

train_path = "artifacts/train.csv"
test_path = "artifacts/test.csv"

obj = Data_Transformation()

train_arr, test_arr, preprocessor_path = (
    obj.initiate_data_transformation(
        train_path,
        test_path
    )
)

print("\n========== TRANSFORMATION RESULTS ==========")

print("Training Features Shape:", train_arr[0].shape)
print("Training Target Shape:", train_arr[1].shape)

print("Testing Features Shape:", test_arr[0].shape)
print("Testing Target Shape:", test_arr[1].shape)

print("Preprocessor Path:", preprocessor_path)

print("\nTraining Target Classes:")
print(set(train_arr[1]))

print("\nTesting Target Classes:")
print(set(test_arr[1]))

print("\n============================================")
