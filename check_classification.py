
import pandas as pd

df = pd.read_csv("outputs/ticket_classification.csv")

wrong = df[df["few_shot"] != df["true_category"]]

print("Number of wrong predictions:", len(wrong))

print("\nFour incorrect predictions:")
print(
    wrong[
        ["ticket_id", "true_category", "few_shot"]
    ].to_string(index=False)
)