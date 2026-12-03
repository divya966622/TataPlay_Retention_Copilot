
import pandas as pd

# Load ticket data
tickets = pd.read_csv("data/raw/tickets.csv")

# Load few-shot examples
examples = pd.read_csv("data/raw/few_shot_examples.csv")

print("TICKETS DATA")
print("Shape:", tickets.shape)
print("Columns:", tickets.columns.tolist())
print(tickets.head())

print("\nFEW-SHOT EXAMPLES")
print("Shape:", examples.shape)
print("Columns:", examples.columns.tolist())
print(examples.head(13).to_string(index=False))