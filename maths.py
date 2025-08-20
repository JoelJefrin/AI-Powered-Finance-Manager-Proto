import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error

data = pd.read_csv("student_finance_dataset.csv")

X = data[["Starting_Balance"]]  
y = data[["Food", "Rent", "Transport", "Entertainment", "Books", "Savings", "Others"]]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42))
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"Mean Absolute Error: {mae:.2f}")

new_balance = pd.DataFrame({"Starting_Balance": [10000]})
predicted_allocation = model.predict(new_balance)

categories = ["Food", "Rent", "Transport", "Entertainment", "Books", "Savings", "Others"]
prediction_dict = dict(zip(categories, predicted_allocation[0]))

print("\nBudget suggestion for student with 10,000 balance:")
for cat, value in prediction_dict.items():
    print(f"{cat}: {int(value)}")
