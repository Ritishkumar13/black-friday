import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor
data = pd.read_csv(r"C:\\Users\\user\\Downloads\\Black-Friday-Sales-Prediction-master\\Black-Friday-Sales-Prediction-master\\Data\\BlackFridaySales.csv")

print("FIRST 5 ROWS")
print(data.head())

print("\nDATA TYPES")
print(data.dtypes)
if 'Product_Category_2' in data.columns:
    data['Product_Category_2'] = data['Product_Category_2'].fillna(0)

if 'Product_Category_3' in data.columns:
    data['Product_Category_3'] = data['Product_Category_3'].fillna(0)
encoder = LabelEncoder()

categorical_columns = [
    'Gender',
    'Age',
    'City_Category',
    'Stay_In_Current_City_Years'
]

for column in categorical_columns:
    if column in data.columns:
        data[column] = encoder.fit_transform(data[column].astype(str))
remove_columns = []

if 'User_ID' in data.columns:
    remove_columns.append('User_ID')

if 'Product_ID' in data.columns:
    remove_columns.append('Product_ID')

data = data.drop(remove_columns, axis=1)
print("\nUPDATED DATA TYPES")
print(data.dtypes)
X = data.drop('Purchase', axis=1)
y = data['Purchase']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)
print("\nTRAINING MODEL...")

model.fit(X_train, y_train)

print("MODEL TRAINED SUCCESSFULLY")
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)

print("\nMEAN ABSOLUTE ERROR")
print(mae)
print("\nACTUAL vs PREDICTED")

for actual, predicted in zip(y_test.values[:10], predictions[:10]):
    print(actual, " --> ", round(predicted, 2))
plt.figure(figsize=(12,6))

plt.plot(y_test.values[:100], label='Actual')
plt.plot(predictions[:100], label='Predicted')

plt.title("Black Friday Sales Prediction")

plt.xlabel("Data Points")
plt.ylabel("Purchase Amount")

plt.legend()

plt.show()