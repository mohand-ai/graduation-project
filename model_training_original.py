import sklearn
print(sklearn.__version__)
import pandas as pd
import numpy as np

df = pd.read_csv("data/cleaned_dataset.csv")



features=['Gender', 'Age','Ethnicity', 'Education', 'Marital_Status',
       'Income_Poverty_Ratio', 
       'Weekday_Sleep_Hours', 'Weekend_Sleep_Hours',
       'Snorting_or_Stopped_Breathing', 'Trouble_Sleeping',
       'Daytime_Sleepiness', 'Snoring_Frequency']
x=df[features]
y=df["Depression_Target"]
print(x.shape)
print(y.shape)

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print( X_train.shape , X_test.shape, Y_train.shape, Y_test.shape)

print("Training Distribution:")
print(Y_train.value_counts(normalize=True) * 100)

print("Testing Distribution:")
print(Y_test.value_counts(normalize=True) * 100)

check_for_Xtrain=X_train[["Snoring_Frequency",
"Snorting_or_Stopped_Breathing",
"Daytime_Sleepiness",
"Trouble_Sleeping"]]
for column in check_for_Xtrain:
    print(column,check_for_Xtrain[column].unique())

sleep_columns = [
    "Snoring_Frequency",
    "Snorting_or_Stopped_Breathing",
    "Daytime_Sleepiness"
]

for column in sleep_columns:
    X_train[column] = X_train[column].round()
    X_test[column] = X_test[column].round()

    print(column)
    print("Training:", X_train[column].unique())
    print("Testing:", X_test[column].unique())
print(X_train.isna().sum())
print(X_train.isna().mean().sort_values(ascending=False) * 100)

features = [
    "Gender",
    "Age",
    "Ethnicity",
    "Education",
    "Marital_Status",
    "Income_Poverty_Ratio",
    "Weekday_Sleep_Hours",
    "Weekend_Sleep_Hours",
    "Snorting_or_Stopped_Breathing",
    "Trouble_Sleeping",
    "Daytime_Sleepiness",
    "Snoring_Frequency"
]

numerical_features=[
"Age",
"Income_Poverty_Ratio",
"Weekday_Sleep_Hours",
"Weekend_Sleep_Hours"

]

categorical_features = [
    "Gender",
    "Ethnicity",
    "Education",
    "Marital_Status",
    "Snorting_or_Stopped_Breathing",
    "Trouble_Sleeping",
    "Daytime_Sleepiness",
    "Snoring_Frequency"

]
from sklearn.impute import SimpleImputer

numerical_imputer = SimpleImputer(strategy="median")

categorical_imputer = SimpleImputer(
    strategy="constant",
    fill_value=-1
)

X_train_numerical = numerical_imputer.fit_transform(
    X_train[numerical_features]
)

X_test_numerical=numerical_imputer.transform(X_test[numerical_features])

print(X_train_numerical)
print(X_test_numerical)

X_train_categorical=categorical_imputer.fit_transform(
     X_train[categorical_features]
)

X_test_categorical=categorical_imputer.transform(
    X_test[categorical_features]
)

print(X_train_categorical)
print(X_test_categorical)

print(X_train_numerical.shape)
print(X_test_numerical.shape)
print(X_train_categorical.shape)
print(X_test_categorical.shape)

print(np.isnan(X_train_numerical).sum())
print(np.isnan(X_test_numerical).sum())
print(np.isnan(X_train_categorical).sum())
print(np.isnan(X_test_categorical).sum())

from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

X_train_encoded =encoder.fit_transform(X_train_categorical)

X_test_encoded =encoder.transform(X_test_categorical)

print(X_train_encoded.shape)
print(X_test_encoded.shape)

for column, categories in zip(categorical_features, encoder.categories_):
    print(column, categories)

print(encoder.get_feature_names_out(categorical_features))

for column, value in zip(
    numerical_features,
    numerical_imputer.statistics_
):
    print(column, value)