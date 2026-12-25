import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df=pd.read_csv("data/cleaned_dataset.csv")
print(df.shape)
print(df.dtypes)
print(df.describe())
print(df["Age"].mean(),df["Age"].min(),df["Age"].max())
print(df["Gender"].value_counts())
print(df["Weekday_Sleep_Hours"].mean())
print(df["Weekend_Sleep_Hours"].mean())
print(df["Depression_Severity"].value_counts())
plt.hist(df["Age"], bins=10)
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.title("Age Distribution")
#plt.show()
print(df.groupby("Depression_Target")["Weekday_Sleep_Hours"].mean())
print(df.groupby("Depression_Target")["Weekend_Sleep_Hours"].mean())
print(df.groupby("Depression_Target")["Age"].mean())
print(df.groupby("Depression_Target")["Income_Poverty_Ratio"].mean())

print(df.groupby("Gender")["Depression_Target"].mean()*100)

print(df.groupby("Trouble_Sleeping")["Depression_Target"].mean() * 100)
print(df["Age"].corr(df["PHQ9_Score"]))
print(df["Weekday_Sleep_Hours"].corr(df["PHQ9_Score"]))
print(df["Weekend_Sleep_Hours"].corr(df["PHQ9_Score"]))
print(df["Income_Poverty_Ratio"].corr(df["PHQ9_Score"]))
print(df["Weekday_Sleep_Hours"].corr(df["Weekend_Sleep_Hours"]))

columns = [
    "Age",
    "Weekday_Sleep_Hours",
    "Weekend_Sleep_Hours",
    "Income_Poverty_Ratio",
    "PHQ9_Score"
]

correlation_matrix = df[columns].corr()

print(correlation_matrix.round(3))

plt.figure(figsize=(10, 7))

plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar()

plt.xticks(range(len(columns)), columns, rotation=90)

plt.yticks(range(len(columns)), columns)


plt.title("Correlation Matrix")

plt.tight_layout()

plt.show()

target_var=df["Depression_Target"].value_counts()
plt.bar(target_var.index, target_var.values)
plt.xticks([0,1], [0,1])
plt.xlabel("Depression Target")
plt.ylabel("Number of Participants")
plt.title("Depression Target Distribution")
plt.tight_layout()
plt.show()

gender_depression=df.groupby("Gender")["Depression_Target"].mean()*100
plt.figure(figsize=(10, 7))
plt.bar(gender_depression.index, gender_depression.values)
plt.xticks([1,2], ["Male", "Female"])
plt.xlabel("Gender")
plt.ylabel("Percentage (%)")
plt.title("Depression Symptoms by Gender")
plt.tight_layout()
plt.show()

sleep_depression=df.groupby("Trouble_Sleeping")["Depression_Target"].mean()*100
plt.figure(figsize=(10, 7))
plt.bar(sleep_depression.index, sleep_depression.values)
plt.xticks([1,2], ["Trouble Sleeping", "No Trouble Sleeping"])
plt.xlabel("Trouble or Not")
plt.ylabel("Percentage (%)")
plt.title("Depression Symptoms by Sleep Troubles")
plt.tight_layout()
plt.show()