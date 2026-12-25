import numpy as np
import pandas as pd
demographics=pd.read_sas("data/P_DEMO.xpt",encoding="infer")
depression=pd.read_sas("data/P_DPQ.xpt",encoding="infer")
sleep=pd.read_sas("data/P_SLQ.xpt",encoding="infer")

print(demographics.head())
print(depression.head())
print(sleep.head())

print(demographics.shape)
print(depression.shape)
print(sleep.shape)

print(demographics.columns)
print(depression.columns)
print(sleep.columns)

print(demographics.dtypes)
print(depression.dtypes)
print(sleep.dtypes)

var1=demographics.isna().sum(axis=0)
var2=depression.isna().sum(axis=0)
var3=sleep.isna().sum(axis=0)

result1=(var1/demographics.shape[0])*100
result2=(var2/depression.shape[0])*100
result3=(var3/sleep.shape[0])*100
print(result1.round(2).sort_values(ascending=False).astype(str)+"%")
print(result2.round(2).sort_values(ascending=False).astype(str)+"%")
print(result3.round(2).sort_values(ascending=False).astype(str)+"%")

print(np.isin("SEQN",demographics.columns))
print(np.isin("SEQN",depression.columns))
print(np.isin("SEQN",sleep.columns))

print(demographics["SEQN"].isna().sum())
print(depression["SEQN"].isna().sum())
print(sleep["SEQN"].isna().sum())

print(demographics["SEQN"].nunique())
print(depression["SEQN"].nunique())
print(sleep["SEQN"].nunique())

print(demographics["SEQN"].duplicated().sum())
print(depression["SEQN"].duplicated().sum())
print(sleep["SEQN"].duplicated().sum())

print(demographics["SEQN"].shape[0] == demographics["SEQN"].nunique())
print(depression["SEQN"].shape[0] == depression["SEQN"].nunique())
print(sleep["SEQN"].shape[0] == sleep["SEQN"].nunique())

demographics_selected=demographics[["SEQN","RIAGENDR","RIDAGEYR","RIDRETH3","DMDEDUC2","DMDMARTZ","INDFMPIR"]]
print(demographics_selected.shape)	
	
depression_selected=depression[["SEQN","DPQ020","DPQ030","DPQ040","DPQ050","DPQ060","DPQ070","DPQ080","DPQ090","DPQ010"]]	
print(depression_selected.shape)

sleep_selected=sleep[["SEQN","SLD012","SLD013","SLQ040","SLQ050","SLQ120","SLQ030"]]
print(sleep_selected.shape)

print(demographics_selected.head())
print(depression_selected.head())
print(sleep_selected.head())

merged_dataset=pd.merge(demographics_selected,depression_selected, on="SEQN", how="inner")
final_dataset=pd.merge(merged_dataset,sleep_selected, on="SEQN",how="inner")
print(final_dataset)
print(final_dataset.shape)
print(final_dataset.head())
print(final_dataset["SEQN"].duplicated().sum())

missing_val=final_dataset.isna().sum(axis=0)
missing_val_in_per=missing_val/final_dataset.shape[0]
print(missing_val_in_per.round(2).sort_values(ascending=False).astype(str)+'%')
print(final_dataset.columns.isna())
missing=final_dataset.isna().sum()
print(missing[missing>0])
missing_value=final_dataset.isna().any(axis=1).sum()
print(missing_value)
print(final_dataset["DPQ010"].unique())
print(final_dataset["DPQ010"].value_counts(dropna=False))
print((final_dataset["DPQ010"]==7).sum())
print((final_dataset["DPQ010"]==9).sum())
final_dataset["DPQ010"]=final_dataset["DPQ010"].replace([7,9],np.nan)
print(final_dataset["DPQ010"])
print(final_dataset["DPQ010"].unique())
phq_columns=[column for column in final_dataset.columns if column.startswith("DPQ")]
print(phq_columns)
final_dataset[phq_columns]=final_dataset[phq_columns].replace([7,9],np.nan)
print(final_dataset[phq_columns])
for column in phq_columns:
    print(column,final_dataset[column].unique())

print(final_dataset[phq_columns].isin([7,9]).sum())    

personal_info=[
    column for column in demographics_selected.columns if column != "SEQN"]

print(personal_info)

sleep_list=[column for column in final_dataset if column.startswith("SL")]
print(sleep_list)

for column in personal_info + sleep_list:
    print(column,final_dataset[column].unique())

 
for column in personal_info + sleep_list:
    print(column,final_dataset[column].value_counts(dropna=False))

invalid_values={
    "DMDEDUC2":[7,9],
    "DMDMARTZ":[77,99],
    "SLQ030":[7,9],
    "SLQ040":[7,9],
    "SLQ050":[7,9],
    "SLQ120":[7,9]

}    
for column,codes in invalid_values.items():
    final_dataset[column]=final_dataset[column].replace(codes,np.nan)
    print(column,final_dataset[column].isin(codes).sum()) 
    print(column, final_dataset[column].isna().sum())

print(final_dataset[phq_columns].isna().any(axis=1).sum())
print(((final_dataset[phq_columns].isna().any(axis=1).sum())/final_dataset.shape[0])*100)
rows_before = final_dataset.shape[0]
final_dataset=final_dataset.dropna(subset=phq_columns)
print(final_dataset)
print(rows_before)
print(final_dataset[phq_columns].isna().sum())
final={
    "RIAGENDR":	"Gender",
    "RIDAGEYR":	"Age",
    "RIDRETH3":	"Ethnicity",
    "DMDEDUC2":	"Education",
    "DMDMARTZ":	"Marital_Status",
    "INDFMPIR":	"Income_Poverty_Ratio",
    "SLD012":	"Weekday_Sleep_Hours",
    "SLD013":	"Weekend_Sleep_Hours",
    "DPQ010":	"Little_Interest",
    "DPQ020":	"Depressed_Mood",
    "DPQ030":	"Sleep_Problems",
    "DPQ040":	"Fatigue",
    "DPQ050":	"Appetite_Problems",
    "DPQ060":	"Feelings_of_Worthlessness",
    "DPQ070":	"Concentration_Problems",
    "DPQ080":	"Psychomotor_Changes",
    "DPQ090":	"Thoughts_of_Death_or_Self_Harm",
    "SLQ030":	"Snoring_Frequency",
    "SLQ040":	"Snorting_or_Stopped_Breathing",
    "SLQ050":	"Trouble_Sleeping",
    "SLQ120":	"Daytime_Sleepiness"
}
final_dataset=final_dataset.rename(columns=final)
print(final_dataset)
print(final_dataset.columns)
print(final_dataset.shape)
phq_columns=[final[column] for column in phq_columns]
print(phq_columns)
print(final_dataset[phq_columns].head())
final_dataset["PHQ9_Score"]=final_dataset[phq_columns].sum(axis=1)
print(final_dataset["PHQ9_Score"].head())
for column in phq_columns:
    print(column, final_dataset[column].unique())
final_dataset[phq_columns] = final_dataset[phq_columns].round().astype(int)
final_dataset["PHQ9_Score"]=final_dataset[phq_columns].sum(axis=1)
print(final_dataset[phq_columns].head())
print(final_dataset["PHQ9_Score"].head())
def classify_depression(score):
    if 0<=score<=4:
        return "Minimal"
    elif 5<=score<=9:
        return "Mild"
    elif 10<=score<=14:
        return "Moderate"
    elif 15<= score <=19:
        return "Moderately Severe"
    elif 20<=score<=27:
        return "Severe"
    else:
        return "Invalid Score"
    
final_dataset["Depression_Severity"]=final_dataset["PHQ9_Score"].apply(classify_depression)
print(final_dataset["Depression_Severity"])
print(final_dataset.shape)
final_dataset = final_dataset.reset_index(drop=True)
print(final_dataset[["PHQ9_Score","Depression_Severity"]])
def binary_calssification(score):
    if 0<=score<10:
        return 0
    elif 10<=score<=27:
        return 1
    else:
        return "Invalid Score"
final_dataset["Depression_Target"]=final_dataset["PHQ9_Score"].apply(binary_calssification)
print(final_dataset["Depression_Target"])
print(final_dataset["PHQ9_Score"].between(0, 27).all())
print(final_dataset[["Depression_Target","PHQ9_Score","Depression_Severity"]].isna().sum())
print(final_dataset["Depression_Severity"].value_counts())
print(final_dataset["Depression_Target"].value_counts(normalize=True)*100)
final_dataset.to_csv("data/cleaned_dataset.csv",index=False)
saved_data = pd.read_csv("data/cleaned_dataset.csv")
print(saved_data)