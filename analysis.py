import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

df = pd.read_csv('insurance.csv')
columns = list(df)
print(columns)
print(len(df))

#explolatory data analysis
mean_age = df["age"].min()
print(mean_age)
mean_bmi = df["bmi"].min()
print(mean_bmi)
mean_charges = df["charges"].min()
print(mean_charges)

median_age = df["age"].max()
print(median_age)
median_bmi = df["bmi"].max()
print(median_bmi)
median_charges = df["charges"].max()
print(median_charges)

### HISTOGRAMS
def distribution(column, ax, bins):
    sns.histplot(df[column], ax=ax, kde=False, bins=bins)
    ax.axvline(df[column].mean(), label="mean", linestyle='-', color="orange")
    ax.axvline(df[column].median(), label="median", linestyle='-', color="green")

    ax.set_title("Distribution of " + column.capitalize())
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    ax.legend()
    

fig, axes = plt.subplots(1, 3, figsize=(14, 5)) 
axes = axes.flatten()

age_bins = df.age.max()-df.age.min()
distribution("age", axes[0], age_bins)
bmi_bins = int(df.bmi.max()-df.bmi.min())
distribution("bmi", axes[1], bmi_bins)
charges_bins = int((df.charges.max()-df.charges.min())/1000)
distribution("charges", axes[2], charges_bins)
pic_name = "basic_hists"
plt.tight_layout()
fig.savefig(pic_name, dpi=300)
plt.show()
plt.close()

### BARCHARTS
def counts(column, ax):
    #df[column].value_counts().plot.pie(autopct='%1.1f%%', ax=ax, startangle=90, shadow=True)
    counts = df[column].value_counts()

    color_grad = ["#3380b3", "#f08324"]
    cmap = LinearSegmentedColormap.from_list("my_cmap", color_grad)
    
    colors = [cmap(i) for i in np.linspace(0,1, len(counts))]
    counts.plot.bar(ax=ax, color=colors)

    total = counts.sum()
    for i, v in enumerate(counts):
        ax.text(i, v, f"{v/total:.1%}",
                ha='center', va='bottom')
        
    ax.set_title(column.capitalize())
    plt.ylabel('')  # hides y-axis label
    
fig, axes = plt.subplots(2, 2, figsize=(12, 10)) 
axes = axes.flatten()

counts("sex", axes[0])
counts("smoker", axes[1])
counts("region", axes[2])
counts("children", axes[3])
plt.tight_layout()
fig.savefig("basci_barcharts", dpi=300)
plt.show()
plt.close()

### HEATMAP
df_encoded = df.copy()
df_encoded['sex'] = df_encoded['sex'].map({'male': 0, 'female': 1})
df_encoded['smoker'] = df_encoded['smoker'].map({'no': 0, 'yes': 1})

corr = df_encoded.corr(numeric_only=True)

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("heatmap", dpi=300)
plt.show()
plt.close()