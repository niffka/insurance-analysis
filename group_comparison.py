import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('insurance.csv')
columns = list(df)
print(columns)
#print(df.head(5))



"""
Sex-Based Analysis
Do males or females pay more on average?
differences in bmi, age, or charges by sex
number of children vs charges
smoker/nonsmoker in bar plot

"""

cats = ["age", "bmi", "charges"]
women = df[df["sex"] == "female"]
men = df[df["sex"] == "male"]
print(women)


#BASIC GENDER COMPARISON
fig, ax = plt.subplots(len(cats), 1, figsize=(8, 10))

for i, cat in enumerate(cats):
    sns.boxplot(data=df, x="sex", y=cat, ax=ax[i], width=0.4, palette=["#eaa1ec", "#85c7e6"])
    ax[i].set_title(cat.capitalize() + " comparison")
plt.tight_layout()
plt.savefig("group_box_sex_comparison", dpi=300)
plt.show()

#gender with children vs chargers
fig, ax = plt.subplots(1, 2, figsize=(6, 8))
sns.scatterplot(data=women, x="children", y="charges", ax=ax[0], edgecolor="black", linewidth=0.1, color="#eaa1ec")
ax[0].set_title("women")
sns.scatterplot(data=men, x="children", y="charges", ax=ax[1], edgecolor="black", linewidth=0.1, color="#85c7e6")
ax[1].set_title("men")
fig.suptitle("Number of children and charges", fontsize=16)
plt.tight_layout()
plt.savefig("group_num_of_children_charges_by_sex", dpi=300)
plt.show()

sns.scatterplot(data=df, x="children", y="charges", hue="sex", edgecolor="black", linewidth=0.1, palette=["#eaa1ec", "#85c7e6"])
plt.title("Number of children and charges")
plt.tight_layout()
plt.savefig("group_num_of_children_charges_both", dpi=300)
plt.show()

#smoker/nonsmoker men/women vs charges in bar plot
gender_smoker_counts = pd.crosstab(df["sex"], df["smoker"])
print(gender_smoker_counts)
gender_smoker_reset = gender_smoker_counts.reset_index().melt(id_vars="sex", var_name="smoker", value_name="count")

fig, ax = plt.subplots(2, 1, figsize=(10,10))
palette   = ["#3380b3", "#f08324"] 
hue_order = ["no", "yes"]
sns.barplot(data=df, x="sex", y="charges", hue="smoker", ax=ax[0],
    palette=palette,
    hue_order=hue_order, alpha=1)
ax[0].set_title("Mean charges for women and men")
sns.barplot(data=gender_smoker_reset, x="sex", y="count", hue="smoker", ax=ax[1],
    palette=palette,
    hue_order=hue_order, alpha=1)
ax[1].set_title("Counts of smokers/nonsmokers for women and men")
plt.tight_layout()
plt.savefig("group_sex_smoker_avg_charges_count", dpi=300)
plt.show()

# total charges vs sex/smoker
summed = df.groupby(["sex", "smoker"])["charges"].sum().reset_index()
print(summed)
sns.barplot(data=summed, x="sex", y="charges", hue="smoker",
    palette=palette,
    hue_order=hue_order, alpha=1)
plt.title("Total charges by Sex and Smoker Status")
plt.tight_layout()
plt.savefig("group_total_charges_for_sex_smoker", dpi=300)
plt.show()



"""
Are there noticable differences in different regions?
"""

#smokers by region
smoker_counts = pd.crosstab(df["region"], df["smoker"])
#print(smoker_counts)

smoker_reset = smoker_counts.reset_index().melt(id_vars="region", var_name="smoker", value_name="count")
sns.barplot(data=smoker_reset, x="region", y="count", hue="smoker")
plt.title("Number of smoker/nonsmokers for each region")
plt.tight_layout()
plt.savefig("group_region_smoker", dpi=300)
plt.show()
