import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from scipy.stats import mannwhitneyu


df = pd.read_csv('insurance.csv')
columns = list(df)
print(columns)
print(df.head())

palette   = ["#3380b3", "#f08324"] 
hue_order = ["no", "yes"]

#BMI/smoker & Charges
sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", palette=palette, hue_order=hue_order)
plt.title("Charges compared to BMI for non/smokers")
plt.xlabel("BMI")
plt.ylabel("charges")
plt.tight_layout()
plt.savefig("advanced_charges_bmi", dpi=300)
plt.show()
plt.clf()
plt.close()


#Predictive Modeling Can i predict charges using the other columns?
df_encoded=df.copy()
df_encoded.drop("region", axis="columns", inplace=True)
df_encoded['sex'] = df_encoded['sex'].map({'male': 0, 'female': 1})
df_encoded['smoker'] = df_encoded['smoker'].map({'no': 0, 'yes': 1})


X = df_encoded[["age", "sex", "bmi", "children","smoker"]]
y = df_encoded["charges"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
print("MAE:", mae)

r2 = r2_score(y_test, y_pred)
print("R²:", r2)

errors = np.abs(y_test - y_pred)
colors = ["orange" if e > mae else "green" for e in errors]

plt.scatter(y_test, y_pred, color=colors, alpha=0.6, linewidths=0.2)
plt.xlabel("True Charges (y_test)")
plt.ylabel("Predicted Charges (y_pred)")
min_val = min(min(y_test), min(y_pred))
max_val = max(max(y_test), max(y_pred))
print(min_val, max_val)
plt.plot([min_val, max_val],[min_val, max_val], color= "green", linestyle="--")
plt.title("Predicted vs Actual charges")
plt.tight_layout()
plt.savefig("advanced_predicted_charges", dpi=300)
plt.show()
plt.clf()
plt.close()


'''
Are the effects of smoking on charges worse at higher ages or bmi?
'''
palette   = ["#3380b3", "#f08324"] 
hue_order = ["no", "yes"]

# Charges vs BMI
plt.figure(figsize=(14,6))
sns.scatterplot(data=df, x='bmi', y='charges', hue='smoker', alpha=0.5, palette=palette, hue_order=hue_order)
sns.lineplot(data=df, x='bmi', y='charges', hue='smoker', estimator='median', ci=None, palette=palette, hue_order=hue_order)
plt.title("Charges vs BMI by Smoker Status")
plt.tight_layout()
plt.savefig("advanced_charges_bmi_smoker_status", dpi=300)
plt.show()
plt.clf()
plt.close()

# Charges vs Age
plt.figure(figsize=(14,6))
sns.scatterplot(data=df, x='age', y='charges', hue='smoker', alpha=0.5, palette=palette, hue_order=hue_order)
sns.lineplot(data=df, x='age', y='charges', hue='smoker', estimator='mean', ci=None, palette=palette, hue_order=hue_order)
plt.title("Charges vs Age by Smoker Status")
plt.tight_layout()
plt.savefig("advanced_charges_age_smoker_status", dpi=300)
plt.show()
plt.clf()
plt.close()


'''
T-test: Are average charges different between smokers and non-smokers?
'''

print(df.bmi.min(), df.bmi.max())

bins = [15, 20, 25, 30, 35, 40, 45, 50, 55]
labels = ['15-20','20-25','25-30','30-35','35-40','40-45', '45-50', '50-55']
df['bmi_bin'] = pd.cut(df["bmi"], bins=bins, labels=labels)
print(df['bmi_bin'].value_counts())

mann_stats = []
mann_p_value = []
mann_effect_r = []
"""
t-test assumes normal-ish distribution of charges in each group.
If the data is very skewed (charges often are), you can use non-parametric test like mannwhitneyu instead.
Some bins with very fewer values, bins with enough values are heavily skewed.
We will try Mann-Whitney U.
"""
print("------------------------------------------------")
for label in labels:
    print("PRINT FOR LABEL : ", label)
    test_normality = df[df['bmi_bin'] == label]
    smokers = test_normality[test_normality['smoker'] == "yes"]['charges']
    print("SMOKERS HERE:", len(smokers))
    nonsmokers = test_normality[test_normality['smoker'] == "no"]['charges']
    print("NONSMOKERS HERE:", len(nonsmokers))

    stat, p = mannwhitneyu(smokers, nonsmokers, alternative="two-sided")
    print(f"Mann-Whitney U: stat={stat:.2f}, p={p:.4f}")
    mann_stats.append(f"{stat:.2f}")
    mann_p_value.append(f"{p:.5f}")

    n1 = len(smokers)
    n2 = len(nonsmokers)
    z = (stat - (n1*n2)/2) / np.sqrt((n1*n2*(n1+n2+1))/12)
    r = abs(z) / np.sqrt(n1+n2)
    mann_effect_r.append(f"{r:.2f}")
    print("Effect size r:", r)
    print("------------------------------------------------")

    #example of skewed bin
    fig, ax = plt.subplots(2, 1, figsize=(5,5))
    fig.suptitle("Charges distribution of BMI group " + label, fontsize=16)
    ax[0].set_title("Smokers")
    ax[1].set_title("Non-smokers")

    #setting X axis limit
    smokers_max = max(smokers)
    nonsmokers_max = max(nonsmokers)
    xmax = max(smokers_max, nonsmokers_max)
    bins = np.linspace(0, xmax, 21)
    ax[0].set_xlim(0, xmax + xmax*0.1)
    ax[1].set_xlim(0, xmax +  xmax*0.1)

    #setting Y axis limit
    smoker_bins, _, _ = ax[0].hist(smokers, bins=bins)
    nonsmoker_bins, _, _ = ax[1].hist(nonsmokers, bins=bins)
    smoker_bin_max = max(smoker_bins)
    nonsmoker_bin_max = max(nonsmoker_bins) 
    ymax = max(smoker_bin_max, nonsmoker_bin_max)
    ax[0].set_ylim(0, ymax + ymax*0.1)
    ax[1].set_ylim(0, ymax + ymax*0.1)
    pic_name = "advanced_" + label + "_BMI_group_charges_dist"
    plt.tight_layout()
    plt.savefig(pic_name, dpi=300)
    plt.show()

    
mann = pd.DataFrame({
    "BMI group": labels,
    "stat value": mann_stats,
    "p value": mann_p_value,
    "effect size r": mann_effect_r
})

fig, ax = plt.subplots(figsize=(6, 2))
ax.axis('off')  # hide axes

table = ax.table(
    cellText=mann.values,  
    colLabels=mann.columns,  
    cellLoc='center',
    loc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.5)

plt.savefig("mann_table", dpi=300, bbox_inches='tight')
plt.show()
    