import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
num_emails = 1000
data = {
    'SubjectLine': np.random.choice(['Subject A', 'Subject B', 'Subject C'], size=num_emails),
    'Preheader': np.random.choice(['Preheader X', 'Preheader Y', 'Preheader Z'], size=num_emails),
    'OpenRate': np.random.uniform(0.1, 0.5, size=num_emails),
    'ClickThroughRate': np.random.uniform(0.01, 0.1, size=num_emails)
}
df = pd.DataFrame(data)
# --- 2. Data Analysis ---
# Group data by SubjectLine and Preheader and calculate average OpenRate and ClickThroughRate
result = df.groupby(['SubjectLine', 'Preheader'])[['OpenRate', 'ClickThroughRate']].mean()
#Find the best performing combination
best_combination = result.loc[result['OpenRate'].idxmax()]
print("Average Open and Click-Through Rates by Subject Line and Preheader:\n", result)
print("\nBest Performing Combination:\n", best_combination)
# --- 3. Visualization ---
# Create a bar plot of average open rates for each subject line
plt.figure(figsize=(10, 6))
sns.barplot(x='SubjectLine', y='OpenRate', data=df)
plt.title('Average Open Rates by Subject Line')
plt.xlabel('Subject Line')
plt.ylabel('Average Open Rate')
plt.savefig('open_rates_by_subject.png')
print("Plot saved to open_rates_by_subject.png")
# Create a heatmap of open rates for each subject/preheader combination
open_rate_pivot = df.groupby(['SubjectLine', 'Preheader'])['OpenRate'].mean().unstack()
plt.figure(figsize=(10, 6))
sns.heatmap(open_rate_pivot, annot=True, fmt=".2f", cmap="YlGnBu")
plt.title('Open Rates by Subject Line and Preheader')
plt.savefig('open_rates_heatmap.png')
print("Plot saved to open_rates_heatmap.png")
# Create a heatmap of click-through rates for each subject/preheader combination
click_rate_pivot = df.groupby(['SubjectLine', 'Preheader'])['ClickThroughRate'].mean().unstack()
plt.figure(figsize=(10,6))
sns.heatmap(click_rate_pivot, annot=True, fmt=".2f", cmap="YlGnBu")
plt.title('Click-Through Rates by Subject Line and Preheader')
plt.savefig('click_rates_heatmap.png')
print("Plot saved to click_rates_heatmap.png")