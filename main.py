import kagglehub
import pandas as pd
import os

# Download dataset
path = kagglehub.dataset_download("START-UMD/gtd")

# Check files
print(os.listdir(path))

# Build file path
file_path = os.path.join(path, "globalterrorismdb_0718dist.csv")

# Read dataset
df = pd.read_csv(file_path, encoding='latin1')

# Show first 5 rows
print(df.head())
# Select only needed columns
df = df[['iyear','country_txt','attacktype1_txt','nkill']]

# Rename columns (make it clean)
df.columns = ['Year','Country','AttackType','Killed']

# Handle missing values
df['Killed'] = df['Killed'].fillna(0)

print(df.head())
import matplotlib.pyplot as plt

# Count attacks per year
yearly = df.groupby('Year').size()

# Plot graph
plt.plot(yearly)
plt.title("Terrorism Attacks per Year")
plt.xlabel("Year")
plt.ylabel("Number of Attacks")
plt.show()