import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt


# Read data
file_path = '../data/vulkan_normalized.csv'
df = pd.read_csv(file_path)

# Heatmap
features = ['year', 'pages', 'cover', 'publisher', 'categories', 'authors', 'price']
plt.figure(figsize=(8, 6))
sns.heatmap(df[features].corr(), annot=True, cmap='rocket')

plt.title('Heatmap')

plt.savefig('heatmap.png')

plt.show()
