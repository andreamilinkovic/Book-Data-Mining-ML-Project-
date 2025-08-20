import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer

# Load the original data file
file_path = '../data/vulkan.csv'
df = pd.read_csv(file_path)

# Drop rows with missing values
df.dropna(inplace=True)

# Clean 'year' column
df = df[(df['year'] >= 1992) & (df['year'] <= pd.Timestamp.now().year)]
df['year'] = df['year'].astype(int)

# Clean 'pages' column
df['pages'] = df['pages'].astype(int)

# Clean and transform 'format' column
df['format'] = df['format'].str.replace(r'[\s,]', '', regex=True)
df['format'] = df['format'].str.replace('u00a0', '', regex=True)
df['format'] = df['format'].str.replace(r'x', '.', regex=True)
df['format'] = df['format'].str.replace(r'X', '.', regex=True)
df['format'] = df['format'].str.replace(r'[^0-9.]', '', regex=True)

# Filter categories and publishers based on frequency
df = df.groupby('categories').filter(lambda x: len(x) >= 90)
df = df.groupby('publisher').filter(lambda x: len(x) >= 20)

# Clean 'cover' column
pd.set_option('future.no_silent_downcasting', True)
df['cover'] = df['cover'].replace('Broš', 0)
df['cover'] = df['cover'].replace('Tvrd', 1)

# Define features and target
X = df[['year', 'pages', 'cover', 'authors', 'publisher', 'categories']].copy()
y = df['price']

# Define file paths for saving
csv_file_path = '../data/vulkan_cleaned.csv'
json_file_path = '../data/vulkan_cleaned.json'

# Save cleaned data
df.to_csv(csv_file_path, index=False)
df.to_json(json_file_path, orient='records')
