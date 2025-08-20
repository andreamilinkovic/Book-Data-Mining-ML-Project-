import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Set display option to show all rows and all columns
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

# Read data
file_path = '../data/vulkan_preprocessed.csv'
df = pd.read_csv(file_path)

# Initialize the MinMaxScaler
scaler = MinMaxScaler()

# Normalize the specified columns
columns_to_normalize = ['year', 'pages', 'publisher_encoded', 'categories_encoded', 'authors_encoded']
df[columns_to_normalize] = scaler.fit_transform(df[columns_to_normalize])

# Drop the original columns and rename the encoded columns
df.drop(columns=['publisher', 'categories', 'authors', 'title', 'description', 'format'], inplace=True)
df.rename(columns={
    'publisher_encoded': 'publisher',
    'categories_encoded': 'categories',
    'authors_encoded': 'authors'
}, inplace=True)

# Reorder columns to place 'price' at the beginning
columns = ['price'] + [col for col in df.columns if col != 'price']
df = df[columns]

# ------------ SAVE DATA ------------ #

# Define file paths for saving
csv_file_path = '../data/vulkan_normalized.csv'
json_file_path = '../data/vulkan_normalized.json'

# Save preprocessed data
df.to_csv(csv_file_path, index=False)
df.to_json(json_file_path, orient='records')
