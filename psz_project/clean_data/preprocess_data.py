import pandas as pd

# Set display option to show all rows and all columns
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

# Read data
file_path = '../data/vulkan_cleaned.csv'
df = pd.read_csv(file_path)

# --------------- PUBLISHER --------------- #
# publisher_counts = df['publisher'].value_counts()
# df['publisher_encoded'] = df['publisher'].map(publisher_counts)

# Compute the mean price for each publisher
publisher_price_mean = df.groupby('publisher')['price'].mean().reset_index()

# Create a dictionary for mapping publishers to their average prices
publisher_price_dict = publisher_price_mean.set_index('publisher')['price'].to_dict()

# Map the average prices to the publisher column
df['publisher_encoded'] = df['publisher'].map(publisher_price_dict)


# --------------- CATEGORIES --------------- #

# categories_counts = df['categories'].value_counts()
# df['categories_encoded'] = df['categories'].map(categories_counts)

# Compute the mean price for each category
categories_price_mean = df.groupby('categories')['price'].mean().reset_index()

# Create a dictionary for mapping categories to their average prices
categories_price_dict = categories_price_mean.set_index('categories')['price'].to_dict()

# Map the average prices to the categories column
df['categories_encoded'] = df['categories'].map(categories_price_dict)


# --------------- AUTHORS --------------- #

# author_counts = df['authors'].value_counts()
# df['authors_encoded'] = df['authors'].map(author_counts)

# Compute the mean price for each author
authors_price_mean = df.groupby('authors')['price'].mean().reset_index()

# Create a dictionary for mapping authors to their average prices
authors_price_dict = authors_price_mean.set_index('authors')['price'].to_dict()

# Map the average prices to the authors column
df['authors_encoded'] = df['authors'].map(authors_price_dict)


# Define file paths for saving
csv_file_path = '../data/vulkan_preprocessed.csv'
json_file_path = '../data/vulkan_preprocessed.json'

# Save preprocessed data
df.to_csv(csv_file_path, index=False)
df.to_json(json_file_path, orient='records')
