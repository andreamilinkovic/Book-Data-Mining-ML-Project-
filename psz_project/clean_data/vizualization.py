import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

# Set display option to show all rows
pd.set_option('display.max_rows', None)

# Read data
file_path = '../data/vulkan_cleaned.csv'
df = pd.read_csv(file_path)

# --------------- PUBLISHER --------------- #

# Group by publisher and calculate the mean price
publisher_price_mean = df.groupby('publisher')['price'].mean().reset_index()

# Display the result
print(publisher_price_mean.sort_values(by='price', ascending=False, ignore_index=True))
print('')

# # Plotting the distribution of prices for each publisher
# plt.figure(figsize=(12, 8))
# sns.boxplot(x='price', y='publisher', data=df)
# plt.title('Price Distribution by Publisher')
# plt.xlabel('Price')
# plt.ylabel('Publisher')
# plt.show()

#
# # Plotting the average price for each publisher
# plt.figure(figsize=(14, 10))
# sns.barplot(x='price', y='publisher', data=publisher_price_mean.sort_values(by='price', ascending=False))
# plt.title('Average Book Price by Publisher')
# plt.xlabel('Average Price')
# plt.ylabel('Publisher')
# plt.show()

# --------------- CATEGORIES --------------- #

# Group by categories and calculate the mean price
categories_price_mean = df.groupby('categories')['price'].mean().reset_index()

# Display the result
print(categories_price_mean.sort_values(by='price', ascending=False, ignore_index=True))
print('')

# --------------- AUTHOR --------------- #

# Group by authors and calculate the mean price
authors_price_mean = df.groupby('authors')['price'].mean().reset_index()

# Display the result
print(authors_price_mean.sort_values(by='price', ascending=False, ignore_index=True))
print('')
