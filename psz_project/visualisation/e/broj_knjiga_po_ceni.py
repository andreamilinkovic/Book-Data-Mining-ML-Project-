import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


global_values = 7 * [0]


def plot():
    df = pd.read_csv('../../data/vulkan_cleaned.csv')

    all_books_count = len(df)

    labels = ['<=500', '501-1500', '1501-3000', '3001-5000', '5000-10000', '10001-15000', '>=15001']

    for p in df['price'].tolist():
        if p is not None:
            update_values(p)
    values = global_values

    x = np.arange(len(labels))
    width = 0.75

    fig, ax = plt.subplots()
    colors = ['#C70039' if i % 2 == 0 else '#581845' for i in range(len(labels))]
    rects = ax.bar(x, values, width, color=colors)

    ax.set_title('Broj knjiga po ceni')
    ax.set_ylabel('Broj knjiga')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=5)
    ax.bar_label(rects, padding=1, fontsize=5)

    fig.tight_layout()
    plt.savefig('cena_knjiga_broj.png')
    plt.show()

    # percentages
    percentages = [100 * (value / float(all_books_count)) for value in values]

    fig, ax = plt.subplots()
    colors = ['#C70039' if i % 2 == 0 else '#581845' for i in range(len(labels))]
    rects = ax.bar(x, percentages, width, color=colors)

    ax.set_title('Procenat knjiga po ceni')
    ax.set_ylabel('Procenat knjiga')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)

    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.2f}%',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    fig.tight_layout()
    plt.savefig('cena_knjiga_procenat.png')
    plt.show()


def update_values(price):
    if price <= 500:
        global_values[0] += 1
    elif 501 <= price <= 1500:
        global_values[1] += 1
    elif 1501 <= price <= 3000:
        global_values[2] += 1
    elif 3001 <= price <= 5000:
        global_values[3] += 1
    elif 5001 <= price <= 10000:
        global_values[4] += 1
    elif 10001 <= price <= 15000:
        global_values[5] += 1
    elif price >= 15001:
        global_values[6] += 1


plot()
