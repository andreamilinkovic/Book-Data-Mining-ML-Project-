import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot():
    df = pd.read_csv('../../data/vulkan_cleaned.csv')

    all_books_count = len(df)
    df = (
        df
        .groupby('publisher')
        .size()
        .reset_index(name='broj_knjiga')
        .sort_values(by='broj_knjiga', ascending=False)
        .head(5)
    )

    labels = df['publisher'].values
    values = df['broj_knjiga'].values

    x = np.arange(len(labels))
    width = 0.75

    fig, ax = plt.subplots()
    colors = ['#C70039' if i % 2 == 0 else '#581845' for i in range(len(labels))]
    rects = ax.bar(x, values, width, color=colors)

    ax.set_title('Broj knjiga po izdavacima')
    ax.set_ylabel('Broj knjiga')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=10)
    ax.bar_label(rects, padding=1, fontsize=10)

    fig.tight_layout()
    plt.savefig('izdavac_knjiga_broj.png')
    plt.show()

    # percentages
    percentages = [100 * (value / float(all_books_count)) for value in values]

    fig, ax = plt.subplots()
    colors = ['#C70039' if i % 2 == 0 else '#581845' for i in range(len(labels))]
    rects = ax.bar(x, percentages, width, color=colors)

    ax.set_title('Procenat knjiga po izdavacima')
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
    plt.savefig('izdavac_knjiga_procenat.png')
    plt.show()


plot()
