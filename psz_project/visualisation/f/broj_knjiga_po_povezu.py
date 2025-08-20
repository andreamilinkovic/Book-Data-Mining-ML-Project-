import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


global_values = 2 * [0]


def plot():
    df = pd.read_csv("../../data/vulkan_cleaned.csv")

    df = df[df['year'] > (pd.Timestamp.now().year - 3)]
    all_books_count = len(df)
    df = df[df['cover'].values == 1]

    labels = ['Tvrd povez', 'Ukupno']
    values = [len(df), all_books_count]

    x = np.arange(len(labels))
    width = 0.75

    fig, ax = plt.subplots()
    colors = ['#C70039' if i % 2 == 0 else '#581845' for i in range(len(labels))]
    rects = ax.bar(x, values, width, color=colors)

    ax.set_title('Broj knjiga sa tvrdim povezom u poslednje 3 godine')
    ax.set_ylabel('Broj knjiga')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=5)
    ax.bar_label(rects, padding=1, fontsize=5)

    fig.tight_layout()
    plt.savefig('povez_knjiga_broj.png')
    plt.show()

    # percentages
    labels = ['Tvrd povez', 'Mek povez']
    percentages = 100 * (values[0] / float(all_books_count)) if all_books_count > 0 else 0
    percentages = [percentages, 100-percentages]

    fig, ax = plt.subplots()
    rects = ax.bar(x, percentages, width, color='#C70039')

    ax.set_title('Procenat knjiga sa tvrdim povezom')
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
    plt.savefig('povez_knjiga_procenat.png')
    plt.show()


plot()
