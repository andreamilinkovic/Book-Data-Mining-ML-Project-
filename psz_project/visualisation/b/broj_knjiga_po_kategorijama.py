import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot():
    df = pd.read_csv('b.csv')

    labels = df['categories'].values
    values = df['broj_knjiga'].values

    x = np.arange(len(labels))
    width = 0.75

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ['#C70039' if i % 2 == 0 else '#581845' for i in range(len(labels))]
    rects = ax.bar(x, values, width, color=colors)

    ax.set_title('Broj knjiga po kategorijama')
    ax.set_ylabel('Broj knjiga')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=5)
    ax.bar_label(rects, padding=1, fontsize=5)

    fig.tight_layout()
    plt.savefig('kategorija_knjiga.png')
    plt.show()


plot()
