import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot():
    df = pd.read_csv('a.csv')

    labels = df['publisher'].values
    values = df['broj_knjiga'].values

    x = np.arange(len(labels))
    width = 0.75

    fig, ax = plt.subplots()
    colors = ['#C70039' if i % 2 == 0 else '#581845' for i in range(len(labels))]
    rects = ax.bar(x, values, width, color=colors)

    ax.set_title('Top 10 izdavaca')
    ax.set_ylabel('Broj knjiga')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.bar_label(rects, padding=1)

    fig.tight_layout()
    plt.savefig('izdavac_knjiga.png')
    plt.show()


plot()
