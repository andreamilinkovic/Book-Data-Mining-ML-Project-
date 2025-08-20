import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


global_values = 7 * [0]


def plot():
    df = pd.read_csv('../../data/vulkan_cleaned.csv')

    labels = ['1961-1970', '1971-1980', '1981-1990', '1991-2000', '2001-2010', '2011-2020', '2021-danas']

    for y in df['year'].values:
        if y is not None:
            update_values(y)
    values = global_values

    x = np.arange(len(labels))
    width = 0.75

    fig, ax = plt.subplots()
    colors = ['#C70039' if i % 2 == 0 else '#581845' for i in range(len(labels))]
    rects = ax.bar(x, values, width, color=colors)

    ax.set_title('Broj knjiga po dekadama')
    ax.set_ylabel('Broj knjiga')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=5)
    ax.bar_label(rects, padding=1, fontsize=5)

    fig.tight_layout()
    plt.savefig('dekada_knjiga.png')
    plt.show()


def update_values(year):
    if 1961 <= year <= 1970:
        global_values[0] += 1
    elif 1971 <= year <= 1980:
        global_values[1] += 1
    elif 1981 <= year <= 1990:
        global_values[2] += 1
    elif 1991 <= year <= 2000:
        global_values[3] += 1
    elif 2001 <= year <= 2010:
        global_values[4] += 1
    elif 2011 <= year <= 2020:
        global_values[5] += 1
    elif 2021 <= year:
        global_values[6] += 1


plot()
