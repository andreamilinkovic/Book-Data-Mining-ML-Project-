import tkinter as tk
from tkinter import ttk

import numpy as np
import json

import pandas as pd

labels = ['<500', '500-1500', '1500-3000', '3000-5000', '5000-10000', '10000-15000', '>15000']

# Read data
file_path = '../data/vulkan_preprocessed.csv'
df = pd.read_csv(file_path)


params_list = []
with open('parameters_one_vs_rest.json') as json_file:
    params_list = json.load(json_file)


def read_data_one_vs_rest():
    global params_list
    with open('parameters_one_vs_rest.json') as json_file:
        params_list = json.load(json_file)


def read_data_multinomial():
    global params_list
    with open('parameters_multinomial.json') as json_file:
        params_list = json.load(json_file)


# Function to calculate estimated price
def calculate():
    try:
        year_ = year.get()
        pages_ = pages.get()

        cover_ = coverVar.get()

        publisher_ = publisherVar.get()
        categories_ = categoriesVar.get()
        authors_ = authorsVar.get()

        # Validate inputs are numeric
        if year_.isnumeric() and pages_.isnumeric():
            year_ = (float(year_) - min(df['year'])) / (max(df['year']) - min(df['year']))
            pages_ = (float(pages_) - min(df['pages'])) / (max(df['pages']) - min(df['pages']))

            cover_ = 1 if cover_ == 'Tvrd' else 0

            mean_prices = df.groupby('publisher')['price'].mean()
            publisher_ = mean_prices.get(publisher_)
            publisher_ = ((publisher_ - min(df['publisher_encoded']))
                          / (max(df['publisher_encoded']) - min(df['publisher_encoded'])))

            mean_prices = df.groupby('categories')['price'].mean()
            categories_ = mean_prices.get(categories_)
            categories_ = (categories_ - min(df['categories_encoded'])) / (
                    max(df['categories_encoded']) - min(df['categories_encoded']))

            mean_prices = df.groupby('authors')['price'].mean()
            authors_ = mean_prices.get(authors_)
            authors_ = (authors_ - min(df['authors_encoded'])) / (
                    max(df['authors_encoded']) - min(df['authors_encoded']))

            # Calculate estimated price
            h = []
            for params in params_list:
                z = (params[0] + params[1] * year_ + params[2] * pages_ + params[3] * cover_
                     + params[4] * publisher_ + params[5] * categories_ + params[6] * authors_)
                h.append(1 / (1 + np.exp(-z)))

            # Update price label
            lblPrice.config(text=f'Procenjena cena za knjigu je {labels[np.argmax(h)]} din.')
        else:
            lblPrice.config(text='Unesite numeričke vrednosti za godinu, strane i format.')
    except Exception as e:
        print(f"Error during calculation: {e}")

# Create the main tkinter window
root = tk.Tk()
root.geometry("500x500")
root.title('Predikcija cene knjige')

combobox_width = 50

# Author
tk.Label(root, text='Autor:').grid(row=0, column=0, padx=10, pady=5, sticky=tk.E)
frame = tk.Frame(root)
frame.grid(row=0, column=1, padx=10, pady=5, sticky=tk.W)
authorsVar = tk.StringVar(frame)

authors_list = sorted(df['authors'].unique())

authorsVar.set(authors_list[0])  # default value
authors = ttk.Combobox(frame, textvariable=authorsVar, values=authors_list, width=combobox_width)
authors.grid(row=0, column=1, sticky=tk.W)

# Category
tk.Label(root, text='Kategorija:').grid(row=1, column=0, padx=10, pady=5, sticky=tk.E)
frame = tk.Frame(root)
frame.grid(row=1, column=1, padx=10, pady=5, sticky=tk.W)
categoriesVar = tk.StringVar(frame)

categories_list = sorted(df['categories'].unique())

categoriesVar.set(categories_list[0])  # default value
categories = ttk.Combobox(frame, textvariable=categoriesVar, values=categories_list, width=combobox_width)
categories.grid(row=1, column=1, sticky=tk.W)

# Publisher
tk.Label(root, text='Izdavač:').grid(row=2, column=0, padx=10, pady=5, sticky=tk.E)
frame = tk.Frame(root)
frame.grid(row=2, column=1, padx=10, pady=5, sticky=tk.W)
publisherVar = tk.StringVar(frame)

publisher_list = sorted(df['publisher'].unique())

publisherVar.set(publisher_list[0])  # default value
publisher = ttk.Combobox(frame, textvariable=publisherVar, values=publisher_list, width=combobox_width)
publisher.grid(row=2, column=1, sticky=tk.W)

# Year
tk.Label(root, text='Godina:').grid(row=3, column=0, padx=10, pady=5, sticky=tk.E)
year = tk.Entry(root)
year.grid(row=3, column=1, padx=10, pady=5, sticky=tk.W)

# Pages
tk.Label(root, text='Strane:').grid(row=4, column=0, padx=10, pady=5, sticky=tk.E)
pages = tk.Entry(root)
pages.grid(row=4, column=1, padx=10, pady=5, sticky=tk.W)

# Cover
tk.Label(root, text='Povez:').grid(row=5, column=0, padx=10, pady=5, sticky=tk.E)
frame = tk.Frame(root)
frame.grid(row=5, column=1, padx=10, pady=5, sticky=tk.W)
coverVar = tk.StringVar(frame)

cover_list = ['Broš', 'Tvrd']

coverVar.set(cover_list[0])  # default value
cover = ttk.Combobox(frame, textvariable=coverVar, values=cover_list, width=combobox_width)
cover.grid(row=2, column=1, sticky=tk.W)

# Format
tk.Label(root, text='Format:').grid(row=6, column=0, padx=10, pady=5, sticky=tk.E)
format = tk.Entry(root)
format.grid(row=6, column=1, padx=10, pady=5, sticky=tk.W)

# Radio Buttons
tk.Label(root, text='Odaberite tip:').grid(row=7, column=0, padx=10, pady=5, sticky=tk.E)
model_type = tk.StringVar()
model_type.set("1")  # default value

radio1 = tk.Radiobutton(root, text="One-vs-Rest", variable=model_type, value="1", command=read_data_one_vs_rest)
radio1.grid(row=7, column=1, padx=10, pady=5, sticky=tk.W)

radio2 = tk.Radiobutton(root, text="Multinomijalna logisticka regresija", variable=model_type, value="2",
                        command=read_data_multinomial)
radio2.grid(row=8, column=1, padx=10, pady=5, sticky=tk.W)

# Submit
submit = tk.Button(root, text="IZRAČUNAJ", width=20, command=calculate, bg='#D0C8CD')
submit.grid(row=9, column=1, padx=10, pady=20, sticky=tk.W)

# Price
labelFrame = tk.LabelFrame(root, text='Cena')
labelFrame.grid(row=10, column=1, padx=10, pady=5, sticky=tk.W)
lblPrice = tk.Label(labelFrame, text='', width=50, height=2)
lblPrice.pack(fill=tk.BOTH, expand=True)

# Start the Tkinter event loop
root.mainloop()
