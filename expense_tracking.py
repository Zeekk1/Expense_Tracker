import csv
import re
from datetime import datetime
from collections import defaultdict
import pprint
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from datetime import datetime

import numpy as np


from sklearn.metrics import mean_absolute_error, mean_squared_error

grouped_data = defaultdict(float)
category_data = defaultdict(lambda: defaultdict(float))

file_read = r"C:\Users\User\Desktop\ongoing project2\expense_tracker\expenses.csv"

"""strftime # converts datetime into human readable format
strptime # converts string into date"""


# add some checks
def new_input():
    with open(file_read, "a", newline="") as file:
        date = input("Enter the date in format dd/mm/yy: ").strip()
        category = input("Please write input from category: ").lower().strip()
        expense = input("Enter the expense: ").strip()  # read as string first
        writer = csv.writer(file)

        writer.writerow([date, expense, category])


def reading(file_read):
    with open(file_read, "r", newline="", encoding="utf-8") as file:
        data = []
        reader = csv.DictReader(file, delimiter=",")

        for row in reader:
            row["expense"] = float(row["expense"])
            date_obj = datetime.strptime(row["date"], "%d/%m/%y")
            month_key = datetime.strftime(date_obj, "%B")
            data.append((row, month_key))
        # print(type(data))

        return data


def expense_per_month(data):
    for row, month_key in data:
        grouped_data[month_key] += row["expense"]

    return print(grouped_data, month_key)


new_dict = {}


def expense_per_category(data):
    for row, month_key in data:
        cat = row["category"]

        category_data[month_key][cat] += row["expense"]
    return category_data


# can you make it print prettier

budget = {"groceries": 80, "eating out": 30, "medical": 35, "leisure": 21, "other": 60}


def remaining_budget():
    print(budget.values())
    print(category_data.values())
    for key, value in category_data.items():
        print("For this month", key)
        for k, v in value.items():
            limit = budget.get(k)
            remaining = limit - v

            if remaining >= 0:
                print(f"  {k}: remaining = {remaining:.2f}")
            else:
                print(f"  {k}: OVER by {abs(remaining):.2f}")


def training():
    # reading
    df = pd.read_csv(file_read)

    X = df["category"]
    y = df["expense"]
    le = LabelEncoder()
    X = le.fit_transform(X).reshape(-1, 1)  # it needs to be (rowsxfeatures)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    result = pd.DataFrame(
        {
            "term": le.inverse_transform(X_test.flatten()),
            "actual": y_test,
            "predicted": y_pred,
        }
    )

    print(result)

    print("MSE:", mean_squared_error(y_test, y_pred))
    print("Mean_abs_error", mean_absolute_error(y_test, y_pred))


if __name__ == "__main__":
    # new = new_input()
    data_input = reading(file_read)
    expense_per_month(data_input)
    expenses = expense_per_category(data_input)
    print(expenses)
    training()


"""
For future improve the inputs
improve the training function
add the tables/charts
try with abc class

"""
