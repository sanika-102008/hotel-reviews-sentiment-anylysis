import pandas as pd
import matplotlib.pyplot as plt
from tkinter import *
from tkinter import messagebox

try:
    df = pd.read_csv("reviews.csv")
except:
    messagebox.showerror("Error", "reviews.csv File Not Found")
    exit()

# Count Sentiments
positive = (df["Sentiment"] == "Positive").sum()
negative = (df["Sentiment"] == "Negative").sum()
neutral = (df["Sentiment"] == "Neutral").sum()
total = len(df)

# GUI
root = Tk()
root.title("Sentiment Dashboard")
root.geometry("400x350")
root.resizable(False, False)

Label(root,
      text="Sentiment Dashboard",
      font=("Arial",16,"bold"),
      fg="blue").pack(pady=10)

Label(root,
      text=f"Total Reviews : {total}",
      font=("Arial",12)).pack(pady=5)

Label(root,
      text=f"😊 Positive : {positive}",
      fg="green",
      font=("Arial",12)).pack()

Label(root,
      text=f"😐 Neutral : {neutral}",
      fg="orange",
      font=("Arial",12)).pack()

Label(root,
      text=f"😞 Negative : {negative}",
      fg="red",
      font=("Arial",12)).pack()

def show_chart():

    labels = ["Positive","Neutral","Negative"]

    values = [positive, neutral, negative]

    plt.figure(figsize=(5,5))
    plt.pie(values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90)
    plt.title("Sentiment Distribution")
    plt.show()

Button(root,
       text="Show Pie Chart",
       command=show_chart,
       bg="blue",
       fg="white",
       font=("Arial",12,"bold")).pack(pady=20)

root.mainloop()