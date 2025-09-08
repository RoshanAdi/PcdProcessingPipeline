import csv
from collections import defaultdict
from statistics import mean, stdev
from math import sqrt
import pandas as pd
import matplotlib.pyplot as plt  

def calculate_stats(csv_file):
    data = defaultdict(lambda: {"fitness": [], "inlier_rmse": [], "correspondence_set_size": [], "total_points": [], "outlier_inlier_ratio": []})
    with open(csv_file, mode="r") as file:
        reader = csv.DictReader(file)
        reader.fieldnames = [field.strip() for field in reader.fieldnames]

        for row in reader:
            key = f"{row['tech'].strip()}-{row['object'].strip()[:-1]}"  
            data[key]["fitness"].append(float(row["fitness"]))
            data[key]["inlier_rmse"].append(float(row["inlier_rmse"]))
            data[key]["correspondence_set_size"].append(int(row["correspondence_set_size"]))
            data[key]["total_points"].append(int(row["total_points"]))
            outlier_points = int(row["outlier_points"])
            inlier_points = int(row["inlier_points"])
            if inlier_points > 0:  # Avoid division by zero
                ratio = outlier_points / inlier_points
                data[key]["outlier_inlier_ratio"].append(ratio)

    stats = {}
    z_score = 1.96  # Z-score for 95% confidence interval
    for key, values in data.items():
        n = len(values["fitness"]) 
        stats[key] = {
            "mean_fitness": mean(values["fitness"]),
            "std_fitness": stdev(values["fitness"]) if n > 1 else 0,
            "ci_fitness": (z_score * (stdev(values["fitness"]) / sqrt(n))) if n > 1 else 0,
            "mean_inlier_rmse": mean(values["inlier_rmse"]),
            "std_inlier_rmse": stdev(values["inlier_rmse"]) if n > 1 else 0,
            "ci_inlier_rmse": (z_score * (stdev(values["inlier_rmse"]) / sqrt(n))) if n > 1 else 0,
            "mean_outlier_inlier_ratio": mean(values["outlier_inlier_ratio"]),
            "std_outlier_inlier_ratio": stdev(values["outlier_inlier_ratio"]) if n > 1 else 0,
            "ci_outlier_inlier_ratio": (z_score * (stdev(values["outlier_inlier_ratio"]) / sqrt(n))) if n > 1 else 0,
        }

    return stats

def save_and_visualize_stats(stats, output_file):
    rows = []
    for key, values in stats.items():
        rows.append({
            "Combination": key,
            "fitness_mean": values["mean_fitness"],
            "fitness_std": values["std_fitness"],
            "fitness_CI": values["ci_fitness"],
            "inlier_rmse_mean": values["mean_inlier_rmse"],
            "inlier_rmse_std": values["std_inlier_rmse"],
            "inlier_rmse_CI": values["ci_inlier_rmse"],
            "outlier_inlier_ratio_mean": values["mean_outlier_inlier_ratio"],
            "outlier_inlier_ratio_std": values["std_outlier_inlier_ratio"],
            "outlier_inlier_ratio_CI": values["ci_outlier_inlier_ratio"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    plot_fitness_mean(df)
    plot_rmse_mean(df)
    plot_outlier_inlier_ratio_mean(df)

def plot_outlier_inlier_ratio_mean(df):
    df["Object"] = df["Combination"].apply(lambda x: x.split("-")[1])  
    df["Tech"] = df["Combination"].apply(lambda x: x.split("-")[0])    


    color_map = {"stereo": "skyblue", "laser": "orange"}
    colors = df["Tech"].map(color_map)
    unique_objects = df["Object"].unique()
    x_positions = []
    x_labels = []
    current_position = 0
    for obj in unique_objects:
        x_positions.append(current_position)
        x_labels.append(f"{obj}")
        x_positions.append(current_position + 0.5)
        x_labels.append(f"{obj}")
        current_position += 2  

    plt.figure(figsize=(12, 6))
    plt.bar(x_positions, df["outlier_inlier_ratio_mean"], width=0.5, yerr=df["outlier_inlier_ratio_CI"], capsize=5, color=colors, edgecolor="black")


    plt.xticks(x_positions, x_labels, rotation=0, ha="center")  
    plt.xlabel("Object")
    plt.ylabel("Outlier/Inlier Ratio (Mean ± CI)")
    plt.title("Outlier/Inlier Ratio per Object per Scanner Type")
    plt.tight_layout()

    handles = [plt.Rectangle((0, 0), 1, 1, color=color_map["stereo"], edgecolor="black", label="Stereo"),
               plt.Rectangle((0, 0), 1, 1, color=color_map["laser"], edgecolor="black", label="Laser")]
    plt.legend(handles=handles, title="Scanner", loc="upper left")

    plt.savefig("plots/outlier_inlier_ratio_mean_plot.png")
    plt.show() 

def plot_rmse_mean(df):
    df["Object"] = df["Combination"].apply(lambda x: x.split("-")[1])  
    df["Tech"] = df["Combination"].apply(lambda x: x.split("-")[0])    
    color_map = {"stereo": "skyblue", "laser": "orange"}
    colors = df["Tech"].map(color_map)
    unique_objects = df["Object"].unique()
    x_positions = []
    x_labels = []
    current_position = 0
    for obj in unique_objects:

        x_positions.append(current_position)
        x_labels.append(f"{obj}")
        x_positions.append(current_position + 0.5)
        x_labels.append(f"{obj}")
        current_position += 1.5  

    plt.figure(figsize=(12, 6))
    plt.bar(x_positions, df["inlier_rmse_mean"], width=0.5, yerr=df["inlier_rmse_CI"], capsize=5, color=colors, edgecolor="black")

    plt.xticks(x_positions, x_labels, rotation=0, ha="center") 

    plt.xlabel("Object")
    plt.ylabel("Inlier RMSE (Mean ± CI)")
    plt.title("RMSE of Inlier Matches per Object per Scanner Type")
    plt.tight_layout()

    handles = [plt.Rectangle((0, 0), 1, 1, color=color_map["stereo"], edgecolor="black", label="Stereo"),
               plt.Rectangle((0, 0), 1, 1, color=color_map["laser"], edgecolor="black", label="Laser")]
    plt.legend(handles=handles, title="Scanner", loc="upper left")

    plt.savefig("plots/rmse_mean_plot.png")
    plt.show() 

def plot_fitness_mean(df):
    df["Object"] = df["Combination"].apply(lambda x: x.split("-")[1]) 
    df["Tech"] = df["Combination"].apply(lambda x: x.split("-")[0])   

    color_map = {"stereo": "skyblue", "laser": "orange"}
    colors = df["Tech"].map(color_map)

    unique_objects = df["Object"].unique()
    x_positions = []
    x_labels = []
    current_position = 0
    for obj in unique_objects:
        x_positions.append(current_position)
        x_labels.append(f"{obj}")
        x_positions.append(current_position + 0.5)
        x_labels.append(f"{obj}")
        current_position += 1.5 
    plt.figure(figsize=(12, 6))
    plt.bar(x_positions, df["fitness_mean"], width=0.5, yerr=df["fitness_CI"], capsize=5, color=colors, edgecolor="black")

    plt.xticks(x_positions, x_labels, rotation=0, ha="center")  

    plt.xlabel("Object")
    plt.ylabel("Fitness (Mean ± CI)")
    plt.title("Fitness Score per Object per Scanner Type")
    plt.tight_layout()

    handles = [plt.Rectangle((0, 0), 1, 1, color=color_map["stereo"], edgecolor="black", label="Stereo"),
               plt.Rectangle((0, 0), 1, 1, color=color_map["laser"], edgecolor="black", label="Laser")]
    plt.legend(handles=handles, title="Scanner", loc="upper left")

    plt.savefig("plots/fitness_mean_plot.png")
    plt.show() 
if __name__ == "__main__":
    csv_file = "registration_results.csv"
    output_file = "calculated_stats.csv"

    stats = calculate_stats(csv_file)
    for key, stats_values in stats.items():
        print(f"\nCombination: {key}")
        for stat_name, value in stats_values.items():
            print(f"  {stat_name}: {value:.4f}")

    save_and_visualize_stats(stats, output_file)