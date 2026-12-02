"""UNIT 5: Academic Performance Analytics Dashboard
Uses NumPy, Pandas, Matplotlib and Seaborn.
Install: pip install numpy pandas matplotlib seaborn
Run: python unit5_analytics_dashboard.py
Input: analytics_data/raw_student_records.csv
If the CSV does not exist, a small demo CSV is created automatically.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "analytics_data"
RAW_FILE = os.path.join(DATA_DIR, "raw_student_records.csv")
CLEAN_FILE = os.path.join(DATA_DIR, "cleaned_student_records.csv")
REPORT_FILE = os.path.join(DATA_DIR, "academic_analytics_report.txt")
CHART_DIR = os.path.join(DATA_DIR, "charts")
SUBJECTS = ["Python", "DSA", "ML_Stats", "DBMS"]


def create_demo_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(RAW_FILE):
        return
    demo = pd.DataFrame([
        [1036, "Nikhil Walke", 94, 91, 93, 89, 46, 50, "Sem 5"],
        [1005, "Sneha Joshi", 92, 90, 91, 89, 45, 50, "Sem 5"],
        [1013, "Ishita Gawade", 88, 90, 87, 89, 43, 50, "Sem 5"],
        [1002, "Rohan Patil", 52, 48, 55, 51, 34, 50, "Sem 4"],
        [1008, "Vikram Shinde", 42, 40, 43, 41, 31, 50, "Sem 4"],
        [1011, "Aditya Bhosale", 63, 60, 62, 61, 36, 50, "Sem 4"],
        [1015, "Prathamesh Kale", 46, 45, 48, 44, 33, 50, "Sem 3"],
        [1018, "Omkar Nikam", 72, 70, 74, 71, 37, 50, "Sem 5"],
    ], columns=["Roll_No", "Name", *SUBJECTS, "Attended",
                "Total_Classes", "Semester"])
    demo.to_csv(RAW_FILE, index=False)
    print("Demo dataset created:", RAW_FILE)


def grade_from_avg(score):
    if score >= 90:
        return "A+"
    elif score >= 80:
        return "A"
    elif score >= 70:
        return "B"
    elif score >= 60:
        return "C"
    elif score >= 50:
        return "D"
    return "F"


def load_and_clean():
    df = pd.read_csv(RAW_FILE)
    print("Shape before cleaning:", df.shape)
    print("\nMissing values per column:\n", df.isna().sum())

    df = df.drop_duplicates(subset=["Roll_No"], keep="first").copy()

    for column in SUBJECTS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df.loc[(df[column] < 0) | (df[column] > 100), column] = np.nan
        median = df[column].median()
        df[column] = df[column].fillna(median if pd.notna(median) else 0)

    df["Attended"] = pd.to_numeric(df["Attended"], errors="coerce").fillna(0)
    df["Total_Classes"] = pd.to_numeric(
        df["Total_Classes"], errors="coerce"
    ).fillna(1)
    df["Total_Classes"] = df["Total_Classes"].clip(lower=1)
    df["Attended"] = np.clip(df["Attended"], 0, df["Total_Classes"])

    df["Attendance_Pct"] = np.round(
        (df["Attended"].to_numpy() / df["Total_Classes"].to_numpy()) * 100, 2
    )

    marks_array = df[SUBJECTS].to_numpy(dtype=float)
    df["Average_Marks"] = np.round(np.mean(marks_array, axis=1), 2)
    df["Grade"] = df["Average_Marks"].apply(grade_from_avg)
    df.to_csv(CLEAN_FILE, index=False)
    print("\nCleaned dataset saved:", CLEAN_FILE)
    return df, marks_array


def perform_eda(df, marks_array):
    print("\nOVERALL STATISTICS")
    print("Mean:", round(float(np.mean(marks_array)), 2))
    print("Median:", round(float(np.median(marks_array)), 2))
    print("Standard deviation:", round(float(np.std(marks_array, ddof=1)), 2)
          if marks_array.size > 1 else 0)
    print("Maximum:", np.max(marks_array))
    print("Minimum:", np.min(marks_array))

    print("\nTOP 3 STUDENTS")
    top_three = df.sort_values("Average_Marks", ascending=False).head(3)
    print(top_three[["Roll_No", "Name", "Average_Marks", "Grade"]].to_string(index=False))

    print("\nSTUDENTS REQUIRING ACADEMIC SUPPORT")
    support = df[
        (df["Average_Marks"] < 60) | (df["Attendance_Pct"] < 75)
    ]
    if support.empty:
        print("No students currently meet the support criteria.")
    else:
        print(support[["Roll_No", "Name", "Average_Marks",
                       "Attendance_Pct"]].to_string(index=False))

    print("\nSUBJECT-WISE AVERAGE")
    print(df[SUBJECTS].mean().round(2))

    print("\nGRADE DISTRIBUTION")
    print(df["Grade"].value_counts())

    if "Semester" in df.columns:
        print("\nSEMESTER SUMMARY")
        print(df.groupby("Semester")[SUBJECTS + ["Average_Marks",
                                                  "Attendance_Pct"]].mean().round(2))
    return top_three, support


def create_charts(df):
    os.makedirs(CHART_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Subject average bar chart
    plt.figure(figsize=(8, 5))
    df[SUBJECTS].mean().plot(kind="bar")
    plt.title("Average Marks by Subject")
    plt.ylabel("Average Marks")
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "subject_average.png"))
    plt.close()

    # 2. Grade distribution pie chart
    plt.figure(figsize=(7, 5))
    df["Grade"].value_counts().plot(kind="pie", autopct="%1.1f%%")
    plt.title("Grade Distribution")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "grade_distribution.png"))
    plt.close()

    # 3. Student average histogram
    plt.figure(figsize=(8, 5))
    plt.hist(df["Average_Marks"], bins=8, edgecolor="black")
    plt.title("Distribution of Student Average Marks")
    plt.xlabel("Average Marks")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "average_histogram.png"))
    plt.close()

    # 4. Marks boxplot
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[SUBJECTS])
    plt.title("Subject Marks Boxplot")
    plt.ylabel("Marks")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "marks_boxplot.png"))
    plt.close()

    # 5. Correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[SUBJECTS + ["Average_Marks", "Attendance_Pct"]].corr(),
                annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Academic Performance Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "correlation_heatmap.png"))
    plt.close()

    # 6. Top student chart
    top = df.nlargest(5, "Average_Marks").sort_values("Average_Marks")
    plt.figure(figsize=(9, 5))
    plt.barh(top["Name"], top["Average_Marks"])
    plt.title("Top Student Performance")
    plt.xlabel("Average Marks")
    plt.xlim(0, 100)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "top_students.png"))
    plt.close()

    print("\nCharts saved in:", CHART_DIR)


def save_text_report(df):
    support = df[(df["Average_Marks"] < 60) | (df["Attendance_Pct"] < 75)]
    lines = [
        "ACADEMIC PERFORMANCE ANALYTICS REPORT",
        "=" * 45,
        f"Total students: {len(df)}",
        f"Overall average marks: {df['Average_Marks'].mean():.2f}",
        f"Average attendance: {df['Attendance_Pct'].mean():.2f}%",
        "",
        "SUBJECT AVERAGES"
    ]
    for subject in SUBJECTS:
        lines.append(f"{subject}: {df[subject].mean():.2f}")
    lines += ["", "TOP 3 STUDENTS"]
    for _, row in df.nlargest(3, "Average_Marks").iterrows():
        lines.append(
            f"{row['Roll_No']} - {row['Name']}: "
            f"{row['Average_Marks']:.2f}% ({row['Grade']})"
        )
    lines += ["", "STUDENTS REQUIRING SUPPORT"]
    if support.empty:
        lines.append("None")
    else:
        for _, row in support.iterrows():
            lines.append(
                f"{row['Roll_No']} - {row['Name']}: "
                f"Average {row['Average_Marks']:.2f}%, "
                f"Attendance {row['Attendance_Pct']:.2f}%"
            )
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
    print("Text report saved:", REPORT_FILE)


def main():
    create_demo_dataset()
    df, marks_array = load_and_clean()
    perform_eda(df, marks_array)
    create_charts(df)
    save_text_report(df)
    print("\nAnalytics dashboard pipeline completed successfully.")


if __name__ == "__main__":
    main()
