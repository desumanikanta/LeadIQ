"""
Exploratory Data Analysis (EDA) script for LeadIQ.

Computes dataset statistics and saves publication-quality figures to
reports/figures/ for reporting and README documentation.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA_PATH = Path("data/student_enquiries.csv")
FIGURES_DIR = Path("reports/figures")
EDA_SUMMARY_PATH = Path("reports/eda_summary.json")


def run_eda() -> dict:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run scripts/generate_dataset.py first.")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    sns.set_theme(style="whitegrid", palette="muted")

    summary = {
        "shape": list(df.shape),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_enquiry_ids": int(df["enquiry_id"].duplicated().sum()),
        "class_distribution": {
            "joined_1": int((df["outcome"] == 1).sum()),
            "not_joined_0": int((df["outcome"] == 0).sum()),
            "conversion_rate": round(float(df["outcome"].mean()), 4),
        },
        "conversion_by_course": df.groupby("course")["outcome"].mean().round(4).to_dict(),
        "conversion_by_source": df.groupby("source")["outcome"].mean().round(4).to_dict(),
        "conversion_by_location": df.groupby("location")["outcome"].mean().round(4).to_dict(),
    }

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["outcome"].value_counts().sort_index()
    ax.bar(["Not Joined (0)", "Joined (1)"], [counts.get(0, 0), counts.get(1, 0)], color=["#64748b", "#1d4ed8"])
    ax.set_title("Enquiry Outcome Distribution (n=2,000, Synthetic)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Conversion rate by source
    fig, ax = plt.subplots(figsize=(8, 4.5))
    src_conv = df.groupby("source")["outcome"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=src_conv.index, y=src_conv.values, ax=ax, color="#1e40af")
    ax.set_title("Conversion Rate by Enquiry Source (%)")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_xlabel("Source")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "conversion_by_source.png", dpi=150)
    plt.close(fig)

    # 3. Conversion rate by course
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    crs_conv = df.groupby("course")["outcome"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=crs_conv.index, y=crs_conv.values, ax=ax, color="#0f766e")
    ax.set_title("Conversion Rate by Course (%)")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_xlabel("Course")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "conversion_by_course.png", dpi=150)
    plt.close(fig)

    # 4. Response time vs conversion
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    df["rt_bucket"] = pd.cut(
        df["response_time_hours"],
        bins=[0, 1, 4, 12, 720],
        labels=["<=1 hr", "1-4 hrs", "4-12 hrs", ">12 hrs"],
        include_lowest=True,
    )
    rt_conv = df.groupby("rt_bucket", observed=False)["outcome"].mean() * 100
    sns.barplot(x=rt_conv.index.astype(str), y=rt_conv.values, ax=ax, color="#2563eb")
    ax.set_title("Conversion Rate by Initial Response Time (%)")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_xlabel("Response Time Bucket")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "response_time_vs_conversion.png", dpi=150)
    plt.close(fig)

    # 5. Follow-ups vs conversion
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    fu_conv = df.groupby("number_of_followups")["outcome"].mean() * 100
    ax.plot(fu_conv.index, fu_conv.values, marker="o", linewidth=2.2, color="#0f766e")
    ax.set_title("Conversion Rate vs. Number of Follow-ups")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_xlabel("Number of Follow-ups")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "followups_vs_conversion.png", dpi=150)
    plt.close(fig)

    # 6. Location-wise conversion
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    loc_conv = df.groupby("location")["outcome"].mean().sort_values(ascending=False) * 100
    sns.barplot(x=loc_conv.index, y=loc_conv.values, ax=ax, color="#1e3a8a")
    ax.set_title("Conversion Rate by Location (%)")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_xlabel("Location")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "conversion_by_location.png", dpi=150)
    plt.close(fig)

    EDA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"EDA complete. Summary -> {EDA_SUMMARY_PATH}, Figures -> {FIGURES_DIR}")
    return summary


if __name__ == "__main__":
    run_eda()
