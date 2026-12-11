"""
Reproducible Synthetic Dataset Generator for LeadIQ (Task AI-C).

Generates exactly 2,000 realistic student enquiry records saved to
data/student_enquiries.csv with zero data leakage and fixed random seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

COURSES = [
    "Python",
    "Java",
    "AI/ML",
    "Data Science",
    "Full Stack Development",
    "Digital Marketing",
]
COURSE_PROBS = [0.20, 0.16, 0.22, 0.18, 0.14, 0.10]

SOURCES = [
    "Instagram",
    "Google Ads",
    "Referral",
    "Walk-in",
    "Website",
    "Facebook",
]
SOURCE_PROBS = [0.22, 0.18, 0.14, 0.12, 0.20, 0.14]

LOCATIONS = [
    "Hyderabad",
    "Bengaluru",
    "Chennai",
    "Vijayawada",
    "Pune",
    "Other",
]
LOCATION_PROBS = [0.26, 0.22, 0.15, 0.12, 0.13, 0.12]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_student_enquiries(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic coaching institute enquiries with probabilistic outcomes."""
    rng = np.random.default_rng(seed)

    courses = rng.choice(COURSES, size=n_rows, p=COURSE_PROBS)
    sources = rng.choice(SOURCES, size=n_rows, p=SOURCE_PROBS)
    locations = rng.choice(LOCATIONS, size=n_rows, p=LOCATION_PROBS)

    # Response time (hours): Walk-ins are attended quickly; digital leads have right-skewed delays
    response_time_hours = np.zeros(n_rows, dtype=float)
    for i, src in enumerate(sources):
        if src == "Walk-in":
            response_time_hours[i] = rng.uniform(0.1, 1.5)
        elif src in ("Referral", "Website"):
            response_time_hours[i] = np.clip(rng.lognormal(mean=0.9, sigma=0.95), 0.2, 48.0)
        else:
            response_time_hours[i] = np.clip(rng.lognormal(mean=1.7, sigma=1.05), 0.3, 72.0)
    response_time_hours = np.round(response_time_hours, 2)

    # Follow-ups (0 to 8): slightly higher when initial response is fast
    base_fu = rng.poisson(lam=2.4, size=n_rows)
    fast_bonus = (response_time_hours <= 2.0).astype(int) * rng.integers(0, 2, size=n_rows)
    number_of_followups = np.clip(base_fu + fast_bonus, 0, 8).astype(int)

    # Probabilistic latent log-odds model (realistic non-deterministic relationships)
    source_effect = {
        "Walk-in": 1.15,
        "Referral": 1.05,
        "Website": 0.25,
        "Google Ads": 0.10,
        "Facebook": -0.35,
        "Instagram": -0.55,
    }
    course_effect = {
        "AI/ML": 0.35,
        "Data Science": 0.25,
        "Full Stack Development": 0.20,
        "Python": 0.15,
        "Java": 0.00,
        "Digital Marketing": -0.25,
    }
    location_effect = {
        "Hyderabad": 0.35,
        "Bengaluru": 0.30,
        "Chennai": 0.10,
        "Pune": 0.15,
        "Vijayawada": -0.05,
        "Other": -0.30,
    }

    log_odds = np.full(n_rows, -0.85, dtype=float)
    for i in range(n_rows):
        log_odds[i] += source_effect[sources[i]]
        log_odds[i] += course_effect[courses[i]]
        log_odds[i] += location_effect[locations[i]]

    # Faster response improves conversion; >12 hours decays sharply
    log_odds += np.where(
        response_time_hours <= 1.0,
        0.95,
        np.where(
            response_time_hours <= 4.0,
            0.40,
            np.where(response_time_hours <= 12.0, -0.30, -1.05),
        ),
    )

    # Follow-up engagement: 2-4 is optimal; 0 hurts; 6+ shows diminishing/stalled returns
    fu_effect = np.select(
        [
            number_of_followups == 0,
            number_of_followups == 1,
            (number_of_followups >= 2) & (number_of_followups <= 4),
            number_of_followups == 5,
            number_of_followups >= 6,
        ],
        [-0.95, 0.10, 0.80, 0.25, -0.35],
    )
    log_odds += fu_effect

    # Realistic unobserved variance (counselor rapport, fees, batch timing)
    log_odds += rng.normal(0.0, 0.65, size=n_rows)

    probs = sigmoid(log_odds)
    outcome = rng.binomial(1, probs).astype(int)

    df = pd.DataFrame(
        {
            "enquiry_id": [f"ENQ-{i:04d}" for i in range(1, n_rows + 1)],
            "course": courses,
            "source": sources,
            "response_time_hours": response_time_hours,
            "number_of_followups": number_of_followups,
            "location": locations,
            "outcome": outcome,
        }
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic student_enquiries.csv dataset.")
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="data/student_enquiries.csv")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_student_enquiries(n_rows=args.rows, seed=args.seed)
    df.to_csv(out_path, index=False)

    conv_rate = df["outcome"].mean() * 100
    print(f"Saved {len(df)} rows to {out_path}")
    print(f"Class distribution: Joined={int(df['outcome'].sum())} ({conv_rate:.2f}%), Not Joined={int(len(df) - df['outcome'].sum())} ({100 - conv_rate:.2f}%)")


if __name__ == "__main__":
    main()
