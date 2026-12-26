import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


METRO_CITIES = ("Bengaluru", "Delhi", "Hyderabad", "Mumbai")


def chart_city_bar(tickets: pd.DataFrame) -> Figure:
    closed = tickets.loc[
        tickets["resolution_hours"].notna(), ["city", "resolution_hours"]
    ].copy()
    closed["resolution_hours"] = pd.to_numeric(
        closed["resolution_hours"], errors="raise"
    )
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)
    if means.isna().any():
        missing = means[means.isna()].index.tolist()
        raise ValueError(f"No closed-ticket resolution data for metro cities: {missing}")

    highest_index = int(np.argmax(means.to_numpy()))
    highest_city = METRO_CITIES[highest_index]
    highest_mean = means.to_numpy()[highest_index]
    figure, axis = plt.subplots()
    axis.bar(METRO_CITIES, means.to_numpy())
    axis.set_title(
        f"Metro mean resolution: {highest_city} highest at {highest_mean:.1f} hours"
    )
    axis.set_xlabel("City")
    axis.set_ylabel("Mean resolution time (hours)")
    axis.set_ylim(bottom=0)
    axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    return figure


def chart_resolution_hist(tickets: pd.DataFrame) -> Figure:
    resolution_hours = pd.to_numeric(tickets["resolution_hours"], errors="raise")
    resolution_hours = resolution_hours.dropna()
    if resolution_hours.empty:
        raise ValueError("No closed-ticket resolution times to plot")

    figure, axis = plt.subplots()
    axis.hist(resolution_hours, bins="auto")
    axis.set_title(
        "Resolution-time distribution: "
        f"median {resolution_hours.median():.1f} hours (n={len(resolution_hours)})"
    )
    axis.set_xlabel("Resolution time (hours)")
    axis.set_ylabel("Ticket count")
    figure.tight_layout()
    return figure


def chart_corr_heatmap(features: pd.DataFrame) -> Figure:
    correlations = features.corr(numeric_only=True)
    if correlations.empty:
        raise ValueError("No numeric feature columns are available for correlation")

    matrix = correlations.to_numpy()
    row_indices, column_indices = np.triu_indices_from(matrix, k=1)
    pair_correlations = matrix[row_indices, column_indices]
    finite_pairs = np.isfinite(pair_correlations)
    if finite_pairs.any():
        best_pair = int(np.nanargmax(np.abs(pair_correlations)))
        first_feature = correlations.columns[row_indices[best_pair]]
        second_feature = correlations.columns[column_indices[best_pair]]
        title = (
            f"Feature correlations: strongest |r|={abs(pair_correlations[best_pair]):.2f} "
            f"({first_feature}, {second_feature})"
        )
    else:
        title = (
            "Feature correlations: no defined pairs "
            f"({len(correlations.columns)} numeric features)"
        )

    figure, axis = plt.subplots()
    image = axis.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    labels = correlations.columns.tolist()
    positions = np.arange(len(labels))
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="Correlation")
    figure.tight_layout()
    return figure
