import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def test_city_bar_title_has_a_digit():
    fig = chart_city_bar(pd.read_csv("data/clean/tickets.csv"))
    try:
        ax = fig.axes[0]
        assert any(ch.isdigit() for ch in ax.get_title())
    finally:
        plt.close(fig)


def test_city_bar_starts_at_zero_without_legend():
    fig = chart_city_bar(pd.read_csv("data/clean/tickets.csv"))
    try:
        ax = fig.axes[0]
        assert ax.get_ylim()[0] == 0
        assert ax.get_legend() is None
    finally:
        plt.close(fig)


def test_resolution_hist_title_has_a_digit():
    fig = chart_resolution_hist(pd.read_csv("data/clean/tickets.csv"))
    try:
        ax = fig.axes[0]
        assert any(ch.isdigit() for ch in ax.get_title())
    finally:
        plt.close(fig)


def test_resolution_hist_has_more_than_five_bars():
    fig = chart_resolution_hist(pd.read_csv("data/clean/tickets.csv"))
    try:
        ax = fig.axes[0]
        assert len(ax.patches) > 5
    finally:
        plt.close(fig)


def test_corr_heatmap_title_has_a_digit():
    features = pd.read_csv("outputs/subscriber_features.csv")
    fig = chart_corr_heatmap(features)
    try:
        ax = fig.axes[0]
        assert any(ch.isdigit() for ch in ax.get_title())
    finally:
        plt.close(fig)
