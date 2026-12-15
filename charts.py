"""Part C, Task 5: three chart functions. They return a Figure and never save a file."""
import matplotlib

matplotlib.use("Agg")          # draw in memory: no window, no image file
import matplotlib.pyplot as plt

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    """Bars: mean resolution hours of the four metro cities."""
    closed = tickets[tickets["resolution_hours"].notna()]
    metro = closed[closed["city"].isin(METROS)]
    means = metro.groupby("city")["resolution_hours"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="steelblue")
    ax.set_ylim(bottom=0)                       # bars must start at zero
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest: %.1f hours on average" % (means.idxmax(), means.max()))
    return fig


def chart_resolution_hist(tickets):
    """Histogram: the distribution of resolution_hours."""
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(hours, bins=30, color="steelblue", edgecolor="white")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")
    ax.set_title("Median is %.1f hours, but a long tail runs past %.0f" % (hours.median(), hours.quantile(0.99)))
    return fig


def chart_corr_heatmap(features):
    """Heatmap: correlation matrix of the numeric feature columns."""
    corr = features.select_dtypes("number").corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    fig.colorbar(image, ax=ax)
    link = corr["churned"].drop("churned")
    top = link.abs().idxmax()                    # the column most linked to churn
    ax.set_title("%s has the strongest link to churn (r = %.2f)" % (top, link[top]))
    fig.tight_layout()
    return fig