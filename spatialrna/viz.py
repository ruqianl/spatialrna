import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import matplotlib.colors as mcolors
import os
import os.path as osp
from scipy.stats import mode

def get_tx_plot_df(root="multi_sample_label_pred",
                   sample_name ="lung1",
                   n_clusters = 10):
    """
    Gather clustering results and transcript meta data into one DataFrame

    Args:
        root (str): Path of root data dir. Transcript meta file is expected in {root}/sample_name/raw/sample_name.csv
        n_clusters: The number of K clusters in previous run_kmeans function call
    """           
    tx_meta_file = osp.join(root,sample_name,"raw",f"{sample_name}.csv")
    assert osp.exists(tx_meta_file)
    tx_meta = pd.read_csv(tx_meta_file)
    tx_meta = tx_meta.reset_index(drop=True)
    tx_meta["tx_ids"] = tx_meta.index
    
    cluster_res = osp.join(root,sample_name,"clusters",f"{sample_name}.{n_clusters}clusters.csv")
    assert osp.exists(cluster_res)
    cluster_res_df = pd.read_csv(cluster_res)
    # --- Reorder cluster_res_df to match tx_meta.index ---
    cluster_res_df = cluster_res_df.set_index("tx_ids").loc[tx_meta.index].reset_index()

    # Now assign labels without reordering tx_meta
    tx_meta["cluster_labels"] = cluster_res_df["cluster_labels"].values
    
    return tx_meta
    

def plot_pixel(tx_meta,
               pixel_size: float = 10,
               min_points: int = 5,
               x='X',
               y='Y',
               cluster_labels="cluster_labels",
               figsize=(8, 8),
               cmap=None,
               background_color="white",
               **kwargs):
    """
    Pixelate points and color each pixel by the majority cluster label.
    Pixels with < min_points are set to background.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
        You can call `fig.show()` or `plt.show()` outside the function.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize, **kwargs)

    # Compute pixel indices
    tx_meta = tx_meta.copy()
    tx_meta['px'] = (tx_meta[x] // pixel_size).astype(int)
    tx_meta['py'] = (tx_meta[y] // pixel_size).astype(int)

    # Majority label if >= min_points, else NaN
    def majority_label(vals):
        if len(vals) < min_points:
            return np.nan
        return Counter(vals).most_common(1)[0][0]

    pixel_group = tx_meta.groupby(['px', 'py'])[cluster_labels].agg(majority_label)
    pixel_df = pixel_group.reset_index()

    # Pivot into 2D grid
    pivot = pixel_df.pivot(index='py', columns='px', values=cluster_labels)
    pivot = pivot.iloc[::-1]  # flip y for correct orientation

    # Handle colors
    if isinstance(cmap, dict):
        img = np.full(pivot.shape + (4,), mcolors.to_rgba(background_color), dtype=float)
        for label, hexcolor in cmap.items():
            mask = (pivot == label).values
            img[mask] = mcolors.to_rgba(hexcolor)
        ax.imshow(img, interpolation="none", origin="upper")
    else:
        labels_unique = sorted(tx_meta[cluster_labels].dropna().unique())
        label_to_int = {l: i for i, l in enumerate(labels_unique)}
        data_int = pivot.replace(label_to_int)
        cmap_obj = plt.cm.get_cmap(cmap or 'tab10', len(labels_unique))
        cmap_obj.set_bad(color=background_color)
        ax.imshow(data_int, cmap=cmap_obj, interpolation='none', origin="upper")

    ax.set_title(f"Pixelated Labels (min_points={min_points})")
    ax.axis("off")

    return fig, ax



def plot_hex_bin(tx_meta,
                 x="X",
                 y="Y",
                 cluster_labels="cluster_labels",
                 bin_thresh=10,
                 bin_width=5,
                 figsize=(12, 10),
                 cmap=None,
                 background_color="white",
                 **kwargs):
    """
    Hex-binning of points, colored by majority cluster label.
    """

    # majority rule
    def get_major_cluster(values):
        if len(values) < bin_thresh:
            return np.nan
        result = mode(values, keepdims=True)
        return result.mode[0] if result.mode.size > 0 else np.nan

    # bin resolution
    x_bins = int((tx_meta[x].max() - tx_meta[x].min()) / bin_width)
    y_bins = int((tx_meta[y].max() - tx_meta[y].min()) / bin_width)

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True, **kwargs)

    # handle cmap (dict or colormap string)
    if isinstance(cmap, dict):
        # map labels → ints for hexbin
        labels_unique = sorted(tx_meta[cluster_labels].dropna().unique())
        label_to_int = {lbl: i for i, lbl in enumerate(labels_unique)}
        int_to_color = {label_to_int[k]: to_rgba(v) for k, v in cmap.items()}
        # convert data to ints
        data_vals = tx_meta[cluster_labels].map(label_to_int)
        cmap_obj = mcolors.ListedColormap([int_to_color.get(i, to_rgba(background_color))
                                   for i in range(len(label_to_int))])
    else:
        # numeric encoding for labels
        labels_unique = sorted(tx_meta[cluster_labels].dropna().unique())
        label_to_int = {lbl: i for i, lbl in enumerate(labels_unique)}
        data_vals = tx_meta[cluster_labels].map(label_to_int)
        cmap_obj = plt.get_cmap(cmap or "tab10", len(labels_unique))

    # hexbin majority aggregation
    hb = ax.hexbin(
        tx_meta[x],
        tx_meta[y],
        C=data_vals,
        gridsize=(x_bins, y_bins),
        reduce_C_function=get_major_cluster,
        linewidths=0.05,
        cmap=cmap_obj
    )

    # axis cosmetics
    ax.invert_yaxis()
    ax.set_xlabel(x, fontsize=12)
    ax.set_ylabel(y, fontsize=12)
    ax.tick_params(axis='both', which='both', colors='black')
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_linewidth(1.5)
    ax.grid(False)

    # colorbar
    cb = fig.colorbar(hb, ax=ax, orientation="vertical")
    cb.set_label("Major Cluster", fontsize=10)

    return fig, ax 
