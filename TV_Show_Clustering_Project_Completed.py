import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

SEED = 42
K = 4
FEATURES = ["seasons", "release_year", "maturity", "n_genres", "n_countries"]

DATA_FILE = "netflix_titles.csv"
if not os.path.exists(DATA_FILE):
    from google.colab import files
    uploaded = files.upload()
    csv_files = [name for name in uploaded if name.lower().endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("Upload netflix_titles.csv")
    DATA_FILE = csv_files[0]

raw = pd.read_csv(DATA_FILE)
print("Dataset shape:", raw.shape)
print("TV Shows:", (raw["type"] == "TV Show").sum())

#Task 1 · Prepare the TV shows
######Keep TV Shows, create the five numerical features using the assignment's definitions, remove shows without an age rating, and reset the index.

level = {
    "TV-Y": 0, "TV-Y7": 0, "TV-Y7-FV": 0, "G": 0, "TV-G": 0,
    "PG": 1, "TV-PG": 1,
    "PG-13": 2, "TV-14": 2,
    "R": 3, "TV-MA": 3, "NC-17": 3, "UR": 3, "NR": 3
}

shows = raw.loc[raw["type"] == "TV Show"].copy().reset_index(drop=True)
shows["seasons"] = shows["duration"].str.extract(r"(\d+)").astype(float)
shows["maturity"] = shows["rating"].map(level)
shows["n_genres"] = shows["listed_in"].fillna("").str.count(",") + 1
shows["n_countries"] = shows["country"].fillna("").str.count(",") + 1
shows = shows.dropna(subset=["maturity"]).reset_index(drop=True)

print("TV Shows before rating removal:", (raw["type"] == "TV Show").sum())
print("TV Shows kept:", len(shows))
print("Missing feature values:")
print(shows[FEATURES].isna().sum())
print("Seasons median:", shows["seasons"].median())
print("Seasons maximum:", shows["seasons"].max())

def by_size(labels):
    order = pd.Series(labels).value_counts().index
    return pd.Series(labels).map({old: new for new, old in enumerate(order)}).values

unscaled_model = KMeans(n_clusters=4, n_init=10, random_state=SEED)
unscaled_labels = unscaled_model.fit_predict(shows[FEATURES])
unscaled_group_sizes = (
    pd.Series(by_size(unscaled_labels)).value_counts().sort_index().tolist()
)
old_order = pd.Series(unscaled_labels).value_counts().index.tolist()
unscaled_centres = pd.DataFrame(
    unscaled_model.cluster_centers_, columns=FEATURES
).iloc[old_order].reset_index(drop=True)

print("Unscaled K-Means centres (largest group first):")
display(unscaled_centres)
print("Unscaled group sizes:", unscaled_group_sizes)

scaler = StandardScaler()
X = scaler.fit_transform(shows[FEATURES])
print("Scaled feature means:", np.round(X.mean(axis=0), 10))
print("Scaled feature standard deviations:", np.round(X.std(axis=0), 10))

results_1 = {
    "tv_shows": int((raw["type"] == "TV Show").sum()),
    "shows_kept": int(len(shows)),
    "seasons_median": float(shows["seasons"].median()),
    "seasons_max": float(shows["seasons"].max()),
    "unscaled_group_sizes": unscaled_group_sizes,
    "scaled_means_all_zero": bool(np.allclose(X.mean(axis=0), 0, atol=1e-8)),
    "scaled_spreads_all_one": bool(np.allclose(X.std(axis=0), 1, atol=1e-8))
}
print(results_1)


#Task 2 · Group the shows with K-Means
###Calculate the elbow table for k = 1–8. Use K = 4, profile each group, and only then use the Kids' TV tag to help interpret the groups.

elbow_inertia_k1_to_k8 = []
for k_value in range(1, 9):
    model = KMeans(n_clusters=k_value, n_init=10, random_state=SEED)
    model.fit(X)
    elbow_inertia_k1_to_k8.append(int(round(model.inertia_)))

elbow_table = pd.DataFrame({
    "k": range(1, 9), "inertia": elbow_inertia_k1_to_k8
})
display(elbow_table)

plt.figure(figsize=(8, 5))
plt.plot(elbow_table["k"], elbow_table["inertia"], marker="o")
plt.xticks(range(1, 9))
plt.xlabel("Number of groups (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for K-Means")
plt.grid(True, alpha=0.3)
plt.show()

chosen_k = K
kmeans_model = KMeans(n_clusters=chosen_k, n_init=10, random_state=SEED)
kmeans_raw_labels = kmeans_model.fit_predict(X)
shows["kmeans_group"] = by_size(kmeans_raw_labels)

group_sizes = shows["kmeans_group"].value_counts().sort_index()
group_profiles_df = (
    shows.groupby("kmeans_group")[FEATURES].mean().round(1).reindex(range(chosen_k))
)
group_profiles = group_profiles_df.values.tolist()

kids_tag_pct_by_group = (
    shows.assign(has_kids_tag=shows["listed_in"].fillna("").str.contains("Kids' TV"))
    .groupby("kmeans_group")["has_kids_tag"].mean()
    .mul(100).round(1).reindex(range(chosen_k)).tolist()
)

profile_table = group_profiles_df.copy()
profile_table["show_count"] = group_sizes
profile_table["kids_tag_pct"] = kids_tag_pct_by_group
display(profile_table)

results_2 = {
    "elbow_inertia_k1_to_k8": elbow_inertia_k1_to_k8,
    "chosen_k": int(chosen_k),
    "kmeans_group_sizes": group_sizes.astype(int).tolist(),
    "group_profiles": group_profiles,
    "kids_tag_pct_by_group": kids_tag_pct_by_group
}
print(results_2)


#Task 3 · Grow the groups step by step with hierarchical clustering
###Use a reproducible sample of 40 shows to draw the Ward dendrogram, cut that tree into four groups, then fit Ward agglomerative clustering on all 2,408 shows and compare its groups with K-Means.

sample = shows.sample(40, random_state=SEED)
sample_X = X[sample.index]
links = linkage(sample_X, method="ward")

plt.figure(figsize=(14, 6))
dendrogram(
    links, labels=sample["title"].astype(str).tolist(),
    leaf_rotation=90, leaf_font_size=7
)
plt.title("Ward Hierarchical Clustering Dendrogram (40-show sample)")
plt.xlabel("TV show")
plt.ylabel("Ward linkage distance")
plt.tight_layout()
plt.show()

last_join_height = float(links[-1, 2])
print("Height of the last join:", round(last_join_height, 2))

sample_cut_labels = fcluster(links, K, criterion="maxclust")
sample_cut_sizes = (
    pd.Series(sample_cut_labels).value_counts().sort_values(ascending=False).tolist()
)
print("Sample cut sizes (largest first):", sample_cut_sizes)


ward_model = AgglomerativeClustering(n_clusters=K, linkage="ward")
ward_raw_labels = ward_model.fit_predict(X)
shows["ward_group"] = by_size(ward_raw_labels)

ward_group_sizes = (
    shows["ward_group"].value_counts().sort_index().astype(int).tolist()
)
cross_table_df = pd.crosstab(
    shows["kmeans_group"], shows["ward_group"]
).reindex(index=range(K), columns=range(K), fill_value=0)
cross_table = cross_table_df.values.tolist()

print("Ward group sizes:", ward_group_sizes)
print("Cross-tabulation: rows = K-Means groups; columns = Ward groups")
display(cross_table_df)

results_3 = {
    "last_join_height": round(last_join_height, 2),
    "sample_cut_sizes": sample_cut_sizes,
    "ward_group_sizes": ward_group_sizes,
    "cross_table": cross_table
}
print(results_3)


#Task 4 · Recommendation for the catalogue team
###Run K-Means again using the four original features other than n_countries, scaling those four features separately. Compare the resulting group sizes with the five-feature solution.

FEATURES_WITHOUT_COUNTRIES = ["seasons", "release_year", "maturity", "n_genres"]
scaler_without_countries = StandardScaler()
X_without_countries = scaler_without_countries.fit_transform(
    shows[FEATURES_WITHOUT_COUNTRIES]
)

kmeans_without_countries = KMeans(
    n_clusters=K, n_init=10, random_state=SEED
)
labels_without_countries = kmeans_without_countries.fit_predict(X_without_countries)
kmeans_sizes_without_n_countries = (
    pd.Series(by_size(labels_without_countries))
    .value_counts().sort_index().astype(int).tolist()
)

print("Sizes with five features:", group_sizes.astype(int).tolist())
print("Sizes without n_countries:", kmeans_sizes_without_n_countries)



results_4 = {
    "kmeans_sizes_without_n_countries": kmeans_sizes_without_n_countries
}
print(results_4)





















