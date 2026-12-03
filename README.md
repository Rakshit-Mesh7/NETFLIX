# NETFLIX

# TV Show Clustering Project --- README

## Project overview

This project analyses a public streaming-catalogue snapshot and groups
TV shows using unsupervised machine-learning methods. The goal is to
identify numerical patterns in the catalogue, interpret the resulting
groups, compare two clustering methods, and explain how the results
could support catalogue work.

The analysis uses only catalogue metadata. It does **not** measure
viewing behaviour, popularity, audience satisfaction, or Netflix's
internal categories.

## Dataset

-   Input file: `netflix_titles.csv`
-   Total records: 7,787
-   TV Shows in the original data: 2,410
-   TV Shows retained after removing records without an age rating:
    2,408
-   Movies are excluded from the clustering analysis.

## Features used for clustering

Five numerical features are created:

1.  `seasons` --- number extracted from the TV Show `duration`.
2.  `release_year` --- the show's release year.
3.  `maturity` --- age-rating level mapped to a numeric scale:
    -   `0`: kids ratings
    -   `1`: parental-guidance ratings
    -   `2`: teen ratings
    -   `3`: adult or unrated categories specified in the assignment
4.  `n_genres` --- number of comma-separated genre tags plus one.
5.  `n_countries` --- number of comma-separated countries plus one. A
    missing country value is counted as one, as required by the
    assignment.

The `Kids' TV` genre tag is **not** used to build clusters. It is
checked only after clustering to help interpret the groups.

## Tools and methods

The notebook uses:

-   Python
-   pandas and NumPy for data preparation
-   scikit-learn `StandardScaler` for feature scaling
-   scikit-learn `KMeans` for K-Means clustering
-   SciPy Ward linkage and dendrogram for hierarchical clustering
-   scikit-learn `AgglomerativeClustering` for hierarchical clustering
    across all retained shows
-   Matplotlib for charts

Reproducibility settings:

-   `random_state = 42`
-   `n_init = 10`
-   Selected number of clusters: `K = 4`

## Work completed

### Task 1 --- Prepare the TV shows

-   Filtered the dataset to keep TV Shows only.
-   Created the five numerical features.
-   Removed the two TV Shows without an age rating.
-   Checked missing values and season statistics.
-   Ran K-Means with four clusters on the unscaled features to
    demonstrate why scaling is needed.
-   Applied `StandardScaler` and stored the scaled feature matrix as
    `X`.

Key results:

-   TV Shows before rating removal: **2,410**
-   TV Shows retained: **2,408**
-   Median seasons: **1**
-   Maximum seasons: **16**
-   Unscaled K-Means group sizes, largest first: **1,785; 518; 95; 10**
-   After scaling, each feature has a mean close to **0** and standard
    deviation close to **1**.

### Task 2 --- K-Means clustering

-   Calculated K-Means inertia for `k = 1` through `k = 8`.
-   Plotted the elbow curve.
-   Selected **K = 4** as a practical balance between simplicity and
    useful group profiles.
-   Calculated group sizes and average feature profiles.
-   Calculated the percentage of shows in each group tagged `Kids' TV`,
    after the groups had been created.

Elbow inertia for `k = 1` to `8`:

`12,040; 9,427; 7,980; 6,553; 5,586; 4,679; 4,260; 3,936`

K-Means group sizes, largest first:

  --------------------------------------------------------------------------------
  Group   Number of   Average   Average    Average   Average     Average  Kids' TV
              shows   seasons   release   maturity    genres   countries       tag
                                   year                                  
  ------- --------- --------- --------- ---------- --------- ----------- ---------
  0           1,586       1.4    2017.0        2.5       2.6         1.1      0.9%

  1             596       1.7    2016.0        0.5       1.6         1.1     58.9%

  2             160       6.3    2010.4        2.1       2.2         1.1      8.8%

  3              66       2.0    2013.9        1.2       2.0         3.5     51.5%
  --------------------------------------------------------------------------------

Interpretive names used in the notebook:

-   Group 0: Recent, mature short-run shows.
-   Group 1: Younger-audience short-run shows.
-   Group 2: Older, long-running shows.
-   Group 3: Multi-country, guidance-oriented shows.

These names are descriptive interpretations of the numerical profiles,
not official catalogue categories.

### Task 3 --- Hierarchical clustering

-   Selected a reproducible sample of 40 shows using
    `sample(40, random_state=42)`.
-   Built a Ward-linkage hierarchical tree and displayed its dendrogram.
-   Cut the sample tree into four groups.
-   Applied Ward agglomerative clustering to all 2,408 retained shows.
-   Compared the K-Means and Ward assignments with a cross-tabulation.

Key results:

-   Height of the final join in the sample dendrogram: **9.38**
-   Sample cut group sizes, largest first: **19; 11; 5; 5**
-   Ward group sizes on all shows, largest first: **1,167; 1,009; 167;
    65**

Cross-tabulation (rows are K-Means groups; columns are Ward groups):

  K-Means group     Ward 0   Ward 1   Ward 2   Ward 3
  --------------- -------- -------- -------- --------
  0                  1,119      454       13        0
  1                     47      535       14        0
  2                      1       20      139        0
  3                      0        0        1       65

The two methods show strong agreement for the small fourth group: 65 of
the 66 shows in K-Means Group 3 are also in Ward Group 3. The larger
groups show more mixing, especially K-Means Group 0 across Ward Groups 0
and 1.

### Task 4 --- Catalogue recommendation

-   Re-ran K-Means with the same `K = 4` using four features, excluding
    `n_countries`.
-   Scaled those four features separately.
-   Compared group sizes with the five-feature model.

Group sizes with all five features:

`1,586; 596; 160; 66`

Group sizes without `n_countries`:

`1,594; 593; 162; 59`

The sizes change modestly, suggesting that adding the country-count
feature affects some assignments but does not radically change the
overall size distribution.

The notebook recommends using Group 1 as a starting point for reviewing
younger-audience programming because its average maturity score is 0.5
and 58.9% of its shows carry the `Kids' TV` tag. The groups cannot
establish whether viewers watched, liked, or completed these shows.

## How to run the notebook

1.  Open Google Colab.
2.  Upload `TV_Show_Clustering_Project_Completed.ipynb`.
3.  Upload `netflix_titles.csv` when prompted, if it is not already in
    the Colab working directory.
4.  Choose **Runtime → Run all**.
5.  Check that all cells finish without errors and that the tables,
    printed `results_1` to `results_4` dictionaries, elbow chart, and
    dendrogram are visible.
6.  Save or download the executed notebook as the single `.ipynb`
    submission file.

## Files

-   `TV_Show_Clustering_Project_Completed.ipynb` --- completed analysis
    notebook.
-   `netflix_titles.csv` --- input dataset required to run the notebook.
-   `README.md` --- this project guide.

## Limitations

-   The clusters are exploratory groupings based on five catalogue
    metadata features.
-   Clustering does not prove that the groups are natural, permanent, or
    the only valid segmentation.
-   The elbow curve has no single perfectly sharp corner, and the two
    clustering methods do not fully agree on all shows.
-   Catalogue metadata cannot support conclusions about actual viewing,
    engagement, satisfaction, or audience preferences.
-   These clusters should not be described as Netflix's real internal
    categories.
