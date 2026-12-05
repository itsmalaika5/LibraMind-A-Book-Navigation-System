
"""
============================================================
AI OEL PROJECT: LIBRAMIND
MODULE 2: DATA AND MACHINE LEARNING
============================================================

Department: Library Navigation System

This module uses the library navigation dataset to:

1. Explore and understand the dataset.
2. Clean missing values and examine outliers.
3. Prepare data for machine learning.
4. Classify library navigation risk using KNN.
5. Predict cost, expanded nodes, and travel time using KNN Regression.
6. Group locations using K-Means Clustering.
7. Identify navigation sectors.
8. Predict the cluster of a new location.

The menu is called by main.py.
This module does not start automatically when imported.
============================================================
"""


# ============================================================
# SECTION 1: IMPORT REQUIRED LIBRARIES
# ============================================================

# Pandas is used to read and manage the CSV dataset.
import pandas as pd

# NumPy is used for numerical calculations and array operations.
import numpy as np

# Matplotlib is used to create graphs.
import matplotlib.pyplot as plt

# Seaborn is used to create the correlation heatmap.
import seaborn as sns

# These tools are used to divide the dataset into training and testing parts.
from sklearn.model_selection import train_test_split

# StandardScaler changes numerical features to a common scale.
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ColumnTransformer applies different preprocessing to different columns.
from sklearn.compose import ColumnTransformer

# These models are used for classification, regression, and clustering.
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans

# These metrics measure the performance of machine learning models.
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("All libraries imported successfully!")


# ============================================================
# SECTION 2: PROJECT SETTINGS AND GLOBAL VARIABLES
# ============================================================

# Location of the dataset created for the AI OEL project.
DATASET_PATH = (
    r"C:\Users\hp\OneDrive\Desktop\OEL Malaika Arshad AI"
    r"\navigation_data.csv"
)

# These are the six input features used by our machine learning models.
FEATURE_COLUMNS = [
    "Layout_ID",
    "Destination_Rack",
    "Distance",
    "Crowd_Density",
    "Crowd_Level",
    "Floor_Condition"
]

# Risk_Level is the classification target.
CLASSIFICATION_TARGET = "Risk_Level"

# These three columns are the regression targets.
REGRESSION_TARGETS = [
    "Total_Cost",
    "Expanded_Nodes",
    "Travel_Time_Min"
]

# Numerical features contain measurable numeric values.
NUMERICAL_FEATURES = [
    "Distance",
    "Crowd_Density"
]

# Categorical features contain names or categories.
CATEGORICAL_FEATURES = [
    "Layout_ID",
    "Destination_Rack",
    "Crowd_Level",
    "Floor_Condition"
]

# Store the dataset and trained models in global variables.
# This allows different menu options to reuse the same models.

navigation = None

X = None
y_risk = None
y_regression = None

X_train = None
X_test = None

y_risk_train = None
y_risk_test = None

y_regression_train = None
y_regression_test = None

preprocessor = None

X_train_processed = None
X_test_processed = None

final_classifier = None

cost_model = None
nodes_model = None
time_model = None

cluster_scaler = None
kmeans = None
cluster_labels = None

cluster_preprocessor = None
cluster_classifier = None

# This variable prevents the same dataset from being loaded repeatedly.
data_prepared = False


# ============================================================
# SECTION 3: LOAD AND CLEAN THE DATASET
# ============================================================

def load_and_prepare_data():
    """
    Load the CSV dataset and prepare it for machine learning.

    This function:
    1. Reads the dataset.
    2. Removes rows with missing values.
    3. Separates input features and prediction targets.
    4. Splits the dataset into training and testing data.

    The cleaned data is stored in global variables so that
    other functions can use it.
    """

    global navigation
    global X, y_risk, y_regression
    global X_train, X_test
    global y_risk_train, y_risk_test
    global y_regression_train, y_regression_test
    global data_prepared

    # Do not load and prepare the same dataset again.
    if data_prepared:
        return True

    print("\n========== DATASET LOADING ==========")

    # Read the CSV file into a Pandas DataFrame.
    navigation = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully!")

    # Check that all required columns are present.
    required_columns = (
        FEATURE_COLUMNS
        + [CLASSIFICATION_TARGET]
        + REGRESSION_TARGETS
    )

    missing_columns = [
        column for column in required_columns
        if column not in navigation.columns
    ]

    if missing_columns:
        print("Required columns are missing:", missing_columns)
        return False

    # Display how many records are available before cleaning.
    print("Original Dataset Shape:", navigation.shape)

    # Check the number of missing values in each column.
    print("\nMissing Values Before Cleaning:")
    print(navigation.isnull().sum())

    # Remove incomplete records so that features and targets
    # remain aligned when we separate them later.
    navigation = navigation.dropna().copy()

    print("\nMissing Values After Cleaning:")
    print(navigation.isnull().sum())

    print("\nCleaned Dataset Shape:", navigation.shape)

    if navigation.empty:
        print("The dataset has no complete records.")
        return False

    # Separate the six input features from the dataset.
    X = navigation[FEATURE_COLUMNS].copy()

    # Risk_Level is the value that the classifier learns to predict.
    y_risk = navigation[CLASSIFICATION_TARGET].copy()

    # These three numeric values are predicted using regression.
    y_regression = navigation[REGRESSION_TARGETS].copy()

    # Divide the data into training and testing parts.
    # Training data teaches the model.
    # Testing data checks how well the model performs on unseen records.

    (
        X_train,
        X_test,
        y_risk_train,
        y_risk_test,
        y_regression_train,
        y_regression_test
    ) = train_test_split(
        X,
        y_risk,
        y_regression,
        test_size=0.2,
        random_state=42
    )

    print("\n========== DATA SPLITTING ==========")

    print("Training Data Shape:", X_train.shape)
    print("Testing Data Shape:", X_test.shape)

    print("Risk Training Shape:", y_risk_train.shape)
    print("Risk Testing Shape:", y_risk_test.shape)

    print("Regression Training Shape:", y_regression_train.shape)
    print("Regression Testing Shape:", y_regression_test.shape)

    # Mark the dataset as prepared.
    data_prepared = True

    return True


# ============================================================
# SECTION 4: DATASET EXPLORATION
# ============================================================

def explore_dataset():
    """
    Display basic information about the navigation dataset.

    This helps us understand the dataset before training
    any machine learning model.
    """

    print("\n========== DATASET EXPLORATION ==========")

    # Display the first five records.
    print("\nFirst Five Records:")
    print(navigation.head())

    # Display the last five records.
    print("\nLast Five Records:")
    print(navigation.tail())

    # Display column names, data types, and non-null values.
    print("\nDataset Information:")
    navigation.info()

    # Count the missing values in every column.
    print("\nMissing Values:")
    print(navigation.isnull().sum())

    # Display the number of records and columns.
    print("\nDataset Shape:", navigation.shape)

    # Separate numerical and categorical columns.
    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns

    print("\nNumerical Input Features:")
    print(list(numerical_columns))

    print("\nCategorical Input Features:")
    print(list(categorical_columns))


# ============================================================
# SECTION 5: DATA CLEANING AND OUTLIER DETECTION
# ============================================================

def detect_outliers():
    """
    Detect outliers in numerical input features.

    The Interquartile Range (IQR) method identifies values
    that are unusually far from the middle of the data.

    This function reports outliers without deleting them.
    """

    print("\n========== OUTLIER DETECTION ==========")

    # Find the numerical input columns.
    numerical_columns = X.select_dtypes(
        include=np.number
    ).columns

    for column in numerical_columns:

        # Q1 represents the first quartile.
        Q1 = navigation[column].quantile(0.25)

        # Q3 represents the third quartile.
        Q3 = navigation[column].quantile(0.75)

        # IQR measures the range of the middle 50% of values.
        IQR = Q3 - Q1

        # Values outside these limits are treated as outliers.
        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        # Select records outside the acceptable range.
        outliers = navigation[
            (navigation[column] < lower_limit) |
            (navigation[column] > upper_limit)
        ]

        print("\nFeature:", column)
        print("Lower Limit:", lower_limit)
        print("Upper Limit:", upper_limit)
        print("Number of Outliers:", len(outliers))


# ============================================================
# SECTION 6: DATA PREPROCESSING FOR KNN
# ============================================================

def prepare_knn_data():
    """
    Prepare numerical and categorical features for KNN.

    Numerical features are scaled using StandardScaler.
    Categorical features are converted into numeric values
    using OneHotEncoder.

    The ColumnTransformer applies both operations together.
    """

    global preprocessor
    global X_train_processed, X_test_processed

    if X_train_processed is not None:
        return

    print("\n========== KNN DATA PREPROCESSING ==========")

    # Create a preprocessing system for both feature types.
    preprocessor = ColumnTransformer(
        transformers=[
            # Scale numerical values to a common range.
            ("num", StandardScaler(), NUMERICAL_FEATURES),

            # Convert category names into numeric columns.
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             CATEGORICAL_FEATURES)
        ]
    )

    # Learn scaling and encoding rules from training data only.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the same rules to testing data.
    X_test_processed = preprocessor.transform(X_test)

    print("Processed Training Data:")
    print(X_train_processed[:5])

    print("\nProcessed Testing Data:")
    print(X_test_processed[:5])

    print("\nTraining Data Shape:", X_train_processed.shape)
    print("Testing Data Shape:", X_test_processed.shape)


# ============================================================
# SECTION 7: DATA VISUALIZATION
# ============================================================

def display_data_visualizations():
    """
    Display graphs that help us understand the dataset.

    The graphs show risk distribution, travel time,
    numerical relationships, and possible outliers.
    """

    print("\n========== DATA VISUALIZATION ==========")

    # --------------------------------------------------------
    # GRAPH 1: RISK LEVEL DISTRIBUTION
    # --------------------------------------------------------

    # Count the records belonging to each risk category.
    plt.figure(figsize=(7, 5))

    navigation["Risk_Level"].value_counts().plot(kind="bar")

    plt.title("Distribution of Risk Levels")
    plt.xlabel("Risk Level")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # GRAPH 2: TRAVEL TIME HISTOGRAM
    # --------------------------------------------------------

    # A histogram shows how travel time values are distributed.
    plt.figure(figsize=(7, 5))

    plt.hist(navigation["Travel_Time_Min"], bins=10)

    plt.title("Distribution of Robot Travel Time")
    plt.xlabel("Travel Time (Minutes)")
    plt.ylabel("Number of Records")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # GRAPH 3: CORRELATION HEATMAP
    # --------------------------------------------------------

    # Correlation measures the relationship between numerical columns.
    numerical_data = navigation.select_dtypes(include=np.number)

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        numerical_data.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap of Navigation Dataset")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # GRAPH 4: BOXPLOT
    # --------------------------------------------------------

    # A boxplot helps identify the spread of data and outliers.
    plt.figure(figsize=(8, 5))

    navigation[
        ["Distance", "Crowd_Density", "Travel_Time_Min"]
    ].boxplot()

    plt.title("Boxplot of Numerical Features")
    plt.ylabel("Values")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # NUMPY ARRAY OPERATIONS
    # --------------------------------------------------------

    # Convert travel time values into a NumPy array.
    travel_time_array = navigation["Travel_Time_Min"].to_numpy()

    # Calculate basic statistical values.
    print("\n========== NUMPY OPERATIONS ==========")

    print("Average Travel Time:", np.mean(travel_time_array))
    print("Minimum Travel Time:", np.min(travel_time_array))
    print("Maximum Travel Time:", np.max(travel_time_array))


# ============================================================
# SECTION 8: KNN CLASSIFICATION
# ============================================================

def knn_classification():
    """
    Train and evaluate a KNN classification model.

    The classifier predicts whether a library location
    has Low, Medium, or High navigation risk.
    """

    global final_classifier

    print("\n========== KNN CLASSIFICATION ==========")

    # Make sure the features are scaled and encoded.
    prepare_knn_data()

    # Create a KNN classifier using three nearest neighbours.
    final_classifier = KNeighborsClassifier(n_neighbors=3)

    # Train the model using known risk categories.
    final_classifier.fit(
        X_train_processed,
        y_risk_train
    )

    print("KNN Classifier Training Completed!")

    # Predict risk categories for the testing data.
    predictions = final_classifier.predict(X_test_processed)

    print("\nPredicted Risk Levels:")
    print(predictions)

    # Compare predicted values with actual risk categories.
    accuracy = accuracy_score(y_risk_test, predictions)

    print("\n========== CLASSIFICATION RESULTS ==========")

    print("Accuracy:", accuracy)

    # Precision, recall, and F1-score provide more detail
    # about the performance of each risk category.
    print("\nClassification Report:")
    print(
        classification_report(
            y_risk_test,
            predictions,
            zero_division=0
        )
    )

    # A confusion matrix shows correct and incorrect predictions.
    print("Confusion Matrix:")
    print(confusion_matrix(y_risk_test, predictions))


# ============================================================
# SECTION 9: KNN PARAMETER TUNING
# ============================================================

def tune_knn_classifier():
    """
    Compare different K values and distance metrics.

    K represents the number of nearest neighbours used
    when making a prediction.

    This experiment helps us select suitable KNN settings.
    """

    print("\n========== KNN PARAMETER TUNING ==========")

    # Prepare the KNN input features.
    prepare_knn_data()

    # Divide the original training data into a smaller
    # training set and a validation set.
    X_subtrain, X_validation, y_subtrain, y_validation = (
        train_test_split(
            X_train,
            y_risk_train,
            test_size=0.20,
            random_state=42
        )
    )

    print("Training Records:", X_subtrain.shape[0])
    print("Validation Records:", X_validation.shape[0])

    # Create a separate preprocessor for the tuning experiment.
    tuning_preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             CATEGORICAL_FEATURES)
        ]
    )

    # Fit the preprocessor using only the smaller training set.
    X_subtrain_processed = tuning_preprocessor.fit_transform(
        X_subtrain
    )

    # Transform validation data using the same preprocessing rules.
    X_validation_processed = tuning_preprocessor.transform(
        X_validation
    )

    # --------------------------------------------------------
    # EXPERIMENT 1: COMPARE DIFFERENT K VALUES
    # --------------------------------------------------------

    print("\n----- Comparing K Values -----")

    k_values = [3, 5, 7, 9]
    accuracy_scores = []

    for k in k_values:

        # Create a classifier using the current K value.
        model = KNeighborsClassifier(n_neighbors=k)

        # Train the classifier.
        model.fit(X_subtrain_processed, y_subtrain)

        # Predict risk categories for validation records.
        predictions = model.predict(X_validation_processed)

        # Calculate validation accuracy.
        accuracy = accuracy_score(y_validation, predictions)

        accuracy_scores.append(accuracy)

        print("K =", k, "| Accuracy =", accuracy)

    # Display a graph showing how K affects accuracy.
    plt.figure(figsize=(7, 5))

    plt.plot(k_values, accuracy_scores, marker="o")

    plt.title("KNN: K Value vs Accuracy")
    plt.xlabel("K Value")
    plt.ylabel("Validation Accuracy")
    plt.xticks(k_values)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # EXPERIMENT 2: COMPARE DISTANCE METRICS
    # --------------------------------------------------------

    print("\n----- Comparing Distance Metrics -----")

    distance_metrics = ["euclidean", "manhattan"]
    metric_accuracies = []

    for metric in distance_metrics:

        # Create a classifier using the selected distance metric.
        model = KNeighborsClassifier(
            n_neighbors=3,
            metric=metric
        )

        model.fit(X_subtrain_processed, y_subtrain)

        predictions = model.predict(X_validation_processed)

        accuracy = accuracy_score(y_validation, predictions)

        metric_accuracies.append(accuracy)

        print("Metric:", metric, "| Accuracy:", accuracy)

    # --------------------------------------------------------
    # FINAL CLASSIFIER
    # --------------------------------------------------------

    print("\n----- Final KNN Classifier -----")

    # Use the settings selected in our earlier experiments.
    final_classifier = KNeighborsClassifier(
        n_neighbors=3,
        metric="euclidean"
    )

    final_classifier.fit(
        X_train_processed,
        y_risk_train
    )

    # Evaluate the final classifier on the separate test data.
    final_predictions = final_classifier.predict(
        X_test_processed
    )

    print(
        "Final Model Accuracy:",
        accuracy_score(y_risk_test, final_predictions)
    )

    print("\nFinal Classification Report:")
    print(
        classification_report(
            y_risk_test,
            final_predictions,
            zero_division=0
        )
    )

    print("\nFinal Confusion Matrix:")
    print(confusion_matrix(y_risk_test, final_predictions))


# ============================================================
# SECTION 10: KNN REGRESSION
# ============================================================

def knn_regression():
    """
    Train three KNN regression models.

    The models predict:
    1. Total navigation cost.
    2. Number of expanded nodes.
    3. Robot travel time.

    Regression predicts numerical values instead of categories.
    """

    global cost_model
    global nodes_model
    global time_model

    print("\n========== KNN REGRESSION ==========")

    # Make sure the same processed features are used.
    prepare_knn_data()

    # --------------------------------------------------------
    # MODEL 1: PREDICT TOTAL COST
    # --------------------------------------------------------

    print("\n----- KNN Regression: Total Cost -----")

    cost_model = KNeighborsRegressor(n_neighbors=3)

    # Train the model using the actual total cost values.
    cost_model.fit(
        X_train_processed,
        y_regression_train["Total_Cost"]
    )

    # Predict the total cost for testing records.
    cost_predictions = cost_model.predict(X_test_processed)

    print("Actual Total Costs:")
    print(y_regression_test["Total_Cost"].values)

    print("\nPredicted Total Costs:")
    print(cost_predictions)

    # MAE measures the average absolute prediction error.
    print(
        "Mean Absolute Error:",
        mean_absolute_error(
            y_regression_test["Total_Cost"],
            cost_predictions
        )
    )

    # MSE gives larger errors more weight by squaring them.
    print(
        "Mean Squared Error:",
        mean_squared_error(
            y_regression_test["Total_Cost"],
            cost_predictions
        )
    )

    # R2 measures how well the model explains variation in the target.
    print(
        "R2 Score:",
        r2_score(
            y_regression_test["Total_Cost"],
            cost_predictions
        )
    )

    # --------------------------------------------------------
    # MODEL 2: PREDICT EXPANDED NODES
    # --------------------------------------------------------

    print("\n----- KNN Regression: Expanded Nodes -----")

    nodes_model = KNeighborsRegressor(n_neighbors=3)

    nodes_model.fit(
        X_train_processed,
        y_regression_train["Expanded_Nodes"]
    )

    nodes_predictions = nodes_model.predict(X_test_processed)

    print("Actual Expanded Nodes:")
    print(y_regression_test["Expanded_Nodes"].values)

    print("\nPredicted Expanded Nodes:")
    print(nodes_predictions)

    print(
        "Mean Absolute Error:",
        mean_absolute_error(
            y_regression_test["Expanded_Nodes"],
            nodes_predictions
        )
    )

    print(
        "Mean Squared Error:",
        mean_squared_error(
            y_regression_test["Expanded_Nodes"],
            nodes_predictions
        )
    )

    print(
        "R2 Score:",
        r2_score(
            y_regression_test["Expanded_Nodes"],
            nodes_predictions
        )
    )

    # --------------------------------------------------------
    # MODEL 3: PREDICT TRAVEL TIME
    # --------------------------------------------------------

    print("\n----- KNN Regression: Travel Time -----")

    time_model = KNeighborsRegressor(n_neighbors=3)

    time_model.fit(
        X_train_processed,
        y_regression_train["Travel_Time_Min"]
    )

    time_predictions = time_model.predict(X_test_processed)

    print("Actual Travel Time:")
    print(y_regression_test["Travel_Time_Min"].values)

    print("\nPredicted Travel Time:")
    print(time_predictions)

    print(
        "Mean Absolute Error:",
        mean_absolute_error(
            y_regression_test["Travel_Time_Min"],
            time_predictions
        )
    )

    print(
        "Mean Squared Error:",
        mean_squared_error(
            y_regression_test["Travel_Time_Min"],
            time_predictions
        )
    )

    print(
        "R2 Score:",
        r2_score(
            y_regression_test["Travel_Time_Min"],
            time_predictions
        )
    )


# ============================================================
# SECTION 11: K-MEANS CLUSTERING
# ============================================================

def kmeans_clustering():
    """
    Group library navigation locations using K-Means.

    K-Means uses Distance and Crowd_Density to group
    similar locations into four clusters.
    """

    global cluster_scaler
    global kmeans
    global cluster_labels

    print("\n========== K-MEANS CLUSTERING ==========")

    # Select the two features used for clustering.
    cluster_data = navigation[
        ["Distance", "Crowd_Density"]
    ]

    print("\nClustering Data:")
    print(cluster_data.head())

    print("\nClustering Data Shape:", cluster_data.shape)

    # --------------------------------------------------------
    # STEP 1: SCALE CLUSTERING FEATURES
    # --------------------------------------------------------

    # Scaling prevents a feature with larger values
    # from dominating the distance calculations.
    cluster_scaler = StandardScaler()

    cluster_scaled = cluster_scaler.fit_transform(cluster_data)

    print("\nScaled Clustering Data:")
    print(cluster_scaled[:5])

    # --------------------------------------------------------
    # STEP 2: ELBOW METHOD
    # --------------------------------------------------------

    print("\n----- Elbow Method -----")

    # WCSS measures how close records are to their cluster centers.
    # We compare different K values to help choose the cluster count.
    wcss = []

    for k in range(1, 11):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(cluster_scaled)

        wcss.append(model.inertia_)

    print("WCSS Values:")
    print(wcss)

    # Plot the WCSS values against the number of clusters.
    plt.figure(figsize=(7, 5))

    plt.plot(range(1, 11), wcss, marker="o")

    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("WCSS")
    plt.xticks(range(1, 11))
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # STEP 3: TRAIN FINAL K-MEANS MODEL
    # --------------------------------------------------------

    # Our elbow experiment uses four clusters for this project.
    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    # Train K-Means and assign a cluster number to every record.
    cluster_labels = kmeans.fit_predict(cluster_scaled)

    print("\nCluster Labels:")
    print(cluster_labels)

    # Add the cluster number to the original dataset.
    navigation["Cluster"] = cluster_labels

    print("\nRecords with Cluster Labels:")
    print(
        navigation[
            ["Distance", "Crowd_Density", "Cluster"]
        ].head()
    )

    print("\nUpdated Dataset Shape:", navigation.shape)

    # --------------------------------------------------------
    # STEP 4: VISUALIZE CLUSTERS
    # --------------------------------------------------------

    plt.figure(figsize=(8, 6))

    # Each point represents one navigation record.
    plt.scatter(
        cluster_scaled[:, 0],
        cluster_scaled[:, 1],
        c=cluster_labels
    )

    # X marks represent the centers of the four clusters.
    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        marker="X",
        s=200
    )

    plt.title("K-Means Clusters")
    plt.xlabel("Scaled Distance")
    plt.ylabel("Scaled Crowd Density")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # STEP 5: DISPLAY CLUSTER CENTERS
    # --------------------------------------------------------

    # Convert the scaled cluster centers back to original values.
    centers = cluster_scaler.inverse_transform(
        kmeans.cluster_centers_
    )

    cluster_centers = pd.DataFrame(
        centers,
        columns=["Distance", "Crowd_Density"]
    )

    print("\nCluster Centers:")
    print(cluster_centers)

    # --------------------------------------------------------
    # STEP 6: COUNT RECORDS IN EACH CLUSTER
    # --------------------------------------------------------

    print("\nRecords in Each Cluster:")
    print(
        navigation["Cluster"].value_counts().sort_index()
    )


# ============================================================
# SECTION 12: NAVIGATION SECTOR IDENTIFICATION
# ============================================================

def identify_navigation_sectors():
    """
    Give each cluster a meaningful navigation sector name.

    This makes the clustering results easier to understand
    in the library navigation system.
    """

    global cluster_preprocessor
    global cluster_classifier

    print("\n========== NAVIGATION SECTORS ==========")

    # These names describe the four groups of locations.
    sector_names = {
        0: "Far and Crowded Sector",
        1: "Near and Less Crowded Sector",
        2: "Near and Crowded Sector",
        3: "Far and Less Crowded Sector"
    }

    if "Cluster" not in navigation.columns:
        print("Please run K-Means Clustering first.")
        return

    # Add the cluster number to the input features.
    X_cluster = X.copy()

    X_cluster["Cluster"] = cluster_labels

    print("\nUpdated Input Features:")
    print(X_cluster.head())

    print("\nUpdated Shape:", X_cluster.shape)

    # Convert cluster numbers into understandable sector names.
    navigation["Sector"] = navigation["Cluster"].map(sector_names)

    print("\nNavigation Sectors:")
    print(
        navigation[
            ["Distance", "Crowd_Density", "Cluster", "Sector"]
        ].head()
    )

    # Count how many records belong to each sector.
    print("\nRecords in Each Sector:")
    print(navigation["Sector"].value_counts())

    # --------------------------------------------------------
    # KNN CLASSIFICATION WITH CLUSTER FEATURE
    # --------------------------------------------------------

    print("\n----- KNN with Cluster Feature -----")

    # Divide the updated features into training and testing data.
    (
        X_cluster_train,
        X_cluster_test,
        y_cluster_train,
        y_cluster_test
    ) = train_test_split(
        X_cluster,
        y_risk,
        test_size=0.2,
        random_state=42
    )

    print("Training Shape:", X_cluster_train.shape)
    print("Testing Shape:", X_cluster_test.shape)

    # Identify numerical and categorical features.
    numerical_features_cluster = [
        "Distance",
        "Crowd_Density",
        "Cluster"
    ]

    categorical_features_cluster = [
        "Layout_ID",
        "Destination_Rack",
        "Crowd_Level",
        "Floor_Condition"
    ]

    # Create a preprocessing system for the updated features.
    cluster_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features_cluster
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features_cluster
            )
        ]
    )

    # Fit preprocessing rules on training data.
    X_cluster_train_processed = cluster_preprocessor.fit_transform(
        X_cluster_train
    )

    # Apply the same rules to testing data.
    X_cluster_test_processed = cluster_preprocessor.transform(
        X_cluster_test
    )

    print("\nTraining Data Shape:", X_cluster_train_processed.shape)
    print("Testing Data Shape:", X_cluster_test_processed.shape)

    # Train a KNN classifier using the additional cluster feature.
    cluster_classifier = KNeighborsClassifier(n_neighbors=3)

    cluster_classifier.fit(
        X_cluster_train_processed,
        y_cluster_train
    )

    # Predict risk levels for the testing records.
    cluster_predictions = cluster_classifier.predict(
        X_cluster_test_processed
    )

    print("\nPredicted Risk Levels:")
    print(cluster_predictions)

    # Evaluate the classifier.
    cluster_accuracy = accuracy_score(
        y_cluster_test,
        cluster_predictions
    )

    print("\nKNN Accuracy with Cluster Feature:", cluster_accuracy)

    print("\nClassification Report:")
    print(
        classification_report(
            y_cluster_test,
            cluster_predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_cluster_test,
            cluster_predictions
        )
    )


# ============================================================
# SECTION 13: PREDICT CLUSTER FOR A NEW LOCATION
# ============================================================

def predict_new_location():
    """
    Ask the user for a new location's distance and crowd density.

    K-Means predicts which existing cluster the new location
    belongs to. The cluster number is then converted into
    a meaningful navigation sector.
    """

    print("\n========== NEW LOCATION PREDICTION ==========")

    # Make sure the K-Means model has already been trained.
    if kmeans is None or cluster_scaler is None:
        print("Please run K-Means Clustering first.")
        return

    try:

        # Ask the user to enter the two clustering features.
        new_distance = float(input("Enter Distance: "))

        new_crowd_density = float(
            input("Enter Crowd Density (0-100): ")
        )

    except ValueError:

        # Stop if the user enters text instead of numbers.
        print("Invalid input. Please enter numeric values.")
        return

    # Check that the entered values are within reasonable limits.
    if new_distance < 0:
        print("Distance cannot be negative.")
        return

    if not 0 <= new_crowd_density <= 100:
        print("Crowd Density must be between 0 and 100.")
        return

    # Store the new location in a DataFrame.
    # The column names must match the training data.
    new_location = pd.DataFrame(
        [[new_distance, new_crowd_density]],
        columns=["Distance", "Crowd_Density"]
    )

    print("\nNew Location:")
    print(new_location)

    # Scale the new location using the same scaler
    # that was fitted on the original clustering dataset.
    new_location_scaled = cluster_scaler.transform(new_location)

    # Predict the cluster number for the new location.
    new_cluster = kmeans.predict(new_location_scaled)

    # Convert cluster numbers into sector descriptions.
    sector_names = {
        0: "Far and Crowded Sector",
        1: "Near and Less Crowded Sector",
        2: "Near and Crowded Sector",
        3: "Far and Less Crowded Sector"
    }

    predicted_cluster = int(new_cluster[0])

    print("\nNew Location Cluster:", predicted_cluster)

    print(
        "Navigation Sector:",
        sector_names[predicted_cluster]
    )


# ============================================================
# SECTION 14: MODULE 2 MENU
# ============================================================

def module2_menu():
    """
    Display the Module 2 menu.

    The user can select individual machine learning tasks.
    Option 6 returns to the main menu in main.py.
    """

    # Load and prepare the dataset when Module 2 is opened.
    if not load_and_prepare_data():
        print("\nModule 2 could not be started.")
        return

    while True:

        print("\n")
        print("=" * 55)
        print("          LIBRAMIND - DATA AND MACHINE LEARNING")
        print("=" * 55)

        print("1. Dataset Exploration and Preprocessing")
        print("2. KNN Classification")
        print("3. KNN Regression")
        print("4. K-Means Clustering and Navigation Sectors")
        print("5. Predict Cluster for a New Location")
        print("6. Back to Main Menu")

        print("=" * 55)

        choice = input("Enter your choice: ").strip()

        if choice == "1":

            explore_dataset()
            detect_outliers()
            prepare_knn_data()
            display_data_visualizations()

        elif choice == "2":

            knn_classification()

        elif choice == "3":

            knn_regression()

        elif choice == "4":

            kmeans_clustering()
            identify_navigation_sectors()

        elif choice == "5":

            predict_new_location()

        elif choice == "6":

            print("\nReturning to the Main Menu...")
            break

        else:

            print("\nInvalid choice. Please select an option from 1 to 6.")


# ============================================================
# SECTION 15: RUN MODULE 2 DIRECTLY FOR TESTING
# ============================================================

# This condition allows us to test Module 2 separately.
# When main.py imports module2.py, the menu will not
# automatically start. main.py will call module2_menu().

if __name__ == "__main__":
    module2_menu()
