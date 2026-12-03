#Step 1 :import libaray
import pandas as pd
import numpy as np
print("All libraries imported successfully!")
# Step 2: Load the Dataset
# Read the library dataset from the CSV file
navigation = pd.read_csv(r"C:\Users\hp\OneDrive\Desktop\OEL Malaika Arshad AI\navigation_data.csv")
print("Dataset loaded successfully!")
# Step 3: Display First Five Rows
print(navigation.head())
# step 4: Display Last 5 rows
print(navigation.tail())

# Step 5: Explore the Dataset
print(navigation.info())

# Step 6: Check Missing Values
print(navigation.isnull().sum())

# Step 7: Separate Input Features (X) and Prediction Targets (y)
X = navigation[[
    "Layout_ID",
    "Destination_Rack",
    "Distance",
    "Crowd_Density",
    "Crowd_Level",
    "Floor_Condition"
]]

# Classification target
y_risk = navigation["Risk_Level"]

# Regression targets
y_regression = navigation[[
    "Total_Cost",
    "Expanded_Nodes",
    "Travel_Time_Min"
]]
# Step 8: Identify Numerical and Categorical Columns

numerical_columns = X.select_dtypes(include=np.number).columns
categorical_columns = X.select_dtypes(exclude=np.number).columns

print("Numerical Columns:")
print(list(numerical_columns))

print("Categorical Columns:")
print(list(categorical_columns))
# Step 9: Check and Handle Missing Values

print("Missing Values Before Handling:")
print(navigation.isnull().sum())

navigation = navigation.dropna()

print("\nMissing Values After Handling:")
print(navigation.isnull().sum())

# Step 10: Detect and Handle Outliers

for column in numerical_columns:

    Q1 = navigation[column].quantile(0.25)
    Q3 = navigation[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = navigation[
        (navigation[column] < lower_limit) |
        (navigation[column] > upper_limit)
    ]

    print(column, "Outliers:", len(outliers))
# Step 11: Encode Categorical Columns

X_encoded = pd.get_dummies(
    X,
    columns=categorical_columns,
    dtype=int
)

print("Encoded Dataset:")
print(X_encoded.head())

print("\nEncoded Dataset Shape:")
print(X_encoded.shape)

# Step 12: Split Dataset into Training and Testing Data

from sklearn.model_selection import train_test_split

X_train, X_test, y_risk_train, y_risk_test, y_regression_train, y_regression_test = train_test_split(
    X,
    y_risk,
    y_regression,
    test_size=0.2,
    random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("Risk Training Shape:", y_risk_train.shape)
print("Risk Testing Shape:", y_risk_test.shape)

print("Regression Training Shape:", y_regression_train.shape)
print("Regression Testing Shape:", y_regression_test.shape)

# Step 13: Scale Numerical Features

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numerical_columns] = scaler.fit_transform(
    X_train[numerical_columns]
)

X_test_scaled[numerical_columns] = scaler.transform(
    X_test[numerical_columns]
)

print("Scaled Training Data:")
print(X_train_scaled.head())

print("\nScaled Testing Data:")
print(X_test_scaled.head())

# Step 14: Class Distribution Graph

import matplotlib.pyplot as plt

plt.figure(figsize=(7, 5))

navigation["Risk_Level"].value_counts().plot(
    kind="bar"
)

plt.title("Distribution of Risk Levels")
plt.xlabel("Risk Level")
plt.ylabel("Number of Records")
plt.xticks(rotation=0)
plt.show()

# Step 15: Histogram of Travel Time

plt.figure(figsize=(7, 5))

plt.hist(navigation["Travel_Time_Min"], bins=10)

plt.title("Distribution of Robot Travel Time")
plt.xlabel("Travel Time (Minutes)")
plt.ylabel("Number of Records")

plt.show()

# Step 16: Correlation Heatmap

import seaborn as sns

numerical_data = navigation.select_dtypes(include=np.number)

plt.figure(figsize=(10, 7))

sns.heatmap(
    numerical_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap of Navigation Dataset")
plt.show()

# Step 17: Boxplot of Numerical Features

plt.figure(figsize=(8, 5))

navigation[["Distance", "Crowd_Density", "Travel_Time_Min"]].boxplot()

plt.title("Boxplot of Navigation Features")
plt.ylabel("Values")

plt.show()

# Step 18: NumPy Array Operations

travel_time_array = navigation["Travel_Time_Min"].to_numpy()

print("Average Travel Time:", np.mean(travel_time_array))
print("Minimum Travel Time:", np.min(travel_time_array))
print("Maximum Travel Time:", np.max(travel_time_array))

# Part 2: KNN Classification

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 2: Prepare Features for KNN Classification

numerical_features = [
    "Distance",
    "Crowd_Density"
]

categorical_features = [
    "Layout_ID",
    "Destination_Rack",
    "Crowd_Level",
    "Floor_Condition"
]

# Step 3: Create Data Preprocessor

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)
# Step 4: Transform the training and testing data

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Processed Training Data:")
print(X_train_processed[:5])

print("\nProcessed Testing Data:")
print(X_test_processed[:5])

print("\nTraining Data Shape:", X_train_processed.shape)
print("Testing Data Shape:", X_test_processed.shape)

# Step 5: Create KNN Classifier

classifier = KNeighborsClassifier(n_neighbors=3)

# Step 6: Train the KNN Classifier

classifier.fit(X_train_processed, y_risk_train)

print("KNN Classifier Training Completed!")

# Step 7: Predict Risk Levels

result = classifier.predict(X_test_processed)

print("Predicted Risk Levels:")
print(result)

# Step 8: Evaluate the KNN Classifier

from sklearn.metrics import accuracy_score

print("Accuracy:", accuracy_score(y_risk_test, result))

print("\nClassification Report:")
print(classification_report(y_risk_test, result))

print("Confusion Matrix:")
print(confusion_matrix(y_risk_test, result))

# Step 11: Create Training and Validation Sets

X_subtrain, X_validation, y_subtrain, y_validation = train_test_split(
    X_train,
    y_risk_train,
    test_size=0.20,
    random_state=42
)

print("Training Records:", X_subtrain.shape[0])
print("Validation Records:", X_validation.shape[0])

# Step 12: Prepare Tuning Data

tuning_preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

X_subtrain_processed = tuning_preprocessor.fit_transform(X_subtrain)

X_validation_processed = tuning_preprocessor.transform(X_validation)

print("Training Shape:", X_subtrain_processed.shape)
print("Validation Shape:", X_validation_processed.shape)

# Step 13: Compare Different K Values

k_values = [3, 5, 7, 9]
accuracy_scores = []

for k in k_values:

    model = KNeighborsClassifier(n_neighbors=k)

    model.fit(X_subtrain_processed, y_subtrain)

    predictions = model.predict(X_validation_processed)

    accuracy = accuracy_score(y_validation, predictions)

    accuracy_scores.append(accuracy)

    print("K =", k, "| Accuracy =", accuracy)

# Step 15: K Value vs Accuracy Graph

plt.figure(figsize=(7, 5))

plt.plot(k_values, accuracy_scores, marker='o')

plt.title("KNN: K Value vs Accuracy")
plt.xlabel("K Value")
plt.ylabel("Validation Accuracy")
plt.xticks(k_values)
plt.grid(True)

plt.show()

# Step 16: Compare Distance Metrics

distance_metrics = ["euclidean", "manhattan"]
metric_accuracies = []

for metric in distance_metrics:

    model = KNeighborsClassifier(
        n_neighbors=3,
        metric=metric
    )

    model.fit(X_subtrain_processed, y_subtrain)

    predictions = model.predict(X_validation_processed)

    accuracy = accuracy_score(y_validation, predictions)

    metric_accuracies.append(accuracy)

    print("Metric:", metric, "| Accuracy:", accuracy)

# Step 17: Final KNN Classifier

final_classifier = KNeighborsClassifier(
    n_neighbors=3,
    metric="euclidean"
)

final_classifier.fit(X_train_processed, y_risk_train)

final_predictions = final_classifier.predict(X_test_processed)

print("Final Model Accuracy:", accuracy_score(y_risk_test, final_predictions))

print("\nClassification Report:")
print(classification_report(y_risk_test, final_predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_risk_test, final_predictions))

from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 19: KNN Regressor for Total Cost

cost_model = KNeighborsRegressor(n_neighbors=3)

cost_model.fit(
    X_train_processed,
    y_regression_train["Total_Cost"]
)

print("KNN Regressor Training Completed!")

# Step 20: Predict Total Cost

cost_predictions = cost_model.predict(X_test_processed)

print("Actual Total Costs:")
print(y_regression_test["Total_Cost"].values)

print("\nPredicted Total Costs:")
print(cost_predictions)

# Step 21: Evaluate Total Cost Model

print("Mean Absolute Error:", mean_absolute_error(
    y_regression_test["Total_Cost"], cost_predictions
))

print("Mean Squared Error:", mean_squared_error(
    y_regression_test["Total_Cost"], cost_predictions
))

print("R2 Score:", r2_score(
    y_regression_test["Total_Cost"], cost_predictions
))

# Step 22: KNN Regressor for Expanded Nodes

nodes_model = KNeighborsRegressor(n_neighbors=3)

nodes_model.fit(
    X_train_processed,
    y_regression_train["Expanded_Nodes"]
)

print("KNN Regressor Training Completed for Expanded Nodes!")

# Step 23: Predict Expanded Nodes

nodes_predictions = nodes_model.predict(X_test_processed)

print("Actual Expanded Nodes:")
print(y_regression_test["Expanded_Nodes"].values)

print("\nPredicted Expanded Nodes:")
print(nodes_predictions)

# Step 24: Evaluate Expanded Nodes Model

print("Mean Absolute Error:", mean_absolute_error(
    y_regression_test["Expanded_Nodes"], nodes_predictions
))

print("Mean Squared Error:", mean_squared_error(
    y_regression_test["Expanded_Nodes"], nodes_predictions
))

print("R2 Score:", r2_score(
    y_regression_test["Expanded_Nodes"], nodes_predictions
))

# Step 25: KNN Regressor for Travel Time

time_model = KNeighborsRegressor(n_neighbors=3)

time_model.fit(
    X_train_processed,
    y_regression_train["Travel_Time_Min"]
)

print("KNN Regressor Training Completed for Travel Time!")

# Step 26: Predict Travel Time

time_predictions = time_model.predict(X_test_processed)

print("Actual Travel Time:")
print(y_regression_test["Travel_Time_Min"].values)

print("\nPredicted Travel Time:")
print(time_predictions)
#%%
# Step 27: Evaluate Travel Time Model

print("Mean Absolute Error:", mean_absolute_error(
    y_regression_test["Travel_Time_Min"], time_predictions
))

print("Mean Squared Error:", mean_squared_error(
    y_regression_test["Travel_Time_Min"], time_predictions
))

print("R2 Score:", r2_score(
    y_regression_test["Travel_Time_Min"], time_predictions
))

from sklearn.cluster import KMeans

# Step 29: Select Features for Clustering

cluster_data = navigation[[
    "Distance",
    "Crowd_Density"
]]

print(cluster_data.head())
print("\nClustering Data Shape:", cluster_data.shape)

# Step 30: Scale Clustering Features

cluster_scaler = StandardScaler()

cluster_scaled = cluster_scaler.fit_transform(cluster_data)

print("Scaled Clustering Data:")
print(cluster_scaled[:5])

# Step 31: Elbow Method

wcss = []

for k in range(1, 11):

    model = KMeans(n_clusters=k, random_state=42, n_init=10)

    model.fit(cluster_scaled)

    wcss.append(model.inertia_)

print("WCSS Values:")
print(wcss)

# Step 32: Elbow Graph

plt.figure(figsize=(7, 5))

plt.plot(range(1, 11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")

plt.xticks(range(1, 11))
plt.grid(True)

plt.show()

# Step 33: Final K-Means Model

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)

cluster_labels = kmeans.fit_predict(cluster_scaled)

print("Cluster Labels:")
print(cluster_labels)

# Step 34: Add Cluster Labels to Dataset

navigation["Cluster"] = cluster_labels

print(navigation[["Distance", "Crowd_Density", "Cluster"]].head())

print("\nDataset Shape:", navigation.shape)

# Step 35: Visualize K-Means Clusters

plt.figure(figsize=(8, 6))

plt.scatter(
    cluster_scaled[:, 0],
    cluster_scaled[:, 1],
    c=cluster_labels
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    marker='X',
    s=200
)

plt.title("K-Means Clusters")
plt.xlabel("Scaled Distance")
plt.ylabel("Scaled Crowd Density")

plt.show()

# Step 36: Display Cluster Centers

centers = cluster_scaler.inverse_transform(
    kmeans.cluster_centers_
)

cluster_centers = pd.DataFrame(
    centers,
    columns=["Distance", "Crowd_Density"]
)

print("Cluster Centers:")
print(cluster_centers)
# Step 38: Count Records in Each Cluster

print("Records in Each Cluster:")
print(navigation["Cluster"].value_counts().sort_index())
# Step 39: Add Cluster as an Input Feature

X_cluster = X.copy()
X_cluster["Cluster"] = cluster_labels

print("Updated Input Features:")
print(X_cluster.head())

print("\nUpdated Shape:", X_cluster.shape)

# Step 40: Define Navigation Sectors

sector_names = {
    0: "Far and Crowded Sector",
    1: "Near and Less Crowded Sector",
    2: "Near and Crowded Sector",
    3: "Far and Less Crowded Sector"
}

navigation["Sector"] = navigation["Cluster"].map(sector_names)

print(navigation[["Distance", "Crowd_Density", "Cluster", "Sector"]].head())

# Step 41: Count Records in Each Sector

print("Records in Each Sector:")
print(navigation["Sector"].value_counts())
# Step 42: Add Cluster as an Input Feature

X_cluster = X.copy()

X_cluster["Cluster"] = cluster_labels

print("Updated Input Features:")
print(X_cluster.head())

print("\nUpdated Shape:", X_cluster.shape)
# Step 43: Split Updated Data

X_cluster_train, X_cluster_test, y_cluster_train, y_cluster_test = train_test_split(
    X_cluster,
    y_risk,
    test_size=0.2,
    random_state=42
)

print("Training Shape:", X_cluster_train.shape)
print("Testing Shape:", X_cluster_test.shape)

# Step 44: Prepare Updated Features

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

cluster_preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features_cluster),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features_cluster)
    ]
)

X_cluster_train_processed = cluster_preprocessor.fit_transform(X_cluster_train)

X_cluster_test_processed = cluster_preprocessor.transform(X_cluster_test)

print("Training Data Shape:", X_cluster_train_processed.shape)
print("Testing Data Shape:", X_cluster_test_processed.shape)

# Step 45: Train KNN with Cluster Feature
cluster_classifier = KNeighborsClassifier(n_neighbors=3)

cluster_classifier.fit(
    X_cluster_train_processed,
    y_cluster_train
)

cluster_predictions = cluster_classifier.predict(
    X_cluster_test_processed
)

print("Predicted Risk Levels:")
print(cluster_predictions)
# Step 46: Evaluate KNN with Cluster Feature

cluster_accuracy = accuracy_score(
    y_cluster_test,
    cluster_predictions
)

print("KNN Accuracy with Cluster Feature:", cluster_accuracy)

print("\nClassification Report:")
print(classification_report(y_cluster_test, cluster_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_cluster_test, cluster_predictions))

# Step 47: Enter a New Location

new_distance = float(input("Enter Distance: "))

new_crowd_density = float(input("Enter Crowd Density: "))

new_location = pd.DataFrame(
    [[new_distance, new_crowd_density]],
    columns=["Distance", "Crowd_Density"]
)

print("\nNew Location:")
print(new_location)

# Step 48: Predict Cluster for New Location

new_location_scaled = cluster_scaler.transform(new_location)

new_cluster = kmeans.predict(new_location_scaled)

print("New Location Cluster:", new_cluster[0])

print("Navigation Sector:", sector_names[new_cluster[0]])