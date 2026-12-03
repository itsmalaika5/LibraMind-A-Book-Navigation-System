
# Module 3: Neural Networks and Evaluation

# Step 1: Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("All libraries imported successfully!")


# Step 2: Load the Dataset

navigation = pd.read_csv(
    r"C:\Users\hp\OneDrive\Desktop\OEL Malaika Arshad AI\navigation_data.csv"
)

print("Dataset loaded successfully!")


# Step 3: Select Input Features and Target

X = navigation[[
    "Layout_ID",
    "Destination_Rack",
    "Distance",
    "Crowd_Density",
    "Crowd_Level",
    "Floor_Condition"
]]

y_risk = navigation["Risk_Level"]


# Step 4: Split Dataset into Training and Testing Data

X_train, X_test, y_risk_train, y_risk_test = train_test_split(
    X,
    y_risk,
    test_size=0.2,
    random_state=42
)


# Step 5: Prepare the Data Preprocessor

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

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# Step 6: Transform Training and Testing Data

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# Step 7: Convert Processed Data into NumPy Arrays

if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_train_processed = X_train_processed.astype("float32")
X_test_processed = X_test_processed.astype("float32")


# Step 8: Encode Risk Labels

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_risk_train)

y_test_encoded = label_encoder.transform(y_risk_test)

print("Risk Classes:", label_encoder.classes_)

print("Training Data Shape:", X_train_processed.shape)

print("Testing Data Shape:", X_test_processed.shape)

print("Training Labels Shape:", y_train_encoded.shape)

print("Testing Labels Shape:", y_test_encoded.shape)


# Step 9: Train KNN Classifier for Comparison

knn_model = KNeighborsClassifier(
    n_neighbors=3,
    metric="euclidean"
)

knn_model.fit(X_train_processed, y_risk_train)

knn_predictions = knn_model.predict(X_test_processed)

print("KNN Model Accuracy:", accuracy_score(
    y_risk_test, knn_predictions
))



# Step 10: Build ANN Model 1

model1 = Sequential()

model1.add(Dense(16, activation='relu',
                 input_shape=(X_train_processed.shape[1],)))

model1.add(Dense(8, activation='relu'))

model1.add(Dense(3, activation='softmax'))

model1.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nANN Model 1 Summary:")
model1.summary()


# Step 11: Early Stopping

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)


# Step 12: Train ANN Model 1

history1 = model1.fit(
    X_train_processed,
    y_train_encoded,
    epochs=40,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# Step 13: Build ANN Model 2

model2 = Sequential([
    tf.keras.Input(shape=(X_train_processed.shape[1],)),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')
])

model2.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nANN Model 2 Summary:")
model2.summary()


# Step 14: Train ANN Model 2

history2 = model2.fit(
    X_train_processed,
    y_train_encoded,
    epochs=40,
    validation_split=0.2,
    callbacks=[
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
    ],
    verbose=1
)

# Step 15: Compare ANN Training Accuracy

plt.figure(figsize=(9, 5))

plt.plot(history1.history['accuracy'], label='Model 1 Training')
plt.plot(history1.history['val_accuracy'], label='Model 1 Validation')

plt.plot(history2.history['accuracy'], label='Model 2 Training')
plt.plot(history2.history['val_accuracy'], label='Model 2 Validation')

plt.title("ANN Models Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()


# Step 16: Compare ANN Training Loss

plt.figure(figsize=(9, 5))

plt.plot(history1.history['loss'], label='Model 1 Training')
plt.plot(history1.history['val_loss'], label='Model 1 Validation')

plt.plot(history2.history['loss'], label='Model 2 Training')
plt.plot(history2.history['val_loss'], label='Model 2 Validation')

plt.title("ANN Models Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# Step 17: Compare ANN Architectures

model_comparison = pd.DataFrame({
    "Model": ["ANN Model 1", "ANN Model 2"],

    "Hidden Layers": [2, 3],

    "Neurons": ["16, 8", "32, 16, 8"],

    "Parameters": [
        model1.count_params(),
        model2.count_params()
    ],

    "Training Accuracy": [
        max(history1.history['accuracy']),
        max(history2.history['accuracy'])
    ],

    "Validation Accuracy": [
        max(history1.history['val_accuracy']),
        max(history2.history['val_accuracy'])
    ],

    "Validation Loss": [
        min(history1.history['val_loss']),
        min(history2.history['val_loss'])
    ]
})

print("\nANN ARCHITECTURE COMPARISON")
print(model_comparison.to_string(index=False))


# Step 18: Select the Best ANN Model

best_model = model1

if max(history2.history['val_accuracy']) > max(history1.history['val_accuracy']):
    best_model = model2

print("\nBest ANN Model Selected:", 
      "Model 2" if best_model == model2 else "Model 1")
best_model = model1

if (
    max(history2.history['val_accuracy']) > max(history1.history['val_accuracy'])
    or
    (
        max(history2.history['val_accuracy']) == max(history1.history['val_accuracy'])
        and min(history2.history['val_loss']) < min(history1.history['val_loss'])
    )
):
    best_model = model2

print("Best ANN Model Selected:",
      "Model 2" if best_model == model2 else "Model 1")

#part2


# Step 19: Evaluate KNN and Best ANN Model

# Import evaluation metrics to measure model performance
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Get prediction probabilities from the selected ANN model
ann_probabilities = best_model.predict(X_test_processed)

# Select the class with the highest probability for each prediction
ann_predictions = np.argmax(ann_probabilities, axis=1)

# Predict risk classes using the trained KNN model
knn_predictions = knn_model.predict(X_test_processed)

# Convert KNN class labels into numerical values
knn_predictions_encoded = label_encoder.transform(knn_predictions)

# Store the names of both models for comparison
models = ["KNN", "Best ANN"]

# Store the predictions made by both models
predictions = [knn_predictions_encoded, ann_predictions]

# Compare the performance of both models
for model_name, model_predictions in zip(models, predictions):

    # Display the name of the model being evaluated
    print("\n", model_name, "Evaluation")

    # Calculate the percentage of correct predictions
    print("Accuracy:",
          accuracy_score(y_test_encoded, model_predictions))

    # Calculate macro precision for all three risk classes
    print("Precision:",
          precision_score(y_test_encoded, model_predictions, average="macro"))

    # Calculate macro recall for all three risk classes
    print("Recall:",
          recall_score(y_test_encoded, model_predictions, average="macro"))

    # Calculate the macro F1 score for all three risk classes
    print("Macro F1 Score:",
          f1_score(y_test_encoded, model_predictions, average="macro"))

    # Display the confusion matrix to show correct and incorrect predictions
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test_encoded, model_predictions))

    # Display a detailed report for each risk class
    print("\nClassification Report:")
    print(classification_report(
        y_test_encoded,
        model_predictions,
        target_names=label_encoder.classes_
    ))

# Step 20: Calculate ROC-AUC Scores and Plot ROC Curves

# Import the required tools for ROC-AUC evaluation
from sklearn.metrics import roc_auc_score, RocCurveDisplay
from sklearn.preprocessing import label_binarize

# Convert actual risk classes into binary format for multiclass ROC evaluation
y_test_binary = label_binarize(
    y_test_encoded,
    classes=np.arange(len(label_encoder.classes_))
)

# Get probability predictions from the KNN model
knn_probabilities = knn_model.predict_proba(X_test_processed)

# Calculate the macro ROC-AUC score for KNN using One-vs-Rest
knn_roc_auc = roc_auc_score(
    y_test_encoded,
    knn_probabilities,
    multi_class='ovr',
    average='macro'
)

# Calculate the macro ROC-AUC score for the best ANN model
ann_roc_auc = roc_auc_score(
    y_test_encoded,
    ann_probabilities,
    multi_class='ovr',
    average='macro'
)

# Display the ROC-AUC scores of both models
print("\nROC-AUC SCORES")
print("KNN ROC-AUC:", knn_roc_auc)
print("Best ANN ROC-AUC:", ann_roc_auc)

# Create a figure to display all ROC curves together
plt.figure(figsize=(10, 7))

# Plot one ROC curve for each risk class using KNN probabilities
for i, class_name in enumerate(label_encoder.classes_):
    RocCurveDisplay.from_predictions(
        y_test_binary[:, i],
        knn_probabilities[:, i],
        name=f"KNN - {class_name}",
        ax=plt.gca()
    )

# Plot one ROC curve for each risk class using ANN probabilities
for i, class_name in enumerate(label_encoder.classes_):
    RocCurveDisplay.from_predictions(
        y_test_binary[:, i],
        ann_probabilities[:, i],
        name=f"ANN - {class_name}",
        ax=plt.gca()
    )

# Add a title to the ROC curve graph
plt.title("ROC Curves: KNN vs Best ANN")

# Display the graph legend
plt.legend()

# Adjust the graph layout to prevent overlapping elements
plt.tight_layout()

# Display the ROC curve graph
plt.show()

# Step 21: Visualize Confusion Matrices

# Import Seaborn for drawing confusion matrix heatmaps
import seaborn as sns

# Calculate the confusion matrix for KNN
knn_cm = confusion_matrix(
    y_test_encoded,
    knn_predictions_encoded
)

# Calculate the confusion matrix for ANN
ann_cm = confusion_matrix(
    y_test_encoded,
    ann_predictions
)

# Display KNN confusion matrix
plt.figure(figsize=(6, 4))

sns.heatmap(
    knn_cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted Risk Level")
plt.ylabel("Actual Risk Level")
plt.show()


# Display ANN confusion matrix
plt.figure(figsize=(6, 4))

sns.heatmap(
    ann_cm,
    annot=True,
    fmt='d',
    cmap='Greens',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("Best ANN Confusion Matrix")
plt.xlabel("Predicted Risk Level")
plt.ylabel("Actual Risk Level")
plt.show()

# Step 22: Save the Best ANN Model and Preprocessing Objects

# Import Joblib to save and load machine learning objects
import joblib

# Save the selected ANN model in Keras format
best_model.save("best_library_risk_model.keras")

# Save the preprocessor used to scale and encode input features
joblib.dump(preprocessor, "library_preprocessor.pkl")

# Save the label encoder used to convert risk classes into numbers
joblib.dump(label_encoder, "library_label_encoder.pkl")

# Display a message to confirm that all objects were saved
print("\nBest ANN model and preprocessing objects saved successfully!")

# Display the name of the saved ANN model file
print("Saved Model: best_library_risk_model.keras")

# Display the name of the saved preprocessor file
print("Saved Preprocessor: library_preprocessor.pkl")

# Display the name of the saved label encoder file
print("Saved Label Encoder: library_label_encoder.pkl")

# Step 23: Load the Saved ANN Model and Preprocessing Objects

# Import load_model to load the previously saved ANN model
from tensorflow.keras.models import load_model

# Import Joblib to load the saved preprocessing objects
import joblib

# Load the trained ANN model from the saved file
loaded_model = load_model("best_library_risk_model.keras")

# Load the saved data preprocessor
loaded_preprocessor = joblib.load("library_preprocessor.pkl")

# Load the saved label encoder
loaded_label_encoder = joblib.load("library_label_encoder.pkl")

# Display a message to confirm successful loading
print("\nSaved ANN model and preprocessing objects loaded successfully!")


# Step 24: Predict Risk Level for a New Navigation Record

# Create a new navigation record using the same features as the training dataset
new_record = pd.DataFrame([{
    "Layout_ID": "L1",
    "Destination_Rack": "S3",
    "Distance": 8,
    "Crowd_Density": 60,
    "Crowd_Level": "Medium",
    "Floor_Condition": "Dry"
}])

# Display the new navigation record
print("\nNew Navigation Record:")
print(new_record)

# Apply the saved preprocessor to prepare the new input
new_record_processed = loaded_preprocessor.transform(new_record)

# Convert the processed input into a dense NumPy array if it is sparse
if hasattr(new_record_processed, "toarray"):
    new_record_processed = new_record_processed.toarray()

# Convert the processed input into float32 format for the ANN model
new_record_processed = new_record_processed.astype("float32")

# Use the loaded ANN model to predict the probabilities of all risk classes
new_probabilities = loaded_model.predict(new_record_processed)

# Find the class with the highest predicted probability
predicted_class = np.argmax(new_probabilities, axis=1)

# Convert the numerical prediction back into its original risk name
predicted_risk = loaded_label_encoder.inverse_transform(predicted_class)

# Display the predicted risk level
print("\nPredicted Risk Level:", predicted_risk[0])

# Display the prediction probabilities for all risk classes
print("\nPrediction Probabilities:")

# Display each risk class with its predicted probability
for risk, probability in zip(
    loaded_label_encoder.classes_,
    new_probabilities[0]
):
    print(f"{risk}: {probability:.4f}")
