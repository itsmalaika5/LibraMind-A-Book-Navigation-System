
# ============================================================
# LIBRAMIND
# MODULE 3: NEURAL NETWORKS AND EVALUATION
# ============================================================
#
# This module trains Artificial Neural Network (ANN) models
# to predict library navigation risk levels.
#
# It also compares ANN performance with a K-Nearest Neighbors
# (KNN) classifier and evaluates the trained models.
#
# PART 1: ANN MODEL BUILDING AND TRAINING
# PART 2: MODEL EVALUATION AND PERFORMANCE COMPARISON
# PART 3: MODEL SAVING, LOADING, AND NEW PREDICTIONS
# ============================================================


# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import os

# Pandas is used to load and organize the navigation dataset.
import pandas as pd

# NumPy is used for numerical calculations and finding the
# highest probability prediction from the ANN model.
import numpy as np

# Matplotlib is used to create graphs for model comparison.
import matplotlib.pyplot as plt

# TensorFlow is used to build and train Artificial Neural Networks.
import tensorflow as tf

# Sequential allows us to build a neural network layer by layer.
from tensorflow.keras.models import Sequential, load_model

# Dense creates fully connected neural network layers.
from tensorflow.keras.layers import Dense

# EarlyStopping stops training when validation performance
# stops improving, helping to prevent overfitting.
from tensorflow.keras.callbacks import EarlyStopping

# train_test_split divides the dataset into training and testing data.
from sklearn.model_selection import train_test_split

# StandardScaler scales numerical values.
# OneHotEncoder converts categorical values into numerical columns.
# LabelEncoder converts risk names into numerical labels.
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    LabelEncoder,
    label_binarize
)

# ColumnTransformer applies different preprocessing methods
# to numerical and categorical features.
from sklearn.compose import ColumnTransformer

# KNeighborsClassifier is used as a comparison model.
from sklearn.neighbors import KNeighborsClassifier

# These metrics measure the performance of classification models.
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay
)

# Joblib saves and loads preprocessing objects.
import joblib

# Seaborn creates heatmaps for confusion matrix visualization.
import seaborn as sns


# ============================================================
# STEP 2: DEFINE FILE PATHS AND GLOBAL VARIABLES
# ============================================================

# Get the folder where this Python file is stored.
# This keeps the dataset and saved model files in the project folder.
PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))

# Define the location of the navigation dataset.
DATASET_PATH = os.path.join(
    PROJECT_FOLDER,
    "navigation_data.csv"
)

# Define the names of the files used to save the trained model
# and preprocessing objects.
MODEL_PATH = os.path.join(
    PROJECT_FOLDER,
    "best_library_risk_model.keras"
)

PREPROCESSOR_PATH = os.path.join(
    PROJECT_FOLDER,
    "library_preprocessor.pkl"
)

LABEL_ENCODER_PATH = os.path.join(
    PROJECT_FOLDER,
    "library_label_encoder.pkl"
)


# These variables store the data and trained objects so that
# different menu options can use the same results.
navigation = None

X = None
y_risk = None

X_train = None
X_test = None

y_risk_train = None
y_risk_test = None

X_train_processed = None
X_test_processed = None

y_train_encoded = None
y_test_encoded = None

preprocessor = None
label_encoder = None

knn_model = None

model1 = None
model2 = None
best_model = None

history1 = None
history2 = None

ann_probabilities = None
ann_predictions = None

knn_predictions = None
knn_predictions_encoded = None

# These variables tell us whether each part has already been completed.
part1_completed = False
part2_completed = False
part3_completed = False


# ============================================================
# PART 1: ANN MODEL BUILDING AND TRAINING
# ============================================================
#
# In this part, we prepare the navigation dataset and train
# two Artificial Neural Network models.
#
# We also train a KNN classifier so that we can compare its
# performance with the ANN models.
#
# The two ANN models have different numbers of hidden layers
# and neurons. Their results help us compare their architectures.
# ============================================================


# ------------------------------------------------------------
# FUNCTION 1: LOAD AND PREPARE THE DATASET
# ------------------------------------------------------------

def load_and_prepare_data():

    global navigation
    global X, y_risk
    global X_train, X_test
    global y_risk_train, y_risk_test
    global X_train_processed, X_test_processed
    global y_train_encoded, y_test_encoded
    global preprocessor, label_encoder

    print("\n========== DATASET LOADING AND PREPARATION ==========")

    # Load the navigation dataset from the project folder.
    navigation = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully!")

    # Select the six input features that describe each navigation record.
    X = navigation[[
        "Layout_ID",
        "Destination_Rack",
        "Distance",
        "Crowd_Density",
        "Crowd_Level",
        "Floor_Condition"
    ]]

    # Risk_Level is the target column that the models must predict.
    y_risk = navigation["Risk_Level"]

    # Split the dataset into 80% training data and 20% testing data.
    # Training data teaches the models, while testing data checks
    # how well the models perform on unseen records.
    X_train, X_test, y_risk_train, y_risk_test = train_test_split(
        X,
        y_risk,
        test_size=0.2,
        random_state=42
    )

    # These are the numerical features that need scaling.
    numerical_features = [
        "Distance",
        "Crowd_Density"
    ]

    # These are the categorical features that need encoding.
    categorical_features = [
        "Layout_ID",
        "Destination_Rack",
        "Crowd_Level",
        "Floor_Condition"
    ]

    # ColumnTransformer applies StandardScaler to numerical features
    # and OneHotEncoder to categorical features.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
        ]
    )

    # Fit the preprocessor using training data and transform it.
    # Fitting on training data prevents information from the test
    # dataset from influencing the preprocessing process.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the already fitted preprocessor to testing data.
    X_test_processed = preprocessor.transform(X_test)

    # OneHotEncoder may produce sparse data.
    # Convert sparse data into normal NumPy arrays if required.
    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()

    if hasattr(X_test_processed, "toarray"):
        X_test_processed = X_test_processed.toarray()

    # Convert the processed feature values into float32 format.
    # TensorFlow works efficiently with this numerical data type.
    X_train_processed = X_train_processed.astype("float32")
    X_test_processed = X_test_processed.astype("float32")

    # LabelEncoder converts risk names such as High, Low, and Medium
    # into numerical values that the ANN can learn.
    label_encoder = LabelEncoder()

    # Learn the risk classes and convert training labels into numbers.
    y_train_encoded = label_encoder.fit_transform(y_risk_train)

    # Convert testing labels using the same fitted label encoder.
    y_test_encoded = label_encoder.transform(y_risk_test)

    # Display the risk classes and shapes of the processed data.
    print("\nRisk Classes:", label_encoder.classes_)

    print("Training Data Shape:", X_train_processed.shape)
    print("Testing Data Shape:", X_test_processed.shape)

    print("Training Labels Shape:", y_train_encoded.shape)
    print("Testing Labels Shape:", y_test_encoded.shape)


# ------------------------------------------------------------
# FUNCTION 2: TRAIN THE KNN CLASSIFIER
# ------------------------------------------------------------

def train_knn_model():

    global knn_model, knn_predictions

    print("\n========== KNN CLASSIFIER TRAINING ==========")

    # Create a KNN classifier using three nearest neighbors.
    # Euclidean distance measures the distance between data points.
    knn_model = KNeighborsClassifier(
        n_neighbors=3,
        metric="euclidean"
    )

    # Train KNN using the processed training features and original
    # risk labels.
    knn_model.fit(X_train_processed, y_risk_train)

    # Predict the risk levels of the testing records.
    knn_predictions = knn_model.predict(X_test_processed)

    # Calculate the percentage of correct KNN predictions.
    print(
        "KNN Model Accuracy:",
        accuracy_score(y_risk_test, knn_predictions)
    )


# ------------------------------------------------------------
# FUNCTION 3: BUILD AND TRAIN ANN MODEL 1
# ------------------------------------------------------------

def train_ann_model1():

    global model1, history1

    print("\n========== ANN MODEL 1 ==========")

    # Create a Sequential model.
    # Sequential allows us to add neural network layers in order.
    model1 = Sequential([
        # Input layer receives the processed navigation features.
        tf.keras.Input(
            shape=(X_train_processed.shape[1],)
        ),

        # First hidden layer has 16 neurons.
        # ReLU activation helps the network learn non-linear patterns.
        Dense(16, activation="relu"),

        # Second hidden layer has 8 neurons.
        # It learns additional patterns from the previous layer.
        Dense(8, activation="relu"),

        # Output layer has three neurons because there are three
        # possible risk classes: High, Low, and Medium.
        # Softmax converts the outputs into class probabilities.
        Dense(3, activation="softmax")
    ])

    # Compile the model by selecting its learning settings.
    model1.compile(
        # Adam adjusts the model weights during training.
        optimizer="adam",

        # Sparse categorical crossentropy is used because the target
        # classes have already been converted into integer labels.
        loss="sparse_categorical_crossentropy",

        # Accuracy shows how many predictions are correct.
        metrics=["accuracy"]
    )

    # Display the structure and number of parameters in Model 1.
    print("\nANN Model 1 Summary:")
    model1.summary()

    # EarlyStopping monitors validation loss during training.
    early_stop = EarlyStopping(
        monitor="val_loss",

        # Stop training if validation loss does not improve
        # for five consecutive epochs.
        patience=5,

        # Restore the model weights from the best validation result.
        restore_best_weights=True
    )

    # Train Model 1 using the training features and encoded labels.
    history1 = model1.fit(
        X_train_processed,
        y_train_encoded,

        # An epoch means one complete pass through training data.
        epochs=40,

        # Use 20% of the training data to monitor validation performance.
        validation_split=0.2,

        # Apply early stopping to avoid unnecessary training.
        callbacks=[early_stop],

        # Display training progress after each epoch.
        verbose=1
    )


# ------------------------------------------------------------
# FUNCTION 4: BUILD AND TRAIN ANN MODEL 2
# ------------------------------------------------------------

def train_ann_model2():

    global model2, history2

    print("\n========== ANN MODEL 2 ==========")

    # Create a second ANN with a deeper architecture.
    # This model contains three hidden layers instead of two.
    model2 = Sequential([
        # Define the number of input features.
        tf.keras.Input(
            shape=(X_train_processed.shape[1],)
        ),

        # First hidden layer contains 32 neurons.
        Dense(32, activation="relu"),

        # Second hidden layer contains 16 neurons.
        Dense(16, activation="relu"),

        # Third hidden layer contains 8 neurons.
        Dense(8, activation="relu"),

        # Output layer predicts probabilities for three risk classes.
        Dense(3, activation="softmax")
    ])

    # Compile Model 2 using the same learning settings as Model 1.
    # This makes it easier to compare the two ANN architectures.
    model2.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # Display the structure and number of parameters in Model 2.
    print("\nANN Model 2 Summary:")
    model2.summary()

    # Train Model 2 using the same training data and validation split.
    # Early stopping monitors validation loss and restores the
    # weights from the best training point.
    history2 = model2.fit(
        X_train_processed,
        y_train_encoded,
        epochs=40,
        validation_split=0.2,
        callbacks=[
            EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True
            )
        ],
        verbose=1
    )


# ------------------------------------------------------------
# FUNCTION 5: COMPARE ANN TRAINING ACCURACY
# ------------------------------------------------------------

def compare_training_accuracy():

    # Create a figure for comparing training and validation accuracy.
    plt.figure(figsize=(9, 5))

    # Plot Model 1 training accuracy across epochs.
    plt.plot(
        history1.history["accuracy"],
        label="Model 1 Training"
    )

    # Plot Model 1 validation accuracy across epochs.
    plt.plot(
        history1.history["val_accuracy"],
        label="Model 1 Validation"
    )

    # Plot Model 2 training accuracy across epochs.
    plt.plot(
        history2.history["accuracy"],
        label="Model 2 Training"
    )

    # Plot Model 2 validation accuracy across epochs.
    plt.plot(
        history2.history["val_accuracy"],
        label="Model 2 Validation"
    )

    # Add graph labels and a title.
    plt.title("ANN Models Accuracy Comparison")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")

    # Display the legend and grid to make the graph easier to read.
    plt.legend()
    plt.grid(True)

    # Display the accuracy comparison graph.
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# FUNCTION 6: COMPARE ANN TRAINING LOSS
# ------------------------------------------------------------

def compare_training_loss():

    # Create a figure for comparing the loss of both ANN models.
    plt.figure(figsize=(9, 5))

    # Plot Model 1 training loss.
    plt.plot(
        history1.history["loss"],
        label="Model 1 Training"
    )

    # Plot Model 1 validation loss.
    plt.plot(
        history1.history["val_loss"],
        label="Model 1 Validation"
    )

    # Plot Model 2 training loss.
    plt.plot(
        history2.history["loss"],
        label="Model 2 Training"
    )

    # Plot Model 2 validation loss.
    plt.plot(
        history2.history["val_loss"],
        label="Model 2 Validation"
    )

    # Add graph labels and a title.
    plt.title("ANN Models Loss Comparison")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")

    # Display the legend and grid.
    plt.legend()
    plt.grid(True)

    # Display the loss comparison graph.
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# FUNCTION 7: COMPARE ANN ARCHITECTURES
# ------------------------------------------------------------

def compare_ann_architectures():

    # Create a DataFrame to compare the structure and results
    # of the two ANN models.
    model_comparison = pd.DataFrame({

        # Names of the two ANN models.
        "Model": ["ANN Model 1", "ANN Model 2"],

        # Number of hidden layers in each model.
        "Hidden Layers": [2, 3],

        # Number of neurons in each hidden layer.
        "Neurons": ["16, 8", "32, 16, 8"],

        # Total trainable and non-trainable parameters in each model.
        "Parameters": [
            model1.count_params(),
            model2.count_params()
        ],

        # Highest training accuracy achieved by each model.
        "Training Accuracy": [
            max(history1.history["accuracy"]),
            max(history2.history["accuracy"])
        ],

        # Highest validation accuracy achieved by each model.
        "Validation Accuracy": [
            max(history1.history["val_accuracy"]),
            max(history2.history["val_accuracy"])
        ],

        # Lowest validation loss achieved by each model.
        "Validation Loss": [
            min(history1.history["val_loss"]),
            min(history2.history["val_loss"])
        ]
    })

    # Display the architecture comparison in table form.
    print("\nANN ARCHITECTURE COMPARISON")
    print(model_comparison.to_string(index=False))


# ------------------------------------------------------------
# FUNCTION 8: SELECT THE BEST ANN MODEL
# ------------------------------------------------------------

def select_best_ann_model():

    global best_model

    # Start by selecting Model 1 as the initial best model.
    best_model = model1

    # Compare the highest validation accuracy of both models.
    if (
        max(history2.history["val_accuracy"])
        >
        max(history1.history["val_accuracy"])
    ):

        # Select Model 2 if it has higher validation accuracy.
        best_model = model2

    elif (
        max(history2.history["val_accuracy"])
        ==
        max(history1.history["val_accuracy"])
        and
        min(history2.history["val_loss"])
        <
        min(history1.history["val_loss"])
    ):

        # If both models have equal validation accuracy,
        # select the model with lower validation loss.
        best_model = model2

    # Display the selected model.
    if best_model is model2:
        print("\nBest ANN Model Selected: Model 2")
    else:
        print("\nBest ANN Model Selected: Model 1")


# ------------------------------------------------------------
# FUNCTION 9: RUN COMPLETE PART 1
# ------------------------------------------------------------

def run_part1():

    global part1_completed
    global part2_completed
    global part3_completed

    print("\n")
    print("=" * 60)
    print("PART 1: ANN MODEL BUILDING AND TRAINING")
    print("=" * 60)

    print(
        "\nThis part prepares the dataset, trains a KNN classifier, "
        "builds two ANN models, and compares their training results."
    )

    # Check whether the dataset exists before loading it.
    if not os.path.exists(DATASET_PATH):
        print("\nError: navigation_data.csv was not found.")
        print("Please check that the dataset is in the project folder.")
        return

    # Prepare the dataset and transform its features.
    load_and_prepare_data()

    # Train KNN to use it as a comparison model.
    train_knn_model()

    # Build and train the first ANN.
    train_ann_model1()

    # Build and train the second ANN.
    train_ann_model2()

    # Compare the training and validation accuracy of both models.
    compare_training_accuracy()

    # Compare the training and validation loss of both models.
    compare_training_loss()

    # Display a table comparing the two ANN architectures.
    compare_ann_architectures()

    # Select the ANN model based on validation performance.
    select_best_ann_model()

    # Mark Part 1 as completed so other parts can use its results.
    part1_completed = True

    # Reset later completion flags because the models have been retrained.
    part2_completed = False
    part3_completed = False

    print("\nPart 1 completed successfully!")


# ============================================================
# PART 2: MODEL EVALUATION AND PERFORMANCE COMPARISON
# ============================================================
#
# In this part, we evaluate KNN and the selected ANN model
# using the same testing data.
#
# We calculate accuracy, precision, recall, macro F1-score,
# confusion matrices, and ROC-AUC scores.
#
# Graphs are also created to make model performance easier
# to understand and compare.
# ============================================================


# ------------------------------------------------------------
# FUNCTION 10: EVALUATE KNN AND BEST ANN MODEL
# ------------------------------------------------------------

def evaluate_models():

    global ann_probabilities
    global ann_predictions
    global knn_predictions
    global knn_predictions_encoded

    print("\n========== MODEL PERFORMANCE EVALUATION ==========")

    # Get the probability of each risk class predicted by the ANN.
    ann_probabilities = best_model.predict(
        X_test_processed,
        verbose=0
    )

    # Select the class with the highest probability for each record.
    # The result contains numerical class labels.
    ann_predictions = np.argmax(
        ann_probabilities,
        axis=1
    )

    # Predict risk levels using the trained KNN classifier.
    knn_predictions = knn_model.predict(X_test_processed)

    # Convert KNN's text predictions into numerical labels.
    # This allows us to compare KNN and ANN using the same labels.
    knn_predictions_encoded = label_encoder.transform(
        knn_predictions
    )

    # Store the model names and their numerical predictions.
    models = ["KNN", "Best ANN"]

    predictions = [
        knn_predictions_encoded,
        ann_predictions
    ]

    # Evaluate each model using the same testing labels.
    for model_name, model_predictions in zip(models, predictions):

        print("\n", model_name, "Evaluation")

        # Accuracy measures the overall percentage of correct predictions.
        print(
            "Accuracy:",
            accuracy_score(y_test_encoded, model_predictions)
        )

        # Macro precision calculates precision separately for each class
        # and then takes the average, giving each class equal importance.
        print(
            "Precision:",
            precision_score(
                y_test_encoded,
                model_predictions,
                average="macro",
                zero_division=0
            )
        )

        # Macro recall measures how well the model identifies each class.
        print(
            "Recall:",
            recall_score(
                y_test_encoded,
                model_predictions,
                average="macro",
                zero_division=0
            )
        )

        # Macro F1-score is the average F1-score across all classes.
        # It combines precision and recall into one measurement.
        print(
            "Macro F1 Score:",
            f1_score(
                y_test_encoded,
                model_predictions,
                average="macro",
                zero_division=0
            )
        )

        # A confusion matrix shows correct and incorrect predictions
        # for each risk class.
        print("\nConfusion Matrix:")
        print(
            confusion_matrix(
                y_test_encoded,
                model_predictions
            )
        )

        # The classification report provides precision, recall,
        # F1-score, and sample count for each individual risk class.
        print("\nClassification Report:")
        print(
            classification_report(
                y_test_encoded,
                model_predictions,
                target_names=label_encoder.classes_,
                zero_division=0
            )
        )


# ------------------------------------------------------------
# FUNCTION 11: CALCULATE ROC-AUC SCORES AND PLOT ROC CURVES
# ------------------------------------------------------------

def calculate_roc_auc():

    print("\n========== ROC-AUC EVALUATION ==========")

    # Convert actual risk labels into binary format.
    # This is required to calculate a separate ROC curve
    # for each class in a multiclass classification problem.
    y_test_binary = label_binarize(
        y_test_encoded,
        classes=np.arange(len(label_encoder.classes_))
    )

    # Get the probability predictions from the KNN classifier.
    # Each column represents the probability of a particular class.
    knn_probabilities = knn_model.predict_proba(
        X_test_processed
    )

    # Calculate the macro ROC-AUC score for KNN.
    # One-vs-Rest evaluates each class against all other classes.
    knn_roc_auc = roc_auc_score(
        y_test_encoded,
        knn_probabilities,
        multi_class="ovr",
        average="macro"
    )

    # Calculate the macro ROC-AUC score for the best ANN model.
    ann_roc_auc = roc_auc_score(
        y_test_encoded,
        ann_probabilities,
        multi_class="ovr",
        average="macro"
    )

    # Display the ROC-AUC scores of both models.
    print("\nROC-AUC SCORES")
    print("KNN ROC-AUC:", knn_roc_auc)
    print("Best ANN ROC-AUC:", ann_roc_auc)

    # Create one figure to display all ROC curves.
    plt.figure(figsize=(10, 7))

    # Draw one ROC curve for each risk class using KNN probabilities.
    for i, class_name in enumerate(label_encoder.classes_):

        RocCurveDisplay.from_predictions(
            y_test_binary[:, i],
            knn_probabilities[:, i],
            name=f"KNN - {class_name}",
            ax=plt.gca()
        )

    # Draw one ROC curve for each risk class using ANN probabilities.
    for i, class_name in enumerate(label_encoder.classes_):

        RocCurveDisplay.from_predictions(
            y_test_binary[:, i],
            ann_probabilities[:, i],
            name=f"ANN - {class_name}",
            ax=plt.gca()
        )

    # Add a title and legend to identify each model and risk class.
    plt.title("ROC Curves: KNN vs Best ANN")
    plt.legend()

    # Adjust the graph layout and display the ROC curves.
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# FUNCTION 12: VISUALIZE CONFUSION MATRICES
# ------------------------------------------------------------

def visualize_confusion_matrices():

    # Calculate the confusion matrix for KNN.
    knn_cm = confusion_matrix(
        y_test_encoded,
        knn_predictions_encoded
    )

    # Calculate the confusion matrix for the selected ANN.
    ann_cm = confusion_matrix(
        y_test_encoded,
        ann_predictions
    )

    # Create a heatmap to display the KNN confusion matrix.
    plt.figure(figsize=(6, 4))

    sns.heatmap(
        knn_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )

    # The horizontal axis shows predicted classes.
    # The vertical axis shows actual classes.
    plt.title("KNN Confusion Matrix")
    plt.xlabel("Predicted Risk Level")
    plt.ylabel("Actual Risk Level")

    plt.tight_layout()
    plt.show()

    # Create a heatmap to display the ANN confusion matrix.
    plt.figure(figsize=(6, 4))

    sns.heatmap(
        ann_cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )

    # Display the actual and predicted risk classes for ANN.
    plt.title("Best ANN Confusion Matrix")
    plt.xlabel("Predicted Risk Level")
    plt.ylabel("Actual Risk Level")

    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------
# FUNCTION 13: RUN COMPLETE PART 2
# ------------------------------------------------------------

def run_part2():

    global part2_completed

    print("\n")
    print("=" * 60)
    print("PART 2: MODEL EVALUATION AND PERFORMANCE COMPARISON")
    print("=" * 60)

    print(
        "\nThis part evaluates the trained KNN and best ANN models "
        "using classification metrics, ROC-AUC scores, and graphs."
    )

    # Part 2 needs the trained models and processed testing data.
    # If Part 1 has not been completed, run it first.
    if not part1_completed:
        print("\nPart 1 must be completed first.")
        run_part1()

    # Stop if Part 1 could not be completed.
    if not part1_completed:
        print("\nPart 2 cannot continue because Part 1 was not completed.")
        return

    # Calculate and display the classification evaluation metrics.
    evaluate_models()

    # Calculate ROC-AUC scores and display ROC curves.
    calculate_roc_auc()

    # Display confusion matrix heatmaps for both models.
    visualize_confusion_matrices()

    # Mark Part 2 as completed.
    part2_completed = True

    print("\nPart 2 completed successfully!")


# ============================================================
# PART 3: MODEL SAVING, LOADING, AND NEW PREDICTIONS
# ============================================================
#
# In this part, we save the selected ANN model and its
# preprocessing objects so they can be reused later.
#
# We then load the saved files and use them to predict the
# risk level of a new navigation record.
#
# This demonstrates how a trained model can be used after
# its training process has finished.
# ============================================================


# ------------------------------------------------------------
# FUNCTION 14: SAVE THE BEST ANN MODEL AND PREPROCESSING OBJECTS
# ------------------------------------------------------------

def save_model_and_preprocessing():

    print("\n========== SAVING MODEL AND PREPROCESSING OBJECTS ==========")

    # Save the selected ANN model in Keras format.
    # This file stores the trained neural network and its weights.
    best_model.save(MODEL_PATH)

    # Save the preprocessor that scales numerical features
    # and encodes categorical features.
    joblib.dump(
        preprocessor,
        PREPROCESSOR_PATH
    )

    # Save the label encoder that converts between risk names
    # and numerical class labels.
    joblib.dump(
        label_encoder,
        LABEL_ENCODER_PATH
    )

    # Display confirmation and the names of the saved files.
    print("\nBest ANN model and preprocessing objects saved successfully!")

    print("Saved Model:", MODEL_PATH)
    print("Saved Preprocessor:", PREPROCESSOR_PATH)
    print("Saved Label Encoder:", LABEL_ENCODER_PATH)


# ------------------------------------------------------------
# FUNCTION 15: LOAD THE SAVED MODEL AND PREPROCESSING OBJECTS
# ------------------------------------------------------------

def load_saved_objects():

    print("\n========== LOADING SAVED MODEL AND OBJECTS ==========")

    # Check that all three required files exist before loading.
    required_files = [
        MODEL_PATH,
        PREPROCESSOR_PATH,
        LABEL_ENCODER_PATH
    ]

    for file_path in required_files:

        if not os.path.exists(file_path):
            print("\nRequired file not found:", file_path)
            return None, None, None

    # Load the saved ANN model from its Keras file.
    loaded_model = load_model(MODEL_PATH)

    # Load the saved feature preprocessor.
    loaded_preprocessor = joblib.load(PREPROCESSOR_PATH)

    # Load the saved risk label encoder.
    loaded_label_encoder = joblib.load(LABEL_ENCODER_PATH)

    print("\nSaved ANN model and preprocessing objects loaded successfully!")

    return (
        loaded_model,
        loaded_preprocessor,
        loaded_label_encoder
    )


# ------------------------------------------------------------
# FUNCTION 16: PREDICT THE RISK LEVEL OF A NEW RECORD
# ------------------------------------------------------------

def predict_new_navigation_record():

    print("\n========== NEW NAVIGATION RISK PREDICTION ==========")

    # Load the previously saved model and preprocessing objects.
    loaded_model, loaded_preprocessor, loaded_label_encoder = (
        load_saved_objects()
    )

    # Stop if any required saved file is missing.
    if loaded_model is None:
        print("\nPrediction cannot continue because saved files are missing.")
        return

    # Create a new navigation record with the same input features
    # that were used when training the model.
    new_record = pd.DataFrame([{
        "Layout_ID": "L1",
        "Destination_Rack": "S3",
        "Distance": 8,
        "Crowd_Density": 60,
        "Crowd_Level": "Medium",
        "Floor_Condition": "Dry"
    }])

    # Display the new navigation record before making a prediction.
    print("\nNew Navigation Record:")
    print(new_record)

    # Apply the saved preprocessor to the new record.
    # The same scaling and encoding methods used during training
    # must also be used for new data.
    new_record_processed = loaded_preprocessor.transform(
        new_record
    )

    # Convert sparse output into a normal NumPy array if necessary.
    if hasattr(new_record_processed, "toarray"):
        new_record_processed = new_record_processed.toarray()

    # Convert the processed input into float32 format for TensorFlow.
    new_record_processed = new_record_processed.astype("float32")

    # Predict the probabilities of all three risk classes.
    new_probabilities = loaded_model.predict(
        new_record_processed,
        verbose=0
    )

    # Find the index of the class with the highest probability.
    predicted_class = np.argmax(
        new_probabilities,
        axis=1
    )

    # Convert the numerical prediction back into its original
    # risk name, such as High, Low, or Medium.
    predicted_risk = loaded_label_encoder.inverse_transform(
        predicted_class
    )

    # Display the final predicted risk level.
    print("\nPredicted Risk Level:", predicted_risk[0])

    # Display the probability assigned to each risk class.
    print("\nPrediction Probabilities:")

    for risk, probability in zip(
        loaded_label_encoder.classes_,
        new_probabilities[0]
    ):

        # Format each probability to four decimal places.
        print(f"{risk}: {probability:.4f}")


# ------------------------------------------------------------
# FUNCTION 17: RUN COMPLETE PART 3
# ------------------------------------------------------------

def run_part3():

    global part3_completed

    print("\n")
    print("=" * 60)
    print("PART 3: MODEL SAVING, LOADING, AND NEW PREDICTIONS")
    print("=" * 60)

    print(
        "\nThis part saves the trained ANN and preprocessing objects, "
        "loads them again, and predicts the risk level of a new record."
    )

    # Saving requires a trained ANN model and fitted preprocessing objects.
    # If Part 1 has not been completed, run it first.
    if not part1_completed:
        print("\nPart 1 must be completed first.")
        run_part1()

    # Stop if Part 1 could not be completed.
    if not part1_completed:
        print("\nPart 3 cannot continue because Part 1 was not completed.")
        return

    # Save the selected ANN model and its preprocessing objects.
    save_model_and_preprocessing()

    # Load the saved files and make a new navigation risk prediction.
    predict_new_navigation_record()

    # Mark Part 3 as completed.
    part3_completed = True

    print("\nPart 3 completed successfully!")


# ============================================================
# MODULE 3 MENU
# ============================================================
#
# This menu allows the user to run each part separately.
# The Back to Main Menu option returns control to main.py.
# ============================================================

def module3_menu():

    while True:

        print("\n")
        print("=" * 55)
        print("       MODULE 3: NEURAL NETWORKS AND EVALUATION")
        print("=" * 55)

        print("\n1. Part 1 - ANN Model Building and Training")
        print("2. Part 2 - Model Evaluation and Comparison")
        print("3. Part 3 - Model Saving, Loading, and Prediction")
        print("4. Back to Main Menu")

        # Ask the user to select a part of Module 3.
        choice = input("\nEnter your choice (1-4): ").strip()

        if choice == "1":

            # Run dataset preparation and ANN model training.
            run_part1()

        elif choice == "2":

            # Evaluate KNN and the selected ANN model.
            run_part2()

        elif choice == "3":

            # Save, load, and use the selected ANN model.
            run_part3()

        elif choice == "4":

            # Return to the main project menu.
            print("\nReturning to Main Menu...")
            break

        else:

            # Display a message if the user enters an invalid option.
            print("\nInvalid choice! Please enter a number from 1 to 4.")


# ============================================================
# MAIN GUARD
# ============================================================
#
# This condition runs the Module 3 menu only when this file
# is executed directly.
#
# When main.py imports this module, the menu will not start
# automatically. This allows all four modules to work together.
# ============================================================

if __name__ == "__main__":
    module3_menu()
