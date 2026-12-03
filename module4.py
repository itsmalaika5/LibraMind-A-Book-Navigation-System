
# ============================================================
# LIBRARY ROBOT NAVIGATION SYSTEM
# Module 4: Integrated Smart System
# Spatial Risk-Aware Navigation and Visualization
# ============================================================


# ------------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model

import robot
import visualization


# ------------------------------------------------------------
# 2. PROJECT FILE LOCATIONS
# ------------------------------------------------------------

PROJECT_FOLDER = Path(
    r"C:\Users\hp\OneDrive\Desktop\OEL Malaika Arshad AI"
)

MODEL_PATH = PROJECT_FOLDER / "best_library_risk_model.keras"
PREPROCESSOR_PATH = PROJECT_FOLDER / "library_preprocessor.pkl"
ENCODER_PATH = PROJECT_FOLDER / "library_label_encoder.pkl"


# ------------------------------------------------------------
# 3. LOAD ANN SYSTEM
# ------------------------------------------------------------

ann_model = None
preprocessor = None
label_encoder = None


def load_ann_system():

    global ann_model, preprocessor, label_encoder

    if ann_model is None:

        if not MODEL_PATH.exists():
            raise FileNotFoundError("ANN model file was not found.")

        if not PREPROCESSOR_PATH.exists():
            raise FileNotFoundError("Preprocessor file was not found.")

        if not ENCODER_PATH.exists():
            raise FileNotFoundError("Label encoder file was not found.")

        ann_model = load_model(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        label_encoder = joblib.load(ENCODER_PATH)

    return ann_model, preprocessor, label_encoder


# ------------------------------------------------------------
# 4. TEST ANN MODEL LOADING
# ------------------------------------------------------------

def test_ann_loading():

    model, processor, encoder = load_ann_system()

    print("\nANN system loaded successfully!")
    print("Risk Categories:", encoder.classes_)
    print("Input Features:", model.input_shape)


# ------------------------------------------------------------
# 5. CONVERT RISK INTO MOVEMENT COST
# ------------------------------------------------------------

def get_risk_penalty(predicted_risk):

    if predicted_risk == "Low":
        return 0

    elif predicted_risk == "Medium":
        return 3

    elif predicted_risk == "High":
        return 8

    else:
        raise ValueError("Invalid risk category received.")


# ------------------------------------------------------------
# 6. DEFINE THE SPATIAL ENVIRONMENT
# ------------------------------------------------------------

def get_cell_environment(row, column):

    """
    Return simulated environmental conditions for a grid cell.
    """

    # Central crowded area.
    if 2 <= row <= 4 and 2 <= column <= 5:

        return {
            "Crowd_Density": 90,
            "Crowd_Level": "High",
            "Floor_Condition": "Normal"
        }

    # Slippery area in the lower-right part of the library.
    elif 6 <= row <= 8 and 6 <= column <= 8:

        return {
            "Crowd_Density": 90,
            "Crowd_Level": "High",
            "Floor_Condition": "Slippery"
        }

    # Remaining areas have normal conditions.
    else:

        return {
            "Crowd_Density": 20,
            "Crowd_Level": "Low",
            "Floor_Condition": "Normal"
        }


# ------------------------------------------------------------
# 7. PREPARE INPUT RECORDS FOR WALKABLE CELLS
# ------------------------------------------------------------

def prepare_spatial_cell_records(
    original_grid,
    destination,
    rack,
    layout_id
):

    cell_positions = []
    cell_records = []

    goal_row, goal_column = destination

    for row in range(len(original_grid)):

        for column in range(len(original_grid[row])):

            # Ignore blocked cells.
            if original_grid[row][column] == 0:
                continue

            # Calculate Manhattan distance.
            distance = (
                abs(row - goal_row) +
                abs(column - goal_column)
            )

            # Keep distance within the training range.
            distance = max(5, min(distance, 14))

            # Get environmental conditions for this cell.
            environment = get_cell_environment(row, column)

            cell_positions.append((row, column))

            cell_records.append({
                "Layout_ID": layout_id,
                "Destination_Rack": rack,
                "Distance": distance,
                "Crowd_Density": environment["Crowd_Density"],
                "Crowd_Level": environment["Crowd_Level"],
                "Floor_Condition": environment["Floor_Condition"]
            })

    return cell_positions, pd.DataFrame(cell_records)


# ------------------------------------------------------------
# 8. PREDICT RISK FOR ALL CELLS USING ANN
# ------------------------------------------------------------

def predict_all_cell_risks(cell_records):

    model, processor, encoder = load_ann_system()

    # Apply saved preprocessing.
    processed_cells = processor.transform(cell_records)

    # Convert sparse data into a NumPy array if necessary.
    if hasattr(processed_cells, "toarray"):
        processed_cells = processed_cells.toarray()

    processed_cells = processed_cells.astype("float32")

    # Predict all cells together.
    probabilities = model.predict(
        processed_cells,
        verbose=0
    )

    predicted_indices = np.argmax(probabilities, axis=1)

    predicted_risks = encoder.inverse_transform(
        predicted_indices
    )

    return predicted_risks, probabilities


# ------------------------------------------------------------
# 9. CREATE SPATIAL RISK-ADJUSTED GRID
# ------------------------------------------------------------

def create_spatial_risk_grid(
    original_grid,
    destination,
    rack,
    layout_id
):

    cell_positions, cell_records = prepare_spatial_cell_records(
        original_grid,
        destination,
        rack,
        layout_id
    )

    predicted_risks, probabilities = predict_all_cell_risks(
        cell_records
    )

    # Copy the original grid.
    risk_grid = [row.copy() for row in original_grid]

    # Create a grid for displaying predicted risk categories.
    risk_category_grid = [
        ["Blocked" if value == 0 else "" for value in row]
        for row in original_grid
    ]

    # Apply ANN predictions to each walkable cell.
    for position, predicted_risk in zip(
        cell_positions,
        predicted_risks
    ):

        row, column = position

        penalty = get_risk_penalty(predicted_risk)

        risk_grid[row][column] = (
            original_grid[row][column] + penalty
        )

        risk_category_grid[row][column] = predicted_risk

    # Display risk counts.
    print("\n========== SPATIAL RISK COUNTS ==========")

    for risk in ["High", "Low", "Medium"]:

        count = list(predicted_risks).count(risk)

        print(f"{risk}: {count}")

    print("Total Walkable Cells:", len(cell_positions))

    # Verify grid dimensions.
    assert len(original_grid) == len(risk_grid)

    for original_row, risk_row in zip(original_grid, risk_grid):
        assert len(original_row) == len(risk_row)

    # Verify blocked cells remain blocked.
    for row in range(len(original_grid)):

        for column in range(len(original_grid[row])):

            if original_grid[row][column] == 0:
                assert risk_grid[row][column] == 0

    print("Grid dimensions and blocked cells verified successfully!")

    return risk_grid, risk_category_grid


# ------------------------------------------------------------
# 10. DISPLAY THE ANN SPATIAL RISK MAP
# ------------------------------------------------------------

def display_risk_map(risk_category_grid):

    print("\n========== ANN SPATIAL RISK MAP ==========")

    print("L = Low Risk")
    print("M = Medium Risk")
    print("H = High Risk")
    print("# = Blocked Cell")

    for row in risk_category_grid:

        displayed_row = []

        for risk in row:

            if risk == "Blocked":
                displayed_row.append("#")

            elif risk == "Low":
                displayed_row.append("L")

            elif risk == "Medium":
                displayed_row.append("M")

            elif risk == "High":
                displayed_row.append("H")

        print(" ".join(displayed_row))


# ------------------------------------------------------------
# 11. COMPARE NORMAL A* AND RISK-AWARE A*
# ------------------------------------------------------------

def compare_astar_routes():

    original_grid = robot.grid1

    destination = robot.rack_access_points["R2"]

    print("\n========== SPATIAL RISK-AWARE ROUTING ==========")

    print("Layout: Layout 1")
    print("Destination Rack: R2")
    print("Start Position:", robot.robot_start)
    print("Destination Position:", destination)

    # Create the risk-adjusted grid.
    risk_grid, risk_category_grid = create_spatial_risk_grid(
        original_grid=original_grid,
        destination=destination,
        rack="R2",
        layout_id="Layout 1"
    )

    # Display risk map in the terminal.
    display_risk_map(risk_category_grid)

    # --------------------------------------------------------
    # NORMAL A*
    # --------------------------------------------------------

    normal_robot = robot.Robot()

    normal_robot.start = robot.robot_start
    normal_robot.position = robot.robot_start
    normal_robot.goal = destination
    normal_robot.grid = original_grid

    normal_path, normal_cost, normal_nodes = robot.astar(
        normal_robot
    )

    # --------------------------------------------------------
    # RISK-AWARE A*
    # --------------------------------------------------------

    risk_robot = robot.Robot()

    risk_robot.start = robot.robot_start
    risk_robot.position = robot.robot_start
    risk_robot.goal = destination
    risk_robot.grid = risk_grid

    risk_path, risk_cost, risk_nodes = robot.astar(
        risk_robot
    )

    # --------------------------------------------------------
    # DISPLAY NORMAL A* RESULTS
    # --------------------------------------------------------

    print("\n========== NORMAL A* RESULTS ==========")

    print("Path:", normal_path)
    print("Cost:", normal_cost)
    print("Expanded Nodes:", normal_nodes)

    # --------------------------------------------------------
    # DISPLAY RISK-AWARE A* RESULTS
    # --------------------------------------------------------

    print("\n========== RISK-AWARE A* RESULTS ==========")

    print("Path:", risk_path)
    print("Cost:", risk_cost)
    print("Expanded Nodes:", risk_nodes)

    # --------------------------------------------------------
    # COMPARE BOTH ROUTES
    # --------------------------------------------------------

    print("\n========== ROUTE COMPARISON ==========")

    if normal_cost is not None and risk_cost is not None:

        if normal_path == risk_path:
            print("Both algorithms selected the same route.")

        else:
            print("The algorithms selected different routes.")

        print("Normal A* Cost:", normal_cost)
        print("Risk-Aware A* Cost:", risk_cost)

    else:

        print("One or both algorithms could not find a path.")

    # --------------------------------------------------------
    # 12. VISUALIZE NORMAL A* ROUTE
    # --------------------------------------------------------

    if isinstance(normal_path, list):

        visualization.draw_grid(
            grid=original_grid,
            path=normal_path,
            start=robot.robot_start,
            goal=destination,
            risk_category_grid=risk_category_grid,
            title="Normal A* - Shortest Route"
        )

    # --------------------------------------------------------
    # 13. VISUALIZE RISK-AWARE A* ROUTE
    # --------------------------------------------------------

    if isinstance(risk_path, list):

        visualization.draw_grid(
            grid=original_grid,
            path=risk_path,
            start=robot.robot_start,
            goal=destination,
            risk_category_grid=risk_category_grid,
            title="Risk-Aware A* - Safer Route"
        )

    return normal_path, risk_path, risk_grid


# ------------------------------------------------------------
# 14. MAIN TEST SECTION
# ------------------------------------------------------------

if __name__ == "__main__":

    # Test ANN loading.
    test_ann_loading()

    # Compare both algorithms and display their routes.
    compare_astar_routes()
