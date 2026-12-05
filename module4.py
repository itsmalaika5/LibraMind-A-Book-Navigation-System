
# ============================================================
# AI OEL - MODULE 4
# INTEGRATED SMART LIBRARY ROBOT NAVIGATION SYSTEM
#
# Part 1: Spatial Risk-Aware Routing
# Part 2: Automatic Multi-Target Planning
# Part 3: Experimental Comparison
#
# This module connects the trained ANN model with the robot's
# A* search algorithm to find routes that consider movement
# costs and predicted environmental risks.
# ============================================================


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

from pathlib import Path
from itertools import permutations
from contextlib import redirect_stdout
from io import StringIO
from time import perf_counter

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

import robot
import visualization


# ============================================================
# 2. PROJECT FILE LOCATIONS
# ============================================================

# Path stores the locations of the saved ANN files and
# experimental results inside the main project folder.

PROJECT_FOLDER = Path(
    r"C:\Users\hp\OneDrive\Desktop\OEL Malaika Arshad AI"
)

MODEL_PATH = PROJECT_FOLDER / "best_library_risk_model.keras"
PREPROCESSOR_PATH = PROJECT_FOLDER / "library_preprocessor.pkl"
ENCODER_PATH = PROJECT_FOLDER / "library_label_encoder.pkl"

EXPERIMENT_RESULTS_PATH = (
    PROJECT_FOLDER / "experimental_results.csv"
)

EXPERIMENT_GRAPH_PATH = (
    PROJECT_FOLDER / "experimental_comparison.png"
)


# ============================================================
# 3. LOAD THE SAVED ANN SYSTEM
# ============================================================

# These variables store the loaded objects.
# They are initially None because the files should only be
# loaded when the ANN system is first needed.

ann_model = None
preprocessor = None
label_encoder = None


def load_ann_system():
    """
    Load the trained ANN model, preprocessing object and
    label encoder.

    The objects are loaded only once. Later function calls
    reuse the already loaded objects to save time.
    """

    global ann_model, preprocessor, label_encoder

    # Load the files only if the model has not been loaded.
    if ann_model is None:

        # Check that all three required files are available.
        required_files = [
            MODEL_PATH,
            PREPROCESSOR_PATH,
            ENCODER_PATH
        ]

        for file_path in required_files:

            if not file_path.exists():

                raise FileNotFoundError(
                    f"Required ANN file was not found: {file_path}"
                )

        # Load into temporary variables first.
        # This prevents partially loaded global objects.
        loaded_model = load_model(MODEL_PATH)

        loaded_preprocessor = joblib.load(
            PREPROCESSOR_PATH
        )

        loaded_encoder = joblib.load(
            ENCODER_PATH
        )

        # Store all loaded objects after successful loading.
        ann_model = loaded_model
        preprocessor = loaded_preprocessor
        label_encoder = loaded_encoder

    return ann_model, preprocessor, label_encoder


def test_ann_loading():
    """
    Check that the saved ANN system loads correctly.
    Display the model's input shape and risk categories.
    """

    model, processor, encoder = load_ann_system()

    print("\n========== ANN SYSTEM STATUS ==========")

    print("ANN system loaded successfully!")
    print("Risk Categories:", encoder.classes_)
    print("Input Features:", model.input_shape)


# ============================================================
# 4. GRID AND POSITION VALIDATION
# ============================================================

def validate_grid(grid):
    """
    Check whether a grid is suitable for the robot's
    navigation algorithms.

    The robot module uses a 10 x 10 grid, so this function
    checks the dimensions and movement costs before routing.
    """

    if not isinstance(grid, list):

        raise TypeError(
            "The library grid must be a list of rows."
        )

    if len(grid) != 10:

        raise ValueError(
            "The library grid must contain exactly 10 rows."
        )

    for row in grid:

        if not isinstance(row, list) or len(row) != 10:

            raise ValueError(
                "Every library grid row must contain 10 cells."
            )

        for cell in row:

            if not isinstance(cell, (int, float, np.number)):

                raise TypeError(
                    "Grid cells must contain numeric movement costs."
                )

            if cell < 0:

                raise ValueError(
                    "Movement costs cannot be negative."
                )


def validate_position(position, grid, position_name):
    """
    Check that a position is inside the grid and is not blocked.

    position_name is used to create a clear error message
    for the starting position or destination position.
    """

    if (
        not isinstance(position, (tuple, list))
        or len(position) != 2
    ):

        raise ValueError(
            f"{position_name} must contain a row and column."
        )

    row, column = position

    # Check that row and column are integer coordinates.
    if (
        not isinstance(row, (int, np.integer))
        or not isinstance(column, (int, np.integer))
    ):

        raise ValueError(
            f"{position_name} must use integer coordinates."
        )

    # Check the grid boundaries.
    if not (
        0 <= row < len(grid)
        and 0 <= column < len(grid[0])
    ):

        raise ValueError(
            f"{position_name} {position} is outside the grid."
        )

    # A value of zero represents a blocked cell.
    if grid[row][column] == 0:

        raise ValueError(
            f"{position_name} {position} is blocked."
        )


# ============================================================
# 5. RISK PENALTIES
# ============================================================

def get_risk_penalty(risk_category):
    """
    Convert the ANN's predicted risk category into a
    movement-cost penalty.

    Low risk receives no extra cost.
    Medium risk receives a penalty of 3.
    High risk receives a penalty of 8.

    These penalties encourage A* to prefer safer cells.
    """

    penalties = {
        "Low": 0,
        "Medium": 3,
        "High": 8
    }

    if risk_category not in penalties:

        raise ValueError(
            f"Unknown risk category: {risk_category}"
        )

    return penalties[risk_category]


# ============================================================
# 6. SIMULATED LIBRARY ENVIRONMENT
# ============================================================

def get_cell_environment(row, column):
    """
    Return the simulated environmental conditions of a cell.

    Each cell receives:
    - Crowd density
    - Crowd level
    - Floor condition

    These values are used as input features for the ANN.
    """

    # The middle section represents a crowded library area.
    if 2 <= row <= 4 and 2 <= column <= 5:

        return 90, "High", "Normal"

    # The lower-right section represents a crowded and
    # slippery area.
    elif 6 <= row <= 8 and 6 <= column <= 8:

        return 90, "High", "Slippery"

    # All remaining walkable cells represent normal conditions.
    else:

        return 20, "Low", "Normal"


# ============================================================
# 7. PREPARE SPATIAL CELL RECORDS
# ============================================================

def prepare_spatial_cell_records(
    original_grid,
    destination,
    rack,
    layout_id
):
    """
    Prepare the six input features required by the trained ANN
    for every walkable cell in the library.

    Blocked cells are ignored because the robot cannot travel
    through them.
    """

    validate_grid(original_grid)

    validate_position(
        destination,
        original_grid,
        "Destination"
    )

    records = []

    for row in range(len(original_grid)):

        for column in range(len(original_grid[row])):

            # A blocked cell does not need a risk prediction.
            if original_grid[row][column] == 0:
                continue

            # Manhattan distance estimates how far the cell
            # is from the selected rack.
            distance = (
                abs(row - destination[0])
                + abs(column - destination[1])
            )

            # Keep the distance within the range used in training.
            distance = max(5, min(14, distance))

            # Get the simulated environmental information.
            (
                crowd_density,
                crowd_level,
                floor_condition
            ) = get_cell_environment(row, column)

            # Use the same feature names and order expected
            # by the Module 3 preprocessing object.
            records.append({

                "Layout_ID": layout_id,
                "Destination_Rack": rack,
                "Distance": distance,
                "Crowd_Density": crowd_density,
                "Crowd_Level": crowd_level,
                "Floor_Condition": floor_condition

            })

    if not records:

        raise ValueError(
            "No walkable cells were found in the library grid."
        )

    return pd.DataFrame(records)


# ============================================================
# 8. PREDICT RISK FOR ALL WALKABLE CELLS
# ============================================================

def predict_all_cell_risks(cell_records):
    """
    Use the saved preprocessing object and ANN model to
    predict the risk category of every walkable cell.

    The function returns:
    - Predicted risk categories
    - Prediction probabilities
    """

    model, processor, encoder = load_ann_system()

    # Convert the input records into the same format used
    # during ANN training.
    processed_data = processor.transform(cell_records)

    # Some preprocessing objects return sparse matrices.
    # Convert them into normal arrays for Keras.
    if hasattr(processed_data, "toarray"):

        processed_data = processed_data.toarray()

    processed_data = np.asarray(
        processed_data,
        dtype=np.float32
    )

    # Generate class probabilities for all cells.
    probabilities = model.predict(
        processed_data,
        verbose=0
    )

    # Check that the ANN returned one prediction per record.
    if len(probabilities) != len(cell_records):

        raise ValueError(
            "The number of ANN predictions does not match "
            "the number of input records."
        )

    # Select the class with the highest predicted probability.
    predicted_indices = np.argmax(
        probabilities,
        axis=1
    )

    # Convert numeric class indices back into risk labels.
    predicted_categories = encoder.inverse_transform(
        predicted_indices
    )

    return predicted_categories, probabilities


# ============================================================
# 9. CREATE SPATIAL RISK GRID
# ============================================================

def create_spatial_risk_grid(
    original_grid,
    destination,
    rack,
    layout_id
):
    """
    Create a new grid using the ANN's predicted risk categories.

    The original grid stores movement costs.
    The risk grid stores movement costs plus risk penalties.

    A* uses the new risk grid to search for a safer route.
    """

    validate_grid(original_grid)

    # Make a copy so the original layout is not changed.
    risk_grid = [
        row.copy() for row in original_grid
    ]

    # This second grid stores readable risk labels for
    # visualization and experimental analysis.
    risk_category_grid = [
        ["#" if cell == 0 else "" for cell in row]
        for row in original_grid
    ]

    # Prepare ANN input records for all walkable cells.
    cell_records = prepare_spatial_cell_records(
        original_grid,
        destination,
        rack,
        layout_id
    )

    # Predict the risk category of every walkable cell.
    predicted_categories, probabilities = (
        predict_all_cell_risks(cell_records)
    )

    category_counts = {
        "High": 0,
        "Low": 0,
        "Medium": 0
    }

    record_index = 0

    # Place each prediction back into its correct grid cell.
    for row in range(len(original_grid)):

        for column in range(len(original_grid[row])):

            # Keep blocked cells unchanged.
            if original_grid[row][column] == 0:
                continue

            risk_category = predicted_categories[
                record_index
            ]

            # Convert the predicted category into a cost.
            penalty = get_risk_penalty(
                risk_category
            )

            # Add the risk penalty to the original movement cost.
            # This makes A* prefer cells with lower predicted risk.
            risk_grid[row][column] = (
                original_grid[row][column] + penalty
            )

            risk_category_grid[row][column] = (
                risk_category
            )

            category_counts[risk_category] += 1

            record_index += 1

    # Make sure every ANN prediction was placed in the grid.
    if record_index != len(predicted_categories):

        raise ValueError(
            "Not all ANN predictions were placed in the risk grid."
        )

    # Verify that the new grid has the same dimensions and
    # blocked cells as the original library layout.
    for row in range(len(original_grid)):

        for column in range(len(original_grid[row])):

            if original_grid[row][column] == 0:

                if risk_grid[row][column] != 0:

                    raise ValueError(
                        "A blocked cell was changed in the risk grid."
                    )

    print("\n========== SPATIAL RISK COUNTS ==========")

    print("High:", category_counts["High"])
    print("Low:", category_counts["Low"])
    print("Medium:", category_counts["Medium"])

    print(
        "Total Walkable Cells:",
        len(cell_records)
    )

    print(
        "Grid dimensions and blocked cells verified successfully!"
    )

    return risk_grid, risk_category_grid


# ============================================================
# 10. DISPLAY ANN SPATIAL RISK MAP
# ============================================================

def display_risk_map(risk_category_grid):
    """
    Display the predicted risk category of every grid cell
    using simple letters.
    """

    print("\n========== ANN SPATIAL RISK MAP ==========")

    print("L = Low Risk")
    print("M = Medium Risk")
    print("H = High Risk")
    print("# = Blocked Cell")

    symbols = {
        "Low": "L",
        "Medium": "M",
        "High": "H",
        "#": "#"
    }

    for row in risk_category_grid:

        print(
            " ".join(
                symbols.get(cell, "?")
                for cell in row
            )
        )


# ============================================================
# PART 1: SPATIAL RISK-AWARE ROUTING
# ============================================================

def compare_astar_routes():
    """
    Compare two navigation approaches for the same destination.

    Normal A* uses the original movement costs.
    Risk-aware A* uses movement costs plus ANN risk penalties.

    Both algorithms receive the same starting position and goal.
    """

    print("\n========== SPATIAL RISK-AWARE ROUTING ==========")

    layout_id = "Layout 1"
    original_grid = robot.grid1

    rack = "R2"
    destination = robot.rack_access_points[rack]
    start = robot.robot_start

    validate_grid(original_grid)

    validate_position(
        start,
        original_grid,
        "Starting position"
    )

    validate_position(
        destination,
        original_grid,
        "Destination"
    )

    print("Layout:", layout_id)
    print("Destination Rack:", rack)
    print("Start Position:", start)
    print("Destination Position:", destination)

    # Generate ANN predictions for the selected layout and rack.
    risk_grid, risk_category_grid = (
        create_spatial_risk_grid(
            original_grid,
            destination,
            rack,
            layout_id
        )
    )

    display_risk_map(risk_category_grid)

    # --------------------------------------------------------
    # NORMAL A* SEARCH
    # --------------------------------------------------------

    normal_robot = robot.Robot()

    normal_robot.position = start
    normal_robot.start = start
    normal_robot.goal = destination
    normal_robot.grid = original_grid

    normal_path, normal_cost, normal_nodes = (
        robot.astar(normal_robot)
    )

    # --------------------------------------------------------
    # RISK-AWARE A* SEARCH
    # --------------------------------------------------------

    risk_robot = robot.Robot()

    risk_robot.position = start
    risk_robot.start = start
    risk_robot.goal = destination
    risk_robot.grid = risk_grid

    risk_path, risk_cost, risk_nodes = (
        robot.astar(risk_robot)
    )

    print("\n========== NORMAL A* RESULTS ==========")

    print("Path:", normal_path)
    print("Cost:", normal_cost)
    print("Expanded Nodes:", normal_nodes)

    print("\n========== RISK-AWARE A* RESULTS ==========")

    print("Path:", risk_path)
    print("Cost:", risk_cost)
    print("Expanded Nodes:", risk_nodes)

    print("\n========== ROUTE COMPARISON ==========")

    if normal_path == risk_path:

        print("Both algorithms selected the same route.")

    else:

        print("The algorithms selected different routes.")

    print("Normal A* Cost:", normal_cost)
    print("Risk-Aware A* Cost:", risk_cost)

    # Display the normal route on the original grid.
    if isinstance(normal_path, list):

        visualization.draw_grid(
            original_grid,
            normal_path,
            start,
            destination,
            title="Normal A* Shortest Route"
        )

    # Display the risk-aware route with the ANN risk overlay.
    if isinstance(risk_path, list):

        visualization.draw_grid(
            original_grid,
            risk_path,
            start,
            destination,
            risk_category_grid=risk_category_grid,
            title="ANN Risk-Aware A* Safer Route"
        )

    return normal_path, risk_path, risk_grid


# ============================================================
# PART 2: AUTOMATIC MULTI-TARGET PLANNING
# ============================================================

def prepare_multi_target_risk_grids(
    requested_racks,
    original_grid,
    layout_id
):
    """
    Generate a separate ANN risk grid for every requested rack.

    Destination_Rack is one of the ANN input features.
    Therefore, predictions can differ depending on the
    rack selected as the destination.
    """

    risk_grids = {}
    risk_maps = {}

    for rack in requested_racks:

        print(
            f"\nPreparing risk information for {rack}"
        )

        destination = robot.rack_access_points[rack]

        risk_grid, risk_category_grid = (
            create_spatial_risk_grid(
                original_grid,
                destination,
                rack,
                layout_id
            )
        )

        risk_grids[rack] = risk_grid
        risk_maps[rack] = risk_category_grid

    return risk_grids, risk_maps


def calculate_route_segment(
    start,
    goal,
    risk_grid
):
    """
    Find one route segment using A*.

    This function is used between two consecutive destinations
    during multi-target planning.
    """

    validate_grid(risk_grid)

    validate_position(
        start,
        risk_grid,
        "Segment starting position"
    )

    validate_position(
        goal,
        risk_grid,
        "Segment destination"
    )

    route_robot = robot.Robot()

    route_robot.position = start
    route_robot.start = start
    route_robot.goal = goal
    route_robot.grid = risk_grid

    path, total_cost, expanded_nodes = (
        robot.astar(route_robot)
    )

    if not isinstance(path, list):

        return None, None, expanded_nodes

    # A* includes the starting cell's cost in its total.
    # That cell was already counted in the previous segment,
    # so subtract it to avoid counting it twice.
    segment_cost = (
        total_cost - risk_grid[start[0]][start[1]]
    )

    return path, segment_cost, expanded_nodes


def evaluate_rack_order(
    rack_order,
    risk_grids,
    original_grid
):
    """
    Calculate the complete journey cost for one possible
    rack visiting order.

    The robot starts at its initial position, visits every
    rack in the given order, and finally returns to the
    delivery counter.
    """

    current_position = robot.robot_start

    complete_path = []
    total_cost = 0
    total_expanded_nodes = 0
    segments = []

    # Visit every rack in the selected order.
    for rack in rack_order:

        destination = robot.rack_access_points[rack]

        path, cost, nodes = calculate_route_segment(
            current_position,
            destination,
            risk_grids[rack]
        )

        # Stop evaluating this order if a rack cannot be reached.
        if path is None:

            return (
                rack_order,
                None,
                float("inf"),
                total_expanded_nodes,
                []
            )

        # Add the first segment completely.
        # For later segments, skip the first position because
        # it is already the final position of the previous path.
        if not complete_path:

            complete_path.extend(path)

        else:

            complete_path.extend(path[1:])

        total_cost += cost
        total_expanded_nodes += nodes

        segments.append({

            "Destination": rack,
            "Path": path,
            "Cost": cost,
            "Expanded_Nodes": nodes

        })

        current_position = destination

    # After visiting all racks, return to the delivery counter.
    delivery_counter = robot.delivery_counter

    # Use the last rack's risk grid for the return journey.
    last_rack = rack_order[-1]

    return_path, return_cost, return_nodes = (
        calculate_route_segment(
            current_position,
            delivery_counter,
            risk_grids[last_rack]
        )
    )

    if return_path is None:

        return (
            rack_order,
            None,
            float("inf"),
            total_expanded_nodes,
            []
        )

    # Avoid repeating the last rack's position.
    complete_path.extend(return_path[1:])

    total_cost += return_cost
    total_expanded_nodes += return_nodes

    segments.append({

        "Destination": "Delivery Counter",
        "Path": return_path,
        "Cost": return_cost,
        "Expanded_Nodes": return_nodes

    })

    return (
        rack_order,
        complete_path,
        total_cost,
        total_expanded_nodes,
        segments
    )


def combine_risk_maps(
    original_grid,
    risk_maps
):
    """
    Combine multiple destination-specific risk maps.

    If a cell has different predicted risk categories in
    different maps, keep the highest risk category.

    This combined map is used only for displaying the
    complete multi-target journey.
    """

    combined_map = [

        [
            "#" if cell == 0 else "Low"
            for cell in row
        ]

        for row in original_grid

    ]

    # Assign a numerical priority to each risk category.
    risk_priority = {
        "Low": 1,
        "Medium": 2,
        "High": 3
    }

    for risk_map in risk_maps.values():

        for row in range(len(original_grid)):

            for column in range(
                len(original_grid[row])
            ):

                if original_grid[row][column] == 0:
                    continue

                current_risk = combined_map[row][column]
                new_risk = risk_map[row][column]

                # Keep the higher of the two risk categories.
                if (
                    risk_priority.get(new_risk, 0)
                    >
                    risk_priority.get(current_risk, 0)
                ):

                    combined_map[row][column] = new_risk

    return combined_map


def multi_target_planning(
    requested_racks=None,
    grid=None,
    layout_id="Layout 1"
):
    """
    Find the best visiting order for multiple requested racks.

    All possible rack orders are tested using permutations.
    The order with the lowest total route cost is selected.
    If two orders have the same cost, fewer expanded nodes
    are preferred.
    """

    print("\n============================================")
    print("       AUTOMATIC MULTI-TARGET PLANNING")
    print("============================================")

    # Use default values if the caller does not provide them.
    if requested_racks is None:

        requested_racks = ["R1", "R3", "R5"]

    if grid is None:

        grid = robot.grid1

    validate_grid(grid)

    # Convert to a list so it can be checked and reused safely.
    if not isinstance(requested_racks, (list, tuple)):

        print("Invalid rack request. Provide a list of rack names.")
        return None

    requested_racks = list(requested_racks)

    # At least one rack must be selected.
    if not requested_racks:

        print("Please select at least one rack.")
        return None

    # Check that every rack exists.
    for rack in requested_racks:

        if rack not in robot.rack_access_points:

            print("Invalid rack:", rack)
            return None

    # A rack should not appear more than once.
    if len(requested_racks) != len(set(requested_racks)):

        print("Duplicate racks are not allowed.")
        return None

    # Check the starting position and delivery counter.
    validate_position(
        robot.robot_start,
        grid,
        "Robot starting position"
    )

    validate_position(
        robot.delivery_counter,
        grid,
        "Delivery counter"
    )

    # Check that all requested rack access points are walkable.
    for rack in requested_racks:

        validate_position(
            robot.rack_access_points[rack],
            grid,
            f"{rack} access point"
        )

    print("Library Layout:", layout_id)
    print("Robot Starting Position:", robot.robot_start)
    print("Requested Racks:", requested_racks)
    print("Delivery Counter:", robot.delivery_counter)

    print("\nThe system is preparing ANN risk predictions...")

    # Each rack gets its own risk grid because the destination
    # rack is one of the ANN input features.
    risk_grids, risk_maps = prepare_multi_target_risk_grids(
        requested_racks,
        grid,
        layout_id
    )

    # Generate every possible visiting order.
    all_orders = list(
        permutations(requested_racks)
    )

    print("\n========== TESTING POSSIBLE RACK ORDERS ==========")
    print("Total Possible Orders:", len(all_orders))

    evaluated_orders = []

    # Calculate the complete journey for every possible order.
    for index, order in enumerate(all_orders, start=1):

        result = evaluate_rack_order(
            order,
            risk_grids,
            grid
        )

        rack_order, path, cost, nodes, segments = result

        evaluated_orders.append(result)

        print(
            f"Order {index}: {rack_order} | "
            f"Total Cost: {cost} | "
            f"Expanded Nodes: {nodes}"
        )

    # Ignore orders that could not reach all destinations.
    successful_orders = [

        result for result in evaluated_orders
        if result[1] is not None

    ]

    if not successful_orders:

        print("No complete journey could be found.")
        return None

    # Select the lowest-cost order.
    # Expanded nodes are used as the tie-breaking measure.
    selected = min(
        successful_orders,
        key=lambda result: (result[2], result[3])
    )

    (
        selected_order,
        complete_path,
        total_cost,
        total_nodes,
        segments
    ) = selected

    print("\n============================================")
    print("       SELECTED MULTI-TARGET JOURNEY")
    print("============================================")

    print("Automatic Visiting Order:")

    for index, rack in enumerate(
        selected_order,
        start=1
    ):

        print(f"{index}. {rack}")

    print(
        f"{len(selected_order) + 1}. Delivery Counter"
    )

    print("\n========== INDIVIDUAL ROUTE COSTS ==========")

    for segment in segments:

        print(
            "\nDestination:",
            segment["Destination"]
        )

        print("Path:", segment["Path"])
        print("Route Cost:", segment["Cost"])

        print(
            "Expanded Nodes:",
            segment["Expanded_Nodes"]
        )

    print("\n========== COMPLETE JOURNEY RESULTS ==========")

    print("Complete Path:")
    print(complete_path)

    print("Total Journey Cost:", total_cost)
    print("Total Expanded Nodes:", total_nodes)
    print("Number of Racks Visited:", len(selected_order))
    print("Final Robot Position:", complete_path[-1])

    # Combine the risk maps for a complete journey visualization.
    combined_map = combine_risk_maps(
        grid,
        risk_maps
    )

    visualization.draw_grid(
        grid,
        complete_path,
        robot.robot_start,
        robot.delivery_counter,
        risk_category_grid=combined_map,
        title="Automatic Multi-Target Risk-Aware Journey"
    )

    print("\nAutomatic visiting order selected successfully!")

    return selected_order, complete_path, total_cost


# ============================================================
# PART 3: EXPERIMENTAL COMPARISON
# ============================================================

# The experiment compares normal A* and ANN risk-aware A*
# using the same starting positions and rack destinations.


# Three library layouts used in the experiment.
LAYOUTS = {

    "Layout 1": robot.grid1,
    "Layout 2": robot.grid2,
    "Layout 3": robot.grid3

}


# Ten starting positions used for each layout.
# They have been selected away from blocked cells.
EXPERIMENT_STARTS = [

    (0, 0),
    (0, 1),
    (1, 0),
    (9, 0),
    (1, 1),
    (0, 2),
    (2, 0),
    (8, 0),
    (0, 8),
    (1, 2)

]


# Ten destinations used for each layout.
# R6 is excluded because its access point is blocked in Layout 3.
EXPERIMENT_RACKS = [

    "R1", "R2", "R3", "R4", "R5",
    "R1", "R2", "R3", "R4", "R5"

]


# ============================================================
# 3.1 ACTUAL SIMULATED RISK
# ============================================================

def get_actual_cell_risk(row, column):
    """
    Return the simulated ground-truth risk of a cell.

    The environment rules classify crowded or slippery cells
    as High risk. All other cells are Low risk.

    These rules are used as the reference when evaluating
    the ANN's high-risk predictions.
    """

    density, crowd_level, floor_condition = (
        get_cell_environment(row, column)
    )

    if density >= 70 or floor_condition == "Slippery":

        return "High"

    return "Low"


def calculate_actual_risk_exposure(path):
    """
    Calculate how much actual simulated risk exists along
    a selected route.

    Each High-risk cell adds 8 exposure points.
    The starting cell is skipped because the robot does
    not need to enter it as part of the route.
    """

    exposure = 0
    high_risk_cells = 0

    for row, column in path[1:]:

        actual_risk = get_actual_cell_risk(
            row,
            column
        )

        if actual_risk == "High":

            high_risk_cells += 1
            exposure += 8

    return exposure, high_risk_cells


# ============================================================
# 3.2 MEASURE ANN PREDICTION ERRORS
# ============================================================

def calculate_prediction_metrics(
    original_grid,
    risk_category_grid
):
    """
    Compare ANN predictions with the simulated ground-truth
    risk rules.

    This experiment measures High-risk detection.

    Medium predictions are treated as non-high because the
    simulated environment currently defines only Low and
    High ground-truth categories.
    """

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    for row in range(len(original_grid)):

        for column in range(
            len(original_grid[row])
        ):

            # Only walkable cells are evaluated.
            if original_grid[row][column] == 0:
                continue

            actual_risk = get_actual_cell_risk(
                row,
                column
            )

            predicted_risk = risk_category_grid[
                row
            ][column]

            # Convert the three ANN classes into a binary
            # High / non-high decision for this evaluation.
            actual_high = actual_risk == "High"
            predicted_high = predicted_risk == "High"

            if actual_high and predicted_high:

                true_positive += 1

            elif not actual_high and not predicted_high:

                true_negative += 1

            elif not actual_high and predicted_high:

                false_positive += 1

            elif actual_high and not predicted_high:

                false_negative += 1

    total = (
        true_positive
        + true_negative
        + false_positive
        + false_negative
    )

    accuracy = (

        (true_positive + true_negative) / total * 100
        if total > 0 else 0

    )

    return {

        "Prediction_Accuracy_Percent": accuracy,
        "True_Positive": true_positive,
        "True_Negative": true_negative,
        "False_Positive": false_positive,
        "False_Negative": false_negative

    }


# ============================================================
# 3.3 RUN ONE PAIRED EXPERIMENT
# ============================================================

def run_single_experiment(
    layout_id,
    original_grid,
    start,
    rack,
    run_number
):
    """
    Run one fair comparison between two navigation approaches.

    Both approaches use the same:
    - Library layout
    - Starting position
    - Destination rack

    The function records route performance and ANN prediction
    errors for this experiment.
    """

    validate_grid(original_grid)

    destination = robot.rack_access_points[rack]

    # Confirm that the starting position and destination
    # are valid and walkable before running either algorithm.
    validate_position(
        start,
        original_grid,
        "Experiment starting position"
    )

    validate_position(
        destination,
        original_grid,
        "Experiment destination"
    )

    # --------------------------------------------------------
    # A. PREPARE ANN RISK PREDICTIONS
    # --------------------------------------------------------

    prediction_start_time = perf_counter()

    # Suppress repeated risk-count messages during the 30 runs.
    # The final experiment table will display the results.
    with redirect_stdout(StringIO()):

        risk_grid, risk_category_grid = (
            create_spatial_risk_grid(
                original_grid,
                destination,
                rack,
                layout_id
            )
        )

    # Measure preprocessing and ANN prediction preparation time.
    prediction_time = (
        perf_counter() - prediction_start_time
    ) * 1000

    # --------------------------------------------------------
    # B. CHECK ANN PREDICTION ERRORS
    # --------------------------------------------------------

    prediction_metrics = calculate_prediction_metrics(
        original_grid,
        risk_category_grid
    )

    # --------------------------------------------------------
    # C. RUN NORMAL A*
    # --------------------------------------------------------

    normal_robot = robot.Robot()

    normal_robot.position = start
    normal_robot.start = start
    normal_robot.goal = destination
    normal_robot.grid = original_grid

    normal_start_time = perf_counter()

    with redirect_stdout(StringIO()):

        normal_path, normal_cost, normal_nodes = (
            robot.astar(normal_robot)
        )

    normal_time = (
        perf_counter() - normal_start_time
    ) * 1000

    # --------------------------------------------------------
    # D. RUN ANN RISK-AWARE A*
    # --------------------------------------------------------

    risk_robot = robot.Robot()

    risk_robot.position = start
    risk_robot.start = start
    risk_robot.goal = destination
    risk_robot.grid = risk_grid

    risk_start_time = perf_counter()

    with redirect_stdout(StringIO()):

        risk_path, risk_cost, risk_nodes = (
            robot.astar(risk_robot)
        )

    risk_time = (
        perf_counter() - risk_start_time
    ) * 1000

    # Check whether both algorithms found a valid route.
    if not isinstance(normal_path, list):

        raise RuntimeError(
            f"Normal A* failed in {layout_id}, run {run_number}."
        )

    if not isinstance(risk_path, list):

        raise RuntimeError(
            f"Risk-aware A* failed in {layout_id}, run {run_number}."
        )

    # --------------------------------------------------------
    # E. CALCULATE ACTUAL RISK EXPOSURE
    # --------------------------------------------------------

    # Use the simulated ground-truth rules rather than the
    # ANN predictions. This allows a fair safety comparison.
    normal_exposure, normal_high_cells = (
        calculate_actual_risk_exposure(
            normal_path
        )
    )

    risk_exposure, risk_high_cells = (
        calculate_actual_risk_exposure(
            risk_path
        )
    )

    # --------------------------------------------------------
    # F. STORE RESULTS FOR BOTH NAVIGATION APPROACHES
    # --------------------------------------------------------

    results = [

        {
            "Layout": layout_id,
            "Run": run_number,
            "Rack": rack,
            "Start": str(start),
            "Agent": "Without Predictions",
            "Path_Steps": len(normal_path) - 1,
            "Route_Cost": normal_cost,
            "Actual_Risk_Exposure": normal_exposure,
            "High_Risk_Cells_On_Path": normal_high_cells,
            "Expanded_Nodes": normal_nodes,
            "AStar_Time_ms": normal_time,
            "ANN_Prediction_Time_ms": 0
        },

        {
            "Layout": layout_id,
            "Run": run_number,
            "Rack": rack,
            "Start": str(start),
            "Agent": "With ANN Predictions",
            "Path_Steps": len(risk_path) - 1,
            "Route_Cost": risk_cost,
            "Actual_Risk_Exposure": risk_exposure,
            "High_Risk_Cells_On_Path": risk_high_cells,
            "Expanded_Nodes": risk_nodes,
            "AStar_Time_ms": risk_time,
            "ANN_Prediction_Time_ms": prediction_time
        }

    ]

    return results, prediction_metrics


# ============================================================
# 3.4 RUN ALL EXPERIMENTS
# ============================================================

def run_experimental_analysis():
    """
    Run 10 paired experiments on each of the three layouts.

    This produces:
    - 30 paired experiments
    - 60 total A* route searches
    - A detailed CSV file
    - An average comparison table
    - A comparison graph
    - Prediction error measurements
    """

    print("\n============================================")
    print("       EXPERIMENTAL COMPARISON")
    print("============================================")

    print("Layouts:", len(LAYOUTS))
    print("Runs per layout:", len(EXPERIMENT_STARTS))

    total_runs = (
        len(LAYOUTS) * len(EXPERIMENT_STARTS)
    )

    print("Total paired experiments:", total_runs)

    all_results = []
    all_prediction_metrics = []

    # Test each library layout separately.
    for layout_id, grid in LAYOUTS.items():

        print("\n--------------------------------------------")
        print("Testing:", layout_id)
        print("--------------------------------------------")

        # Use the same ten start/destination combinations
        # for each layout.
        for index in range(len(EXPERIMENT_STARTS)):

            start = EXPERIMENT_STARTS[index]
            rack = EXPERIMENT_RACKS[index]

            print(
                f"Run {index + 1}/{len(EXPERIMENT_STARTS)} | "
                f"Start: {start} | Destination: {rack}"
            )

            results, prediction_metrics = (
                run_single_experiment(
                    layout_id,
                    grid,
                    start,
                    rack,
                    index + 1
                )
            )

            all_results.extend(results)

            prediction_metrics["Layout"] = layout_id
            prediction_metrics["Run"] = index + 1

            all_prediction_metrics.append(
                prediction_metrics
            )

    # Convert collected records into Pandas DataFrames.
    results_df = pd.DataFrame(all_results)

    prediction_df = pd.DataFrame(
        all_prediction_metrics
    )

    # Save every individual experiment for later analysis.
    results_df.to_csv(
        EXPERIMENT_RESULTS_PATH,
        index=False
    )

    print("\nDetailed results saved to:")
    print(EXPERIMENT_RESULTS_PATH)

    # --------------------------------------------------------
    # CREATE AVERAGE COMPARISON TABLE
    # --------------------------------------------------------

    metrics = [

        "Path_Steps",
        "Route_Cost",
        "Actual_Risk_Exposure",
        "Expanded_Nodes",
        "AStar_Time_ms",
        "ANN_Prediction_Time_ms"

    ]

    # Calculate average performance for each agent
    # separately on each layout.
    summary_df = (

        results_df
        .groupby(["Layout", "Agent"])[metrics]
        .mean()
        .round(3)
        .reset_index()

    )

    print("\n============================================")
    print("       EXPERIMENTAL RESULTS TABLE")
    print("============================================")

    print(
        summary_df.to_string(index=False)
    )

    # --------------------------------------------------------
    # SUMMARIZE ANN PREDICTION ERRORS
    # --------------------------------------------------------

    print("\n============================================")
    print("       ANN PREDICTION ERROR RESULTS")
    print("============================================")

    prediction_summary = (

        prediction_df
        .groupby("Layout")[
            [
                "Prediction_Accuracy_Percent",
                "False_Positive",
                "False_Negative"
            ]
        ]
        .mean()
        .round(2)

    )

    print(
        prediction_summary.to_string()
    )

    # --------------------------------------------------------
    # CREATE COMPARISON GRAPH
    # --------------------------------------------------------

    create_experiment_graph(
        summary_df
    )

    # --------------------------------------------------------
    # DISPLAY EXPERIMENTAL DISCUSSION
    # --------------------------------------------------------

    discuss_experimental_results(
        summary_df,
        prediction_summary
    )

    print("\nExperimental comparison completed successfully!")

    return results_df, summary_df, prediction_df


# ============================================================
# 3.5 CREATE EXPERIMENTAL GRAPH
# ============================================================

def create_experiment_graph(summary_df):
    """
    Create four bar charts comparing normal A* and
    ANN risk-aware A* across the three library layouts.

    The graph compares:
    1. Actual risk exposure
    2. Number of path steps
    3. Expanded nodes
    4. A* search time
    """

    layouts = list(LAYOUTS.keys())

    agents = [
        "Without Predictions",
        "With ANN Predictions"
    ]

    graph_metrics = [

        ("Actual_Risk_Exposure", "Actual Risk Exposure"),
        ("Path_Steps", "Number of Path Steps"),
        ("Expanded_Nodes", "Expanded Nodes"),
        ("AStar_Time_ms", "A* Search Time (ms)")

    ]

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9)
    )

    axes = axes.flatten()

    # Create one comparison chart for each performance measure.
    for index, (metric, title) in enumerate(
        graph_metrics
    ):

        ax = axes[index]

        values_without = []
        values_with = []

        for layout in layouts:

            layout_data = summary_df[
                summary_df["Layout"] == layout
            ]

            # Get the average value for normal A*.
            normal_value = layout_data[
                layout_data["Agent"] == agents[0]
            ][metric].values[0]

            # Get the average value for risk-aware A*.
            risk_value = layout_data[
                layout_data["Agent"] == agents[1]
            ][metric].values[0]

            values_without.append(normal_value)
            values_with.append(risk_value)

        x = np.arange(len(layouts))
        width = 0.35

        # Place both agents' bars next to each other.
        ax.bar(
            x - width / 2,
            values_without,
            width,
            label=agents[0]
        )

        ax.bar(
            x + width / 2,
            values_with,
            width,
            label=agents[1]
        )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(layouts)
        ax.set_ylabel("Average Value")
        ax.legend()

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.4
        )

    figure.suptitle(
        "Normal A* vs ANN Risk-Aware A*",
        fontsize=15
    )

    figure.tight_layout()

    # Save the graph in the project folder.
    figure.savefig(
        EXPERIMENT_GRAPH_PATH,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nComparison graph saved to:")
    print(EXPERIMENT_GRAPH_PATH)

    plt.show()

    # Close the figure after displaying it to release resources.
    plt.close(figure)


# ============================================================
# 3.6 DISCUSS EXPERIMENTAL RESULTS
# ============================================================

def discuss_experimental_results(
    summary_df,
    prediction_summary
):
    """
    Display a simple discussion of the experimental results.

    The function compares actual risk exposure for each layout
    and explains the limitations and effects of ANN errors.
    """

    print("\n============================================")
    print("       EXPERIMENTAL DISCUSSION")
    print("============================================")

    print(
        "\nThe experiment compares normal A* "
        "with ANN risk-aware A*."
    )

    print(
        "Both agents use the same starting positions, "
        "destinations and library layouts."
    )

    # Compare average actual risk exposure in each layout.
    for layout in LAYOUTS:

        layout_data = summary_df[
            summary_df["Layout"] == layout
        ]

        normal = layout_data[
            layout_data["Agent"] == "Without Predictions"
        ].iloc[0]

        risk_aware = layout_data[
            layout_data["Agent"] == "With ANN Predictions"
        ].iloc[0]

        print(f"\n{layout}:")

        print(
            "Normal A* average actual risk exposure:",
            round(normal["Actual_Risk_Exposure"], 2)
        )

        print(
            "Risk-aware A* average actual risk exposure:",
            round(risk_aware["Actual_Risk_Exposure"], 2)
        )

        if (
            risk_aware["Actual_Risk_Exposure"]
            <
            normal["Actual_Risk_Exposure"]
        ):

            print(
                "Risk-aware A* reduced actual risk exposure."
            )

        elif (
            risk_aware["Actual_Risk_Exposure"]
            >
            normal["Actual_Risk_Exposure"]
        ):

            print(
                "Risk-aware A* had higher actual risk exposure."
            )

        else:

            print(
                "Both agents had equal actual risk exposure."
            )

    # Explain the limitations of the current project.
    print("\n---------- LIMITATIONS ----------")

    print(
        "1. The library environment is simulated, "
        "not a real physical library."
    )

    print(
        "2. The training dataset contains synthetic records, "
        "so real-world conditions may be different."
    )

    print(
        "3. Risk predictions depend on the quality "
        "of the training data."
    )

    print(
        "4. Execution time can change depending on "
        "computer performance and system load."
    )

    print(
        "5. The simulated ground-truth environment uses "
        "Low and High risk rules. Medium ANN predictions "
        "are treated as non-high when measuring high-risk detection."
    )

    # Explain how prediction errors can affect navigation.
    print("\n---------- EFFECT OF PREDICTION ERRORS ----------")

    for layout in LAYOUTS:

        false_positive = prediction_summary.loc[
            layout,
            "False_Positive"
        ]

        false_negative = prediction_summary.loc[
            layout,
            "False_Negative"
        ]

        print(f"\n{layout}:")

        print(
            "Average False Positives:",
            false_positive
        )

        print(
            "Average False Negatives:",
            false_negative
        )

    print(
        "\nFalse negatives occur when the ANN predicts "
        "a high-risk cell as non-high. The robot may then "
        "travel through a dangerous area."
    )

    print(
        "\nFalse positives occur when the ANN predicts "
        "a low-risk cell as high. The robot may avoid a "
        "safe area and take a longer route."
    )

    print(
        "\nTherefore, accurate risk prediction is important "
        "for safe and efficient robot navigation."
    )


# ============================================================
# 11. MODULE 4 MENU
# ============================================================

def module4_menu():
    """
    Display the Module 4 menu.

    The user can run each part separately.
    This also allows the main project menu to call the
    individual functions without automatically starting
    the experimental analysis.
    """

    try:

        test_ann_loading()

    except FileNotFoundError as error:

        print("\nANN FILE ERROR:")
        print(error)

        print(
            "\nPlease check that all saved ANN files "
            "are inside the project folder."
        )

        return

    except Exception as error:

        print("\nANN LOADING ERROR:")
        print(error)

        return

    while True:

        print("\n============================================")
        print("       MODULE 4 - SMART LIBRARY SYSTEM")
        print("============================================")

        print("1. Spatial Risk-Aware Routing")
        print("2. Automatic Multi-Target Planning")
        print("3. Experimental Comparison")
        print("0. Back / Exit")

        choice = input(
            "\nEnter your choice: "
        ).strip()

        try:

            if choice == "1":

                compare_astar_routes()

            elif choice == "2":

                multi_target_planning(
                    requested_racks=["R1", "R3", "R5"],
                    grid=robot.grid1,
                    layout_id="Layout 1"
                )

            elif choice == "3":

                run_experimental_analysis()

            elif choice == "0":

                print("Returning from Module 4...")
                break

            else:

                print(
                    "Invalid choice. Please enter 0, 1, 2 or 3."
                )

        except (ValueError, TypeError) as error:

            print("\nINPUT OR VALIDATION ERROR:")
            print(error)

        except Exception as error:

            print("\nAN ERROR OCCURRED:")
            print(error)


# ============================================================
# 12. PROGRAM START
# ============================================================

# This condition ensures that the menu runs only when
# module4.py is executed directly.
#
# If main.py imports this module, the menu will not start
# automatically. The main program can call its functions
# whenever required.

if __name__ == "__main__":

    module4_menu()
