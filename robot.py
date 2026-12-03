
# ============================================================
# LIBRARY ROBOT NAVIGATION SYSTEM
# ============================================================

# ------------------------------------------------------------
# 1. RACK POSITIONS
# ------------------------------------------------------------

# Store the coordinates of all six racks in the library.
# Each rack is represented by its row and column in the grid.
rack_positions = {
    "R1": (2, 2),
    "R2": (5, 2),
    "R3": (8, 2),
    "R4": (2, 7),
    "R5": (5, 7),
    "R6": (9, 9)
}


# ------------------------------------------------------------
# 2. LAYOUT 1: NORMAL LIBRARY
# ------------------------------------------------------------

# Create an empty list that will contain all rows of the grid.
grid1 = []

# Create a 10x10 grid where every cell initially has a cost of 1.
# A value of 1 means the cell is available for normal movement.
for i in range(10):
    row = [1] * 10
    grid1.append(row)

# Mark all rack positions as blocked because the robot cannot move through racks.
# The rack coordinates are taken from the rack_positions dictionary.
for rack, position in rack_positions.items():
    row, column = position
    grid1[row][column] = 0


# ------------------------------------------------------------
# 3. LAYOUT 2: LIBRARY WITH OBSTACLES AND HIGH-COST CELLS
# ------------------------------------------------------------

# Create another empty grid for the second layout.
grid2 = []

# Initially make every cell available with a normal movement cost of 1.
for i in range(10):
    row = [1] * 10
    grid2.append(row)

# Mark the six rack positions as blocked in the second layout as well.
for rack, position in rack_positions.items():
    row, column = position
    grid2[row][column] = 0

# Add extra obstacles by assigning 0 to these cells.
# The robot cannot enter these blocked positions.
grid2[2][4] = 0
grid2[3][4] = 0
grid2[4][4] = 0
grid2[4][5] = 0

# Add cells with higher movement costs.
# Cost 2 means expensive movement, while cost 3 means very expensive movement.
# The robot can enter these cells, but they increase the total path cost.
grid2[1][2] = 2
grid2[1][3] = 3
grid2[5][5] = 2
grid2[6][5] = 3


# ------------------------------------------------------------
# 4. LAYOUT 3: UNREACHABLE GOAL
# ------------------------------------------------------------

# Create a third empty grid for testing an unreachable destination.
grid3 = []

# Initially make every cell available with a movement cost of 1.
for i in range(10):
    row = [1] * 10
    grid3.append(row)

# Block the cells surrounding the destination at (9, 9).
# This prevents the robot from entering the goal.
grid3[8][8] = 0
grid3[8][9] = 0
#grid3[9][7] = 0
grid3[9][8] = 0


# ------------------------------------------------------------
# 5. RACK ACCESS POINTS
# ------------------------------------------------------------

# Store the positions where the robot can stop to collect books from each rack.
# These cells are next to their respective racks and are available for movement.
rack_access_points = {
    "R1": (2, 3),
    "R2": (5, 3),
    "R3": (8, 3),
    "R4": (2, 6),
    "R5": (5, 6),
    "R6": (9, 8)
}


# ------------------------------------------------------------
# 6. ROBOT STARTING POSITION AND DELIVERY COUNTER
# ------------------------------------------------------------

# Set the robot's initial position at the top-left corner of the grid.
robot_start = (0, 0)

# Set the book delivery counter at the top-right corner of the grid.
delivery_counter = (0, 9)


# ------------------------------------------------------------
# 7. ROBOT CLASS
# ------------------------------------------------------------

class Robot:

    def __init__(self):

        # Store the robot's current position.
        # None means the position has not been assigned yet.
        self.position = None

        # Store the original starting position of the robot.
        self.start = None

        # Store the robot's current destination.
        # This can change depending on the selected book or task.
        self.goal = None

        # Store the grid in which the robot will move.
        self.grid = None


# Create an object of the Robot class.
robot1 = Robot()


# ------------------------------------------------------------
# 8. GET NEIGHBORS FUNCTION
# ------------------------------------------------------------

def get_neighbors(position, grid):

    # Separate the current position into its row and column.
    row, column = position

    # Create a list of the four possible neighboring positions.
    # The robot can move only up, down, left, and right.
    neighbors = [
        (row - 1, column),  # Up: move one row above
        (row + 1, column),  # Down: move one row below
        (row, column - 1),  # Left: move one column left
        (row, column + 1)   # Right: move one column right
    ]

    # Create an empty list to store only valid neighboring positions.
    valid_neighbors = []

    # Check each possible neighboring position one by one.
    for r, c in neighbors:

        # Check whether the position is inside the 10x10 grid.
        # This prevents the robot from moving outside the grid boundaries.
        if 0 <= r < 10 and 0 <= c < 10:

            # Check whether the cell is available.
            # A value of 0 means blocked, so the robot cannot enter it.
            if grid[r][c] != 0:

                # Add the position if it is inside the grid and not blocked.
                valid_neighbors.append((r, c))

    # Return the list of positions where the robot can legally move.
    return valid_neighbors


# ------------------------------------------------------------
# 9. MOVE ROBOT FUNCTION
# ------------------------------------------------------------

def move_robot(robot, next_position):

    # Find all valid neighboring positions from the robot's current location.
    neighbors = get_neighbors(robot.position, robot.grid)

    # Check whether the requested next position is a valid neighboring cell.
    if next_position in neighbors:

        # Update the robot's current position because the movement is allowed.
        robot.position = next_position

        # Display the robot's new position after the movement.
        print("Robot moved to:", robot.position)

    else:

        # Display an error message if the requested cell is blocked,
        # outside the grid, or not directly next to the current position.
        print("Invalid move! The cell is blocked or outside the grid.")




# ------------------------------------------------------------
# 11. BREADTH-FIRST SEARCH (BFS)
# ------------------------------------------------------------

def bfs(robot):

    # Use a queue to store positions waiting to be explored.
    # BFS follows FIFO: the first position added is the first removed.
    queue = [robot.start]

    # Mark the starting position as visited so it is not added again.
    visited = {robot.start}

    # Store the previous position of each cell for reconstructing the path.
    parent = {}

    # Count the number of positions removed from the queue and explored.
    expanded_nodes = 0

    # Continue searching while there are positions waiting in the queue.
    while queue:

        # Remove the oldest position from the queue to explore it first.
        current = queue.pop(0)

        # Increase the counter because this position is now being explored.
        expanded_nodes += 1

        # Check whether the robot has reached its destination.
        if current == robot.goal:

            # Create an empty list to store the final path.
            path = []

            # Follow the parent positions backwards until reaching the start.
            while current != robot.start:

                # Add the current position to the path.
                path.append(current)

                # Move backwards to the position from which we reached this cell.
                current = parent[current]

            # Add the starting position because it has no parent in the dictionary.
            path.append(robot.start)

            # Reverse the list because the path was collected from goal to start.
            path.reverse()

            # Start calculating the total movement cost of the completed path.
            total_cost = 0

            # Visit every coordinate in the final path.
            for row, column in path:

                # Add the movement cost of the current cell to the total cost.
                total_cost += robot.grid[row][column]

            # Return the path, total movement cost, and number of expanded nodes.
            # Display the BFS results.
            print("\n========== BFS PATH ==========")
            print("Path:", path)
            print("Total Cost:", total_cost)
            print("Expanded Nodes:", expanded_nodes)

            # Return the results.
            return path, total_cost, expanded_nodes

        # Get all valid neighboring cells that can be reached from the current position.
        neighbors = get_neighbors(current, robot.grid)

        # Examine each valid neighboring position.
        for neighbor in neighbors:

            # Only process a neighbor if BFS has not visited it before.
            if neighbor not in visited:

                # Mark the neighbor as visited immediately to avoid adding it again.
                visited.add(neighbor)

                # Remember the current position as the neighbor's parent.
                parent[neighbor] = current

                # Add the neighbor to the end of the queue for later exploration.
                queue.append(neighbor)

    # Return this message if the queue becomes empty without reaching the goal.
    # Display the BFS results.
    
    # Return the results.
    print("No path exists")
    return "No path exists", None, expanded_nodes


# ------------------------------------------------------------
# 12. DEPTH-FIRST SEARCH (DFS)
# ------------------------------------------------------------

def dfs(robot):

    # Use a stack to store positions waiting to be explored.
    # DFS follows LIFO: the last position added is the first removed.
    stack = [robot.start]

    # Mark the starting position as visited to avoid processing it again.
    visited = {robot.start}

    # Store the previous position of each cell to reconstruct the final path.
    parent = {}

    # Count how many positions are removed from the stack and explored.
    expanded_nodes = 0

    # Continue searching while there are positions remaining in the stack.
    while stack:

        # Remove the most recently added position from the stack.
        current = stack.pop()

        # Increase the counter because this position is now being explored.
        expanded_nodes += 1

        # Check whether the current position is the destination.
        if current == robot.goal:

            # Create an empty list to store the final path.
            path = []

            # Follow the parent positions backwards until reaching the start.
            while current != robot.start:

                # Add the current position to the path.
                path.append(current)

                # Move backwards to the position from which we reached this cell.
                current = parent[current]

            # Add the starting position to complete the path.
            path.append(robot.start)

            # Reverse the list to arrange the path from start to goal.
            path.reverse()

            # Initialize the total movement cost of the final path.
            total_cost = 0

            # Go through every position included in the path.
            for row, column in path:

                # Add the movement cost of each cell to the total path cost.
                total_cost += robot.grid[row][column]
            # Display the DFS results.
            print("\n========== DFS PATH ==========")
            print("Path:", path)
            print("Total Cost:", total_cost)
            print("Expanded Nodes:", expanded_nodes)
            # Return the path, its total cost, and the number of expanded nodes.
            return path, total_cost, expanded_nodes
            

        # Find all valid neighboring cells around the current position.
        neighbors = get_neighbors(current, robot.grid)

        # Check each neighboring position.
        for neighbor in neighbors:

            # Ignore positions that have already been discovered by DFS.
            if neighbor not in visited:

                # Mark the neighbor as visited to prevent duplicate exploration.
                visited.add(neighbor)

                # Store the current position as the neighbor's parent.
                parent[neighbor] = current

                # Push the neighbor onto the stack for depth-first exploration.
                stack.append(neighbor)

    # Return this message if the stack becomes empty without finding the goal.
    
    # Return the results.
    print("No path exists")
    return "No path exists", None, expanded_nodes


# ------------------------------------------------------------
# 13. HEURISTIC FUNCTION FOR A*
# ------------------------------------------------------------

def heuristic(position, goal):

    # Separate the current position into its row and column.
    current_row, current_column = position

    # Separate the destination into its row and column.
    goal_row, goal_column = goal

    # Calculate Manhattan Distance by adding the row and column differences.
    # This estimates the minimum number of moves to reach the goal.
    distance = abs(current_row - goal_row) + abs(current_column - goal_column)

    # Return the estimated distance for use in the A* algorithm.
    return distance


# ------------------------------------------------------------
# 14. A-STAR SEARCH (A*)
# ------------------------------------------------------------

def astar(robot):

    # Store positions that are waiting to be explored.
    # Initially, only the starting position is waiting.
    open_list = [robot.start]

    # Store the actual cost of reaching each position from the start.
    # Include the starting cell cost to match the BFS and DFS cost calculations.
    g_cost = {
        robot.start: robot.grid[robot.start[0]][robot.start[1]]
    }

    # Remember the previous position of each cell to rebuild the final path.
    parent = {}

    # Store positions that have already been fully explored.
    # This prevents the algorithm from exploring completed positions repeatedly.
    closed_list = set()

    # Count how many positions the algorithm explores.
    expanded_nodes = 0

    # Check whether the starting position or destination is blocked.
    # A cell with value 0 cannot be entered by the robot.
    if robot.grid[robot.start[0]][robot.start[1]] == 0 or robot.grid[robot.goal[0]][robot.goal[1]] == 0:

        # Stop the algorithm because the robot cannot start or finish on a blocked cell.
        return "No path exists", None, expanded_nodes

    # Continue searching while there are positions waiting in the open list.
    while open_list:

        # Initially assume the first position has the lowest estimated total cost.
        best_position = open_list[0]

        # Calculate its f(n) score by adding actual cost and estimated remaining distance.
        best_score = g_cost[best_position] + heuristic(best_position, robot.goal)

        # Compare all waiting positions to find the one with the lowest f(n) score.
        for position in open_list:

            # Calculate the estimated total cost of reaching the goal through this position.
            score = g_cost[position] + heuristic(position, robot.goal)

            # If this position has a lower score, make it the new best choice.
            if score < best_score:

                # Update the lowest estimated cost found so far.
                best_score = score

                # Remember the position that should be explored next.
                best_position = position

        # Select the position with the lowest estimated total cost.
        current = best_position

        # Remove the selected position because it is now being explored.
        open_list.remove(current)

        # Mark this position as explored so it will not be processed again.
        closed_list.add(current)

        # Increase the expanded node counter for the selected position.
        expanded_nodes += 1

        # Check whether the selected position is the robot's destination.
        if current == robot.goal:
        
            # Create an empty list to store the final route.
            path = []

            # Follow the parent positions backwards until reaching the starting position.
            while current != robot.start:

                # Add the current position to the path.
                path.append(current)

                # Move backwards to the position from which we reached this cell.
                current = parent[current]

            # Add the starting position because it has no parent.
            path.append(robot.start)

            # Reverse the path to arrange it from start to goal.
            path.reverse()
            # Return this message if all reachable positions have been explored without finding the goal.
              # Display the A* results.
            print("\n========== A* PATH ==========")
            print("Path:", path)
            print("Total Cost:", g_cost[robot.goal])
            print("Expanded Nodes:", expanded_nodes)
            # Return the completed path, its actual total cost, and expanded nodes.
            return path, g_cost[robot.goal], expanded_nodes

        # Get all valid neighboring cells that the robot can enter.
        neighbors = get_neighbors(current, robot.grid)

        # Examine each neighboring position to check whether it offers a cheaper route.
        for neighbor in neighbors:

            # Skip a neighbor if it has already been fully explored.
            if neighbor in closed_list:
                continue

            # Separate the neighboring position into its row and column.
            row, column = neighbor

            # Read the movement cost of entering this neighboring cell from the grid.
            movement_cost = robot.grid[row][column]

            # Calculate the new actual cost of reaching the neighbor through the current cell.
            new_cost = g_cost[current] + movement_cost

            # Check whether the neighbor is new or whether this route is cheaper.
            if neighbor not in g_cost or new_cost < g_cost[neighbor]:

                # Save the new actual cost because this is the best route found so far.
                g_cost[neighbor] = new_cost

                # Store the current position as the neighbor's parent.
                # This helps us reconstruct the final path later.
                parent[neighbor] = current

                # Add the neighbor to the open list if it is not already waiting there.
                if neighbor not in open_list:
                    open_list.append(neighbor)
    # Display a message when all reachable positions have been explored
    # but the destination could not be reached.
    print("No path exists")

    # Return a failure result so the comparison function can handle it safely.
    return "No path exists", None, expanded_nodes
    

   # Return the results.
    
# Import the time library to measure how long each search algorithm takes.
import time


def navigate_to_rack(rack=None, grid=grid1, goal=None):
    """
    Compare BFS, DFS, and A*, select the best successful path,
    and move the robot along the selected path.
    """

    # Assign the selected library layout to the robot.
    robot1.grid = grid

    # Reset the robot's starting and current positions.
    robot1.start = robot_start
    robot1.position = robot_start

    # Use the supplied goal for testing, or find the rack access point.
    if goal is not None:
        robot1.goal = goal
    else:
        robot1.goal = rack_access_points[rack]

    # Measure the execution time of BFS.
    start_time = time.perf_counter()

    # Run BFS and collect its path, cost, and expanded nodes.
    bfs_path, bfs_cost, bfs_nodes = bfs(robot1)

    # Convert the measured execution time into milliseconds.
    bfs_time = (time.perf_counter() - start_time) * 1000

    # Measure the execution time of DFS.
    start_time = time.perf_counter()

    # Run DFS and collect its path, cost, and expanded nodes.
    dfs_path, dfs_cost, dfs_nodes = dfs(robot1)

    # Convert the measured execution time into milliseconds.
    dfs_time = (time.perf_counter() - start_time) * 1000

    # Measure the execution time of A*.
    start_time = time.perf_counter()

    # Run A* and collect its path, cost, and expanded nodes.
    astar_path, astar_cost, astar_nodes = astar(robot1)

    # Convert the measured execution time into milliseconds.
    astar_time = (time.perf_counter() - start_time) * 1000

    # Calculate the number of moves in each successful path.
    # Subtract 1 because the starting position is also included in the path.
    bfs_length = len(bfs_path) - 1 if bfs_cost is not None else "N/A"
    dfs_length = len(dfs_path) - 1 if dfs_cost is not None else "N/A"
    astar_length = len(astar_path) - 1 if astar_cost is not None else "N/A"

    # Display the performance comparison of all three algorithms.
    print("\n========== ALGORITHM COMPARISON ==========")
    print(f"{'Algorithm':<12}{'Path Length':<15}{'Path Cost':<12}{'Nodes':<12}{'Time (ms)':<12}")
    print("-" * 63)

    print(f"{'BFS':<12}{bfs_length:<15}{str(bfs_cost):<12}{bfs_nodes:<12}{bfs_time:.4f}")
    print(f"{'DFS':<12}{dfs_length:<15}{str(dfs_cost):<12}{dfs_nodes:<12}{dfs_time:.4f}")
    print(f"{'A*':<12}{astar_length:<15}{str(astar_cost):<12}{astar_nodes:<12}{astar_time:.4f}")

    # Store each algorithm's name and performance results together.
    algorithm_results = [
        ("BFS", bfs_path, bfs_cost, bfs_nodes, bfs_time),
        ("DFS", dfs_path, dfs_cost, dfs_nodes, dfs_time),
        ("A*", astar_path, astar_cost, astar_nodes, astar_time)
    ]

    # Keep only algorithms that successfully found a path.
    successful_results = [
        result for result in algorithm_results if result[2] is not None
    ]

    # Check whether at least one algorithm found a valid route.
    if not successful_results:

        # Inform the user that the robot cannot reach the destination.
        print("\nNo algorithm found a path. Robot cannot move.")

        # Return None because there is no path available for movement.
        return None

    # Select the result with the lowest cost.
    # If costs are equal, prefer fewer expanded nodes.
    # If both are equal, prefer the lower execution time.
    selected = min(
        successful_results,
        key=lambda result: (result[2], result[3], result[4])
    )

    # Extract the selected algorithm's name, path, cost, nodes, and time.
    selected_name, selected_path, selected_cost, selected_nodes, selected_time = selected

    # Display the algorithm selected for robot navigation.
    print("\n========== SELECTED ALGORITHM ==========")
    print("Selected Algorithm:", selected_name)
    print("Selected Path:", selected_path)
    print("Selected Path Cost:", selected_cost)

    # Reset the robot to its starting position before actual movement.
    robot1.position = robot1.start

    # Move the robot through the selected path, one position at a time.
    # Skip the first position because the robot is already there.
    for position in selected_path[1:]:
        move_robot(robot1, position)

    # Return the selected algorithm and its results for further use.
    return selected_name, selected_path, selected_cost