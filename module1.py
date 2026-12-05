
"""
AI OEL - LibraMind
Module 1: Agent and Search

This module provides the library search menu.
It uses BFS to find book categories, DFS to locate books
on shelves, and robot.py to navigate the robot to a rack.
"""

import pandas as pd
import robot
import visualization


# ============================================================
# PART 1: LOAD LIBRARY DATA
# ============================================================

DATASET_PATH = r"C:\Users\hp\Downloads\Book_Data.csv"

books = pd.read_csv(DATASET_PATH)

# These variables store the user's search information.
book = ""
author = ""
category = ""
found_category = ""


# ============================================================
# PART 2: LIBRARY CATEGORY HIERARCHY
# ============================================================

# BFS uses this hierarchy to search for a category.
lib_map = {
    "Library": ["Sciences", "Humanities"],
    "Sciences": ["Computer Science", "Mathematics", "Physics"],
    "Humanities": ["Religion & Humanities", "Novels", "General"],
    "Computer Science": [],
    "Mathematics": [],
    "Physics": [],
    "Religion & Humanities": [],
    "Novels": [],
    "General": []
}


# ============================================================
# PART 3: BREADTH-FIRST SEARCH (BFS)
# ============================================================

def bfs(lib_map, category):
    """
    Search the library category hierarchy using BFS.

    BFS checks categories level by level until the
    requested category is found.
    """

    visited = ["Library"]
    queue = ["Library"]

    while queue:

        # Remove the first category from the queue.
        node = queue.pop(0)

        if node.lower() == category.lower():
            print("\nCategory", node, "found!")
            return node

        # Add unvisited child categories to the queue.
        for neighbour in lib_map[node]:

            if neighbour not in visited:
                queue.append(neighbour)
                visited.append(neighbour)

    print("\nCategory", category, "not found!")
    return None


# ============================================================
# PART 4: LIBRARY SHELF STRUCTURE
# ============================================================

# Each shelf contains ten positions.
# DFS uses these positions to search for a book.

shelves = {
    "S1": ["P1", "P2", "P3", "P4", "P5",
           "P6", "P7", "P8", "P9", "P10"],

    "S2": ["P1", "P2", "P3", "P4", "P5",
           "P6", "P7", "P8", "P9", "P10"],

    "S3": ["P1", "P2", "P3", "P4", "P5",
           "P6", "P7", "P8", "P9", "P10"],

    "S4": ["P1", "P2", "P3", "P4", "P5",
           "P6", "P7", "P8", "P9", "P10"],

    "S5": ["P1", "P2", "P3", "P4", "P5",
           "P6", "P7", "P8", "P9", "P10"],

    "S6": ["P1", "P2", "P3", "P4", "P5",
           "P6", "P7", "P8", "P9", "P10"]
}


# ============================================================
# PART 5: CATEGORY TO RACK ASSIGNMENT
# ============================================================

def assign_rack(found_category):
    """
    Assign the correct rack according to the book category.

    The rack position is used by robot.py for navigation.
    """

    rack_assignment = {
        "Computer Science": "R1",
        "Mathematics": "R2",
        "Physics": "R3",
        "Novels": "R4",
        "Religion & Humanities": "R5",
        "General": "R6"
    }

    return rack_assignment.get(found_category)


# ============================================================
# PART 6: DEPTH-FIRST SEARCH (DFS)
# ============================================================

def dfs(category_map, books, found_category, book, author):
    """
    Search for a book using DFS.

    DFS explores shelf positions and checks the CSV dataset
    to find a matching book title and author.
    """

    visited = []
    stack = ["S1"]

    found_book = None
    same_title = None

    while stack:

        node = stack.pop()

        if node not in visited:

            visited.append(node)

            # Check whether the current node represents a shelf.
            if node in category_map[found_category]:

                shelf_list = list(category_map[found_category].keys())
                shelf_index = shelf_list.index(node)

                # Add the next shelf to the stack.
                if shelf_index + 1 < len(shelf_list):
                    stack.append(shelf_list[shelf_index + 1])

                # Add positions in reverse order because DFS
                # uses a Last-In, First-Out stack.
                for neighbour in reversed(
                    category_map[found_category][node]
                ):
                    stack.append((node, neighbour))

            else:

                shelf, position = node

                # Find the book stored at the current shelf position.
                record = books[
                    (books["Category"].str.lower() == found_category.lower()) &
                    (books["Shelf"].astype(str).str.upper() == shelf) &
                    (books["Position"].astype(str).str.upper() == position)
                ]

                if not record.empty:

                    current_title = str(record.iloc[0]["Title"])
                    current_author = str(record.iloc[0]["Author"])

                    # First compare the book title.
                    if current_title.lower() == book.lower():

                        # Then check whether the author also matches.
                        if current_author.lower() == author.lower():

                            found_book = record.iloc[0]
                            break

                        else:
                            # Save the title match in case the author is incorrect.
                            same_title = record.iloc[0]

    # Display the final search result.
    if found_book is not None:

        print("\n========== BOOK DETAILS ==========")
        print("Book found!")
        print("Title:", found_book["Title"])
        print("Author:", found_book["Author"])
        print("Category:", found_book["Category"])
        print("Shelf:", found_book["Shelf"])
        print("Position:", found_book["Position"])

        return found_book

    elif same_title is not None:

        print("\nThe book exists, but the author name does not match.")
        print("Correct author:", same_title["Author"])

    else:
        print("\nBook not found in", found_category)

    return None


# ============================================================
# PART 7: FIND A BOOK AND NAVIGATE THE ROBOT
# ============================================================

def find_book():
    """
    Ask the user for book details, locate the book,
    and send the robot to its assigned rack.
    """

    book_name = input("\nEnter book name: ").strip()
    author_name = input("Enter author name: ").strip()
    category_name = input("Enter book category: ").strip()

    if not book_name or not author_name or not category_name:
        print("\nPlease enter all book details.")
        return

    # First locate the category using BFS.
    found_category = bfs(lib_map, category_name)

    if found_category is None:
        return

    rack = assign_rack(found_category)

    if rack is None:
        print("No rack is assigned to this category.")
        return

    # Search the shelf positions using DFS.
    category_map = {found_category: shelves}

    found_book = dfs(
        category_map,
        books,
        found_category,
        book_name,
        author_name
    )

    # Navigate only when the requested book is found.
    if found_book is not None:

        print("\nBook found! Robot is going to collect it.")

        result = robot.navigate_to_rack(rack)

        if result is not None:

            selected_name, selected_path, selected_cost = result

            print("\nRobot navigation completed.")
            print("Selected algorithm:", selected_name)
            print("Route cost:", selected_cost)

            # Display the robot's selected route.
            visualization.draw_grid(
                robot.robot1.grid,
                selected_path,
                robot.robot1.start,
                robot.robot1.goal
            )

        else:
            print("The robot could not find a route to the rack.")


# ============================================================
# PART 8: FIND A CATEGORY
# ============================================================

def find_category():
    """Search for a category using BFS."""

    category_name = input("\nEnter a category: ").strip()

    if not category_name:
        print("Please enter a category name.")
        return

    bfs(lib_map, category_name)


# ============================================================
# PART 9: DISPLAY LIBRARY CATEGORIES
# ============================================================

def display_categories():
    """Display the available library categories."""

    print("\n========== LIBRARY CATEGORIES ==========")

    for parent, children in lib_map.items():

        if children:
            print("\n" + parent)
            for child in children:
                print("  -", child)


# ============================================================
# PART 10: DISPLAY SHELF LAYOUT
# ============================================================

def display_shelf_layout():
    """Display all shelves and their available positions."""

    print("\n========== LIBRARY SHELF LAYOUT ==========")

    for shelf, positions in shelves.items():

        print("\n", shelf, ":", end=" ")

        for position in positions:
            print(position, end="  ")

        print()


# ============================================================
# PART 11: MODULE 1 MENU
# ============================================================

def module1_menu():
    """
    Display the Module 1 submenu.

    This function is called by main.py.
    Option 5 returns control to the main menu.
    """

    while True:

        print("\n")
        print("=" * 48)
        print("       LIBRAMIND - AGENT AND SEARCH")
        print("=" * 48)

        print("1. Find a Book")
        print("2. Find a Category")
        print("3. View Library Categories")
        print("4. View Shelf Layout")
        print("5. Back to Main Menu")

        print("=" * 48)

        choice = input("Enter your choice: ").strip()

        if choice == "1":

            find_book()

        elif choice == "2":

            find_category()

        elif choice == "3":

            display_categories()

        elif choice == "4":

            display_shelf_layout()

        elif choice == "5":

            print("\nReturning to the Main Menu...")
            break

        else:

            print("\nInvalid choice. Please select an option from 1 to 5.")


# ============================================================
# PART 12: RUN MODULE 1 DIRECTLY FOR TESTING
# ============================================================

# When main.py imports this file, the menu will not start
# automatically. The menu starts only when module1_menu()
# is called by main.py.

if __name__ == "__main__":
    module1_menu()
