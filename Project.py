import robot
import pandas as pd
import visualization
# Read the library dataset from the CSV file
books = pd.read_csv(r"C:\Users\hp\Downloads\Book_Data.csv")

book = ""
author = ""
category = ""
found_category = ""

# Library hierarchy used by BFS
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


def bfs(lib_map, category):

    visited = ["Library"]  # Keep track of visited categories
    queue = ["Library"]    # Start BFS from the Library

    while queue:
        node = queue.pop(0)  # Remove the first node from the queue

        if node.lower() == category.lower():
            print("Category", node, "found!")
            return node

        # Add unvisited neighbouring categories to the queue
        for n in lib_map[node]:
            if n not in visited:
                queue.append(n)
                visited.append(n)

    print("Category", category, "not found!")
    return None


# S means Shelf and P means Position
shelves ={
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
def assign_rack(found_category):

    if found_category == "Computer Science":
        return "R1"

    elif found_category == "Mathematics":
        return "R2"

    elif found_category == "Physics":
        return "R3"

    elif found_category == "Novels":
        return "R4"

    elif found_category == "Religion & Humanities":
        return "R5"

    elif found_category == "General":
        return "R6"

    else:
        return None

def dfs(category_map, books, found_category, book, author):

    visited = []  # Keep track of visited shelves and positions
    stack = ["S1"]  # Begin searching from the first shelf

    found_book = None
    same_title = None

    # Continue searching until all reachable nodes are visited
    while stack:

        node = stack.pop()  # Remove the last node from the stack

        if node not in visited:

            visited.append(node)

            # Check whether the current node is a shelf
            if node in category_map[found_category]:

                shelf_list = list(category_map[found_category].keys())
                shelf_index = shelf_list.index(node)

                # Add the next shelf first so it is visited after
                # all positions on the current shelf
                if shelf_index + 1 < len(shelf_list):
                    stack.append(shelf_list[shelf_index + 1])

                # Add positions in reverse order because the stack is LIFO
                for neighbor in reversed(category_map[found_category][node]):
                    stack.append((node, neighbor))

            else:

                shelf, position = node  # Get the shelf and position

                # Find the CSV record stored at this location
                record = books[
                    (books["Category"].str.lower() == found_category.lower()) &
                    (books["Shelf"].astype(str).str.upper() == shelf) &
                    (books["Position"].astype(str).str.upper() == position)
                ]

                if not record.empty:

                    # Get the title and author of the current book
                    current_title = str(record.iloc[0]["Title"])
                    current_author = str(record.iloc[0]["Author"])

                    # Check the author only when the title matches
                    if current_title.lower() == book.lower():

                        if current_author.lower() == author.lower():

                            found_book = record.iloc[0]  # Exact match found
                            break

                        else:
                            # Remember a matching title with a different author
                            same_title = record.iloc[0]

    # Display the result after the search is completed
    if found_book is not None:

        print("Book found!")
        print("Title:", found_book["Title"])
        print("Author:", found_book["Author"])
        print("Category:", found_book["Category"])
        print("Shelf:", found_book["Shelf"])
        print("Position:", found_book["Position"])
        return found_book

    elif same_title is not None:

        print("Book exists, but the author name does not match.")
        print("Correct author:", same_title["Author"])

    else:
        print("Book not found in", found_category)


while True:

    print("========== LIBRARY NAVIGATION SYSTEM ==========")
    print("1. Find a Book")
    print("2. Find a Category")
    print("3. Exit")

    ch=int(input("Enter your choice: "))

    if ch==1:

        book = input("Enter Book name: ")
        author = input("Enter Author name: ")
        category = input("Enter Book's Category: ")
        found_category=bfs(lib_map, category)
        if found_category is not None:
            rack = assign_rack(found_category)
        # Run DFS only if BFS successfully finds the category
            category_map = {found_category: shelves}
            found_book = dfs(category_map, books, found_category, book, author)
        if found_book is not None:
            print("Book found! Robot is going to collect it.")

    # Run robot navigation and receive the selected path.
            result = robot.navigate_to_rack(rack)

    # Display the selected path if a valid route exists.
        if result is not None:
            selected_name, selected_path, selected_cost = result
        else:
            selected_path = []
        visualization.draw_grid(
        robot.robot1.grid,
        selected_path,
        robot.robot1.start,
        robot.robot1.goal
        )
    elif ch==2:
        category =input("Enter a Category: ")

        found_category = bfs(lib_map, category)

    elif ch==3:
        print("Thank you! Exiting...")
        break
    else:
        print("You have entered an invalid option")
