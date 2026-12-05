
# ============================================================
# AI OEL PROJECT
# LIBRAMIND - INTELLIGENT LIBRARY ROBOT NAVIGATION SYSTEM
#
# Main Program
#
# This file connects all four project modules into one
# menu-driven application.
#
# Module 1: Agent and Search
# Module 2: Data and Machine Learning
# Module 3: Neural Networks and Evaluation
# Module 4: Integrated Smart Library System
# ============================================================


# ============================================================
# 1. IMPORT PROJECT MODULES
# ============================================================

# Import Module 1 for book searching and robot navigation.
import module1 as project

# Import Module 2 for dataset exploration and machine learning.
import module2 

# Import Module 3 for ANN training and model evaluation.
import module3

# Import Module 4 for integrated risk-aware robot navigation.
import module4


# ============================================================
# 2. DISPLAY MAIN MENU
# ============================================================

def display_main_menu():
    """
    Display the main menu of the LibraMind application.

    The user can select any of the four project modules
    or exit the complete application.
    """

    print("\n")
    print("=" * 60)
    print("       LIBRAMIND")
    print("  INTELLIGENT LIBRARY ROBOT NAVIGATION SYSTEM")
    print("=" * 60)

    print("\nMAIN MENU")

    print("1. Agent and Search")
    print("2. Data and Machine Learning")
    print("3. Neural Networks and Evaluation")
    print("4. Integrated Smart Library System")
    print("5. Exit")

    print("=" * 60)


# ============================================================
# 3. MAIN PROGRAM FUNCTION
# ============================================================

def main():
    """
    Run the complete LibraMind application.

    The while loop keeps the main menu running until
    the user selects the Exit option.

    Each menu choice opens its corresponding module.
    After a module finishes, control returns to this menu.
    """

    while True:

        # Display the main menu whenever the loop repeats.
        display_main_menu()

        # Get the user's menu selection.
        choice = input("\nEnter your choice: ").strip()

        # ----------------------------------------------------
        # OPTION 1: AGENT AND SEARCH
        # ----------------------------------------------------

        if choice == "1":

            print("\nOpening Module 1: Agent and Search...")

            # Open the Module 1 menu.
            project.module1_menu()

        # ----------------------------------------------------
        # OPTION 2: DATA AND MACHINE LEARNING
        # ----------------------------------------------------

        elif choice == "2":

            print("\nOpening Module 2: Data and Machine Learning...")

            # Open the Module 2 menu.
            module2.module2_menu()

        # ----------------------------------------------------
        # OPTION 3: NEURAL NETWORKS AND EVALUATION
        # ----------------------------------------------------

        elif choice == "3":

            print("\nOpening Module 3: Neural Networks and Evaluation...")

            # Open the Module 3 menu.
            module3.module3_menu()

        # ----------------------------------------------------
        # OPTION 4: INTEGRATED SMART LIBRARY SYSTEM
        # ----------------------------------------------------

        elif choice == "4":

            print("\nOpening Module 4: Integrated Smart Library System...")

            # Open the Module 4 menu.
            module4.module4_menu()

        # ----------------------------------------------------
        # OPTION 5: EXIT APPLICATION
        # ----------------------------------------------------

        elif choice == "5":

            print("\n" + "=" * 60)
            print("Thank you for using LibraMind!")
            print("Intelligent Library Robot Navigation System")
            print("Application closed successfully.")
            print("=" * 60)

            # Stop the main loop and close the application.
            break

        # ----------------------------------------------------
        # INVALID MENU SELECTION
        # ----------------------------------------------------

        else:

            print("\nInvalid choice!")
            print("Please enter a number between 1 and 5.")


# ============================================================
# 4. PROGRAM START
# ============================================================

# This condition ensures that the main function runs
# only when main.py is executed directly.

if __name__ == "__main__":

    main()
