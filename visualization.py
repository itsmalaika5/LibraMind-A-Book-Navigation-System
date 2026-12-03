
# Name: Malaika Arshad
# Roll Number: 2258410
# Course: Artificial Intelligence
# Module: Library Robot Navigation Visualization


# ------------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------------

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ------------------------------------------------------------
# 2. DRAW LIBRARY GRID AND ROBOT PATH
# ------------------------------------------------------------

def draw_grid(
    grid,
    path,
    start,
    goal,
    risk_category_grid=None,
    title="Library Robot Navigation"
):

    """
    Display the library grid and highlight the robot's path.

    Optional risk_category_grid displays ANN-predicted
    Low, Medium, and High risk areas.

    Existing Module 1 calls remain compatible.
    """

    # Create a figure for the visualization.
    fig, ax = plt.subplots(figsize=(9, 8))

    # Display the original movement grid.
    ax.imshow(
        grid,
        cmap="Greys",
        vmin=0,
        vmax=max(1, max(max(row) for row in grid)),
        alpha=0.9
    )

    # --------------------------------------------------------
    # 3. DISPLAY ANN RISK AREAS
    # --------------------------------------------------------

    if risk_category_grid is not None:

        # Define colors for the risk categories.
        risk_colors = {
            "Low": "green",
            "Medium": "orange",
            "High": "red"
        }

        # Visit every cell in the risk map.
        for row in range(len(risk_category_grid)):

            for column in range(len(risk_category_grid[row])):

                risk = risk_category_grid[row][column]

                # Display a transparent colored overlay.
                if risk in risk_colors:

                    ax.add_patch(
                        plt.Rectangle(
                            (column - 0.5, row - 0.5),
                            1,
                            1,
                            facecolor=risk_colors[risk],
                            alpha=0.45,
                            edgecolor="none"
                        )
                    )

    # --------------------------------------------------------
    # 4. DRAW GRID LINES
    # --------------------------------------------------------

    ax.set_xticks(range(len(grid[0])))
    ax.set_yticks(range(len(grid)))

    ax.set_xticks(
        [x - 0.5 for x in range(len(grid[0]) + 1)],
        minor=True
    )

    ax.set_yticks(
        [y - 0.5 for y in range(len(grid) + 1)],
        minor=True
    )

    ax.grid(
        which="minor",
        color="black",
        linewidth=1
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    # --------------------------------------------------------
    # 5. DRAW ROBOT PATH
    # --------------------------------------------------------

    if path and isinstance(path, list):

        rows = [position[0] for position in path]
        columns = [position[1] for position in path]

        ax.plot(
            columns,
            rows,
            color="blue",
            linewidth=3,
            marker="o",
            markersize=6,
            label="Robot Path",
            zorder=5
        )

    # --------------------------------------------------------
    # 6. MARK STARTING POSITION
    # --------------------------------------------------------

    ax.scatter(
        start[1],
        start[0],
        color="lime",
        edgecolors="black",
        s=160,
        label="Start",
        zorder=6
    )

    # --------------------------------------------------------
    # 7. MARK DESTINATION
    # --------------------------------------------------------

    ax.scatter(
        goal[1],
        goal[0],
        color="red",
        edgecolors="black",
        s=160,
        label="Destination",
        zorder=6
    )

    # --------------------------------------------------------
    # 8. CREATE RISK LEGEND
    # --------------------------------------------------------

    legend_items = [
        Patch(
            facecolor="lime",
            edgecolor="black",
            label="Start"
        ),
        Patch(
            facecolor="red",
            edgecolor="black",
            label="Destination"
        )
    ]

    if path:
        legend_items.append(
            Patch(
                facecolor="blue",
                label="Robot Path"
            )
        )

    if risk_category_grid is not None:

        legend_items.extend([
            Patch(
                facecolor="green",
                alpha=0.45,
                label="Low Risk"
            ),
            Patch(
                facecolor="orange",
                alpha=0.45,
                label="Medium Risk"
            ),
            Patch(
                facecolor="red",
                alpha=0.45,
                label="High Risk"
            )
        ])

    # Display the legend.
    ax.legend(
        handles=legend_items,
        loc="upper left",
        bbox_to_anchor=(1.02, 1)
    )

    # --------------------------------------------------------
    # 9. FINAL VISUALIZATION SETTINGS
    # --------------------------------------------------------

    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    ax.set_xticks(range(len(grid[0])))
    ax.set_yticks(range(len(grid)))

    ax.set_xlim(-0.5, len(grid[0]) - 0.5)
    ax.set_ylim(len(grid) - 0.5, -0.5)

    plt.tight_layout()

    # Display the visualization.
    plt.show()

    plt.close(fig)
