from typing import Optional, Tuple, Dict, Any, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colorbar import Colorbar  # Correct import of Colorbar class

# Global variables to store figure objects
_fig = None
_ax = None
_img = None
_outer_border_drawn = False  # Flag to mark if outer border has been drawn


class Network:
    """
    A cellular automata model for urban fabric simulation.

    This class represents an urban network grid where each cell can be either
    a building (status=1) or open space (status=0). The model simulates urban
    growth and development using cellular automata rules and calculates
    various urban metrics including Sky View Factor (SVF) and temperature.

    Block size: 50m x 50m

    Attributes:
        xSize (int): Width of the grid (number of cells)
        ySize (int): Height of the grid (number of cells)
        plotRatio (float): Plot ratio (building height/area ratio)
        buildingDensity (float): Building density (0-1)
        status (np.ndarray): 2D array representing cell status (0=open, 1=building)
        height (np.ndarray): 2D array representing building heights
        s2Result (np.ndarray): 2D array for pathfinding results
        temperature (np.ndarray): 2D array for temperature distribution
    """
    __slots__ = ('xSize', 'ySize', 'plotRatio', 'buildingDensity',
                 'status', 'height', 's2Result', "temperature"
                 )
    S1_THRESHOLD = 1
    CELLSIZE = 50

    def __init__(self, xSize, ySize, plotRatio, buildingDensity):
        """
        Initialize a new Network instance.

        Parameters:
            xSize (int): Width of the grid
            ySize (int): Height of the grid
            plotRatio (float): Plot ratio parameter
            buildingDensity (float): Initial building density (0-1)
        """
        self.xSize = xSize
        self.ySize = ySize
        self.plotRatio = plotRatio
        self.buildingDensity = buildingDensity
        self.status = np.zeros([xSize + 2, ySize + 2])
        self.s2Result = np.zeros([xSize + 2, ySize + 2])
        self.height = np.zeros([xSize + 2, ySize + 2])
        self.temperature = None

        # Initialize grid with random buildings based on density
        for i in range(xSize):
            for j in range(ySize):
                self.status[i + 1][j + 1] = np.random.binomial(1, self.buildingDensity)
                self.height[i + 1][j + 1] = plotRatio / buildingDensity

    def save(self, path):
        """
        Save the network state to a file.

        Parameters:
            path (str): File path to save the network
        """
        data = {
            "xSize": self.xSize,
            "ySize": self.ySize,
            "plotRatio": self.plotRatio,
            "buildingDensity": self.buildingDensity,
            "status": self.status,
            "height": self.height,
            "s2Result": self.s2Result,
            "temperature": self.temperature
        }
        np.savez(path, **data)

    @classmethod
    def load(cls, path):
        """
        Load a network state from a file.

        Parameters:
            path (str): File path to load the network from

        Returns:
            Network: Loaded network instance
        """
        with np.load(path) as loaded_data:
            data = dict(loaded_data.items())
            net = cls(data["xSize"], data["ySize"], data["plotRatio"], data["buildingDensity"])
            net.status = data["status"]
            net.height = data["height"]
            net.s2Result = data["s2Result"]
            net.temperature = data["temperature"]
            return net

    def clip(self, x, y, xRange, yRange, target='status'):
        """
        Extract a subgrid from the network centered at (x,y).

        Parameters:
            x (int): Center x coordinate
            y (int): Center y coordinate
            xRange (int): Range in x direction
            yRange (int): Range in y direction
            target (str): Target attribute to clip ('status' or 'height')

        Returns:
            np.ndarray: Clipped subgrid
        """
        target_array = self.status if target == 'status' else self.height
        clipResult = []

        # Calculate boundaries with proper clipping
        x_start = max(0, x - xRange)
        x_end = min(self.xSize + 2, x + xRange + 1)
        y_start = max(0, y - yRange)
        y_end = min(self.ySize + 2, y + yRange + 1)

        for i in range(x_start, x_end):
            clipResultX = []
            for j in range(y_start, y_end):
                clipResultX.append(target_array[i][j])
            clipResult.append(clipResultX)

        return np.array(clipResult)

    def plotRatioPOI(self, x, y, rng):
        """
        Calculate Plot Ratio of Interest at position (x,y).

        Plot Ratio is defined as the total building floor area divided by the total land area.

        Parameters:
            x (int): x coordinate
            y (int): y coordinate
            rng (int): Radius of interest

        Returns:
            float: Plot ratio value
        """
        height = self.clip(x, y, rng, rng, 'height')
        status = self.clip(x, y, rng, rng, 'status')
        totalArea = status.shape[0] * status.shape[1]
        totalGFA = 0.0

        for i in range(status.shape[0]):
            for j in range(status.shape[1]):
                totalGFA += status[i, j] * height[i, j]

        return totalGFA / totalArea

    def buildingDensityPOI(self, x, y, rng):
        """
        Calculate Building Density of Interest at position (x,y).

        Building Density is defined as the ratio of built-up area to total area.

        Parameters:
            x (int): x coordinate
            y (int): y coordinate
            rng (int): Radius of interest

        Returns:
            float: Building density value (0-1)
        """
        status = self.clip(x, y, rng, rng, 'status')
        totalArea = status.shape[0] * status.shape[1]
        return np.sum(status) / totalArea

    def SVF(self, x, y):
        """
        Calculate Sky View Factor (SVF) at position (x,y).

        SVF is the fraction of the sky visible from a point, calculated by
        considering multiple view directions and obstacles.

        Parameters:
            x (int): x coordinate
            y (int): y coordinate

        Returns:
            float: Sky View Factor value (0-1)
        """

        def validPOI(i, j):
            """ Check if a point is within valid grid boundaries. """
            return 0 < i < self.xSize + 1 and 0 < j < self.ySize + 1

        # Define multiple view lines in different directions
        lines = [[[x - 1, y, 1], [x - 2, y, 3]],
                 [[x - 1, y, 1], [x - 2, y + 1, 3]],
                 [[x - 1, y, 1], [x - 2, y - 1, 3]],
                 [[x - 1, y + 1, 1.41], [x - 2, y + 2, 4.23]],
                 [[x, y + 1, 1], [x, y + 1, 3]],
                 [[x, y + 1, 1], [x - 1, y + 2, 3]],
                 [[x, y + 1, 1], [x + 1, y + 2, 3]],
                 [[x + 1, y + 1, 1.41], [x + 2, y + 2, 4.23]],
                 [[x + 1, y, 1], [x + 2, y, 3]],
                 [[x + 1, y, 1], [x + 2, y + 1, 3]],
                 [[x + 1, y, 1], [x + 2, y - 1, 3]],
                 [[x + 1, y - 1, 1.41], [x + 2, y - 2, 4.23]],
                 [[x, y - 1, 1], [x, y - 1, 3]],
                 [[x, y - 1, 1], [x - 1, y - 2, 3]],
                 [[x, y - 1, 1], [x + 1, y - 2, 3]],
                 [[x - 1, y - 1, 1.41], [x - 2, y - 2, 4.23]],
                 ]

        svfs = []
        for line in lines:
            svf_line = [1.0]
            for point in line:
                if validPOI(point[0], point[1]):
                    distance = point[2] * self.CELLSIZE / 2
                    height = self.height[point[0]][point[1]] * 4.5
                    svf_line.append(np.arctan(height / distance) / (np.pi / 2))
            svfs.append(np.min(svf_line))

        return np.mean(svfs)

    def calculateHeight(self):
        """
        Calculate building heights based on plot ratio constraints.

        This method adjusts building heights to maintain the specified
        plot ratio while considering local density variations.

        Returns:
            np.ndarray: Updated height array
        """
        xarr = np.arange(self.xSize + 2)
        yarr = np.arange(self.ySize + 2)
        np.random.shuffle(xarr)
        np.random.shuffle(yarr)

        # Initialize heights based on global plot ratio
        for x in xarr:
            for y in yarr:
                self.height[x, y] = self.plotRatio / self.buildingDensity

        # Adjust heights based on local plot ratio
        for x in xarr:
            for y in yarr:
                locPlt = self.plotRatioPOI(x, y, 5)
                if locPlt == 0 or np.isnan(locPlt) or np.isinf(locPlt):
                    newHeight = self.plotRatio / self.buildingDensity
                else:
                    newHeight = self.height[x, y] * self.plotRatio / locPlt

                self.height[x, y] = newHeight
        return self.height

    def has_path(self, x1, y1):
        """
        Check if there is a path from (x1,y1) to any boundary cell.

        Uses depth-first search to determine connectivity to the grid boundaries.

        Parameters:
            x1 (int): Start x coordinate
            y1 (int): Start y coordinate

        Returns:
            bool: True if path exists, False otherwise
        """
        # Get array dimensions
        n1, n2 = self.status.shape

        # If already marked as connected, return True
        if self.s2Result[x1][y1]:
            return True

        # Create visited array to prevent cycles
        visited = [[False for _ in range(n2)] for _ in range(n1)]

        def dfs(x, y, depth=100):
            """ Depth-first search helper function. """
            # Limit search depth to prevent infinite recursion
            if depth == 0:
                return False
            if self.s2Result[x][y]:
                return True

            # Check if current position is valid
            if x < 0 or x >= n1 or y < 0 or y >= n2 or self.status[x][y] == 1 or visited[x][y]:
                return False

            # Mark as visited
            visited[x][y] = True

            # Try all four directions
            directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            for dx, dy in directions:
                if dfs(x + dx, y + dy, depth - 1):
                    return True

            return False

        # Start DFS from initial position
        return dfs(x1, y1)

    def test_s1(self, x, y):
        """
        Test cellular automata rule S1: Isolated building test.

        Checks if a building cell has fewer neighbors than the threshold.

        Parameters:
            x (int): x coordinate
            y (int): y coordinate

        Returns:
            bool: True if cell needs to be moved, False otherwise
        """
        # Skip boundary cells
        if x * y == 0 or (x - self.xSize - 1) * (y - self.ySize - 1) == 0:
            return False

        # Only apply to building cells
        if self.status[x][y] == 0:
            return False

        # Calculate number of adjacent building neighbors
        activate = (self.status[x - 1][y] +
                    self.status[x][y - 1] + self.status[x][y + 1] +
                    self.status[x + 1][y])

        # If fewer neighbors than threshold, needs to be moved
        if activate < self.S1_THRESHOLD:
            return True
        return False

    def test_s2(self, x, y):
        """
        Test cellular automata rule S2: Isolated open space test.

        Checks if an open space cell is disconnected from boundaries.

        Parameters:
            x (int): x coordinate
            y (int): y coordinate

        Returns:
            bool: True if cell needs to be moved, False otherwise
        """
        # Skip boundary cells
        if x * y == 0 or (x - self.xSize - 1) * (y - self.ySize - 1) == 0:
            return False

        # Only apply to open space cells
        if self.status[x][y] == 1:
            return False

        # Check if connected to any already connected neighbor
        if self.s2Result[x - 1][y] == 1:
            self.s2Result[x][y] = 1
            return False
        if self.s2Result[x + 1][y] == 1:
            self.s2Result[x][y] = 1
            return False
        if self.s2Result[x][y - 1] == 1:
            self.s2Result[x][y] = 1
            return False
        if self.s2Result[x][y + 1] == 1:
            self.s2Result[x][y] = 1
            return False

        # Check path connectivity if not connected to known cells
        if self.has_path(x, y):
            self.s2Result[x][y] = 1
            return False
        return True

    def move(self, x, y):
        """
        Move a cell to a neighboring cell of opposite type.

        Swaps the status of a cell with a randomly chosen neighbor of opposite type.

        Parameters:
            x (int): x coordinate
            y (int): y coordinate

        Returns:
            tuple: Coordinates of the target cell, or None if no move possible
        """
        # Skip boundary cells
        if x * y == 0 or (x - self.xSize - 1) * (y - self.ySize - 1) == 0:
            return None

        # Find neighbors of opposite type
        neighbors = []
        if x - 1 > 0:
            neighbors.append([x - 1, y])
        if x + 1 < self.xSize + 1:
            neighbors.append([x + 1, y])
        if y - 1 > 0:
            neighbors.append([x, y - 1])
        if y + 1 < self.ySize + 1:
            neighbors.append([x, y + 1])

        # Filter neighbors of opposite type
        neighbors = [nei for nei in neighbors if self.status[nei[0]][nei[1]] != self.status[x][y]]
        if len(neighbors) == 0:
            return None

        # Randomly select a target neighbor
        target = neighbors[np.random.choice(len(neighbors))]

        # Swap the cells
        temp = self.status[x][y]
        self.status[x][y] = self.status[target[0]][target[1]]
        self.status[target[0]][target[1]] = temp

        return target

    def initS2Grid(self):
        """
        Initialize the S2 result grid with boundary cells marked as connected.

        Boundary cells are always considered connected to the outside.
        """
        self.s2Result = np.zeros([self.xSize + 2, self.ySize + 2])

        # Mark all boundary cells as connected
        for i in range(self.xSize + 2):
            self.s2Result[i][0] = 1
            self.s2Result[i][self.ySize + 1] = 1
        for j in range(self.ySize + 2):
            self.s2Result[0][j] = 1
            self.s2Result[self.xSize + 1][j] = 1

    def iterate(self):
        """
        Perform one iteration of the cellular automata simulation.

        Applies the S1 and S2 rules to move cells and improve urban structure.

        Returns:
            int: Number of changes made in this iteration
        """
        self.initS2Grid()
        changes = 0

        # Randomize cell processing order
        xarr = np.arange(self.xSize + 2)
        yarr = np.arange(self.ySize + 2)
        np.random.shuffle(xarr)
        np.random.shuffle(yarr)

        # Apply rules to each cell
        for i in xarr:
            for j in yarr:
                if self.test_s1(i, j):
                    changes += 1
                    self.move(i, j)
                if self.test_s2(i, j):
                    changes += 1
                    self.move(i, j)

        return changes

    def iterateConverse(self, maxIterate=100):
        """
        Run the cellular automata until convergence or max iterations.

        Continuously applies the cellular automata rules until no more changes
        occur or the maximum number of iterations is reached.

        Parameters:
            maxIterate (int): Maximum number of iterations
        """
        for iteration in range(maxIterate):
            changes = self.iterate()
            if changes == 0 or iteration == maxIterate - 1:
                self.calculateHeight()
                break

    def plot_(self,
              height_min: Optional[float] = None,
              height_max: Optional[float] = None,
              temp_min: Optional[float] = None,
              temp_max: Optional[float] = None,
              ax: Optional[plt.Axes] = None,
              interpolation: str = 'none',
              **kwargs: Dict[str, Any]
              ) -> plt.Axes:
        """
        Plot grid heatmap without any text or colorbars.

        Construction land (status=1) shows height (grayscale),
        vacant land (status=0) shows temperature (RdYlBu_r colormap).

        Parameters:
            height_min (float, optional): Minimum value for height scale
            height_max (float, optional): Maximum value for height scale
            temp_min (float, optional): Minimum value for temperature scale
            temp_max (float, optional): Maximum value for temperature scale
            ax (plt.Axes, optional): Matplotlib Axes object to plot on
            interpolation (str): Interpolation method for imshow
            **kwargs: Additional parameters for imshow

        Returns:
            plt.Axes: Matplotlib Axes object with plotted grid
        """
        # Data validation
        for attr in ['status', 'height', 'temperature']:
            arr = getattr(self, attr)
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"{attr} must be numpy.ndarray, got {type(arr)}")
            if arr.ndim != 2:
                raise ValueError(f"{attr} must be 2D array, got {arr.ndim}D")

        if not (self.status.shape == self.height.shape == self.temperature.shape):
            raise ValueError(
                f"status, height, temperature must have the same shape: "
                f"status={self.status.shape}, height={self.height.shape}, temperature={self.temperature.shape}"
            )

        if not np.all(np.isin(self.status, [0, 1])):
            invalid_vals = np.unique(self.status[~np.isin(self.status, [0, 1])])
            print(f"Warning: status contains non-0/1 values {invalid_vals}, these grids will be masked")

        # Filter valid data and calculate default min/max
        construction_mask = self.status == 1
        height_valid = self.height[construction_mask]
        vacant_mask = self.status == 0
        temp_valid = self.temperature[vacant_mask]

        # Handle height range
        if height_min is None:
            height_min = height_valid.min() if len(height_valid) > 0 else 0.0
        if height_max is None:
            height_max = height_valid.max() if len(height_valid) > 0 else 1.0

        # Handle temperature range
        if temp_min is None:
            temp_min = temp_valid.min() if len(temp_valid) > 0 else 0.0
        if temp_max is None:
            temp_max = temp_valid.max() if len(temp_valid) > 0 else 1.0

        # Create masked arrays
        height_masked = np.ma.masked_where(~construction_mask, self.height)
        temp_masked = np.ma.masked_where(~vacant_mask, self.temperature)

        # Plot height (grayscale for construction land)
        ax.imshow(
            height_masked,
            cmap=plt.cm.gray,
            vmin=height_min,
            vmax=height_max,
            interpolation=interpolation,
            **kwargs
        )

        # Plot temperature (RdYlBu_r for vacant land)
        ax.imshow(
            temp_masked,
            cmap=plt.cm.RdYlBu_r,
            vmin=temp_min,
            vmax=temp_max,
            interpolation=interpolation,
            **kwargs
        )

        # Remove all default text elements
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(labelbottom=False, labelleft=False)

        return ax

    @staticmethod
    def plot_multiple_nets(
            nets: List['Network'],
            titles: Optional[List[str]] = None,
            height_min: Optional[float] = None,
            height_max: Optional[float] = None,
            temp_min: Optional[float] = None,
            temp_max: Optional[float] = None,
            figsize: Optional[Tuple[float, float]] = None,
            subplot_spacing: Tuple[float, float] = (1.0, 1.0),
            title_fontsize: int = 12,
            title_pad: int = 10,
            interpolation: str = 'none',
            **kwargs: Dict[str, Any]
    ) -> plt.Figure:
        """
        Plot multiple Network objects in 3-row horizontal layout.

        Supports custom titles for each subplot and consistent scaling across all plots.

        Parameters:
            nets (List[Network]): List of Network objects (length must be multiple of 3)
            titles (List[str], optional): List of strings for subplot titles
            height_min (float, optional): Global minimum value for height scale
            height_max (float, optional): Global maximum value for height scale
            temp_min (float, optional): Global minimum value for temperature scale
            temp_max (float, optional): Global maximum value for temperature scale
            figsize (Tuple[float, float], optional): Figure size
            subplot_spacing (Tuple[float, float]): Subplot spacing (hspace, wspace)
            title_fontsize (int): Font size of subplot titles
            title_pad (int): Padding between title and subplot
            interpolation (str): Interpolation method for imshow
            **kwargs: Additional parameters for imshow

        Returns:
            plt.Figure: Matplotlib Figure object
        """
        # Validate input nets
        if not isinstance(nets, list) or len(nets) == 0:
            raise ValueError("nets must be a non-empty list of Network objects")
        if len(nets) % 3 != 0:
            raise ValueError(f"Number of nets must be multiple of 3, got {len(nets)}")
        for idx, net in enumerate(nets):
            if not isinstance(net, Network):
                raise TypeError(f"nets[{idx}] must be Network object, got {type(net)}")

        # Validate titles (if provided)
        if titles is not None:
            if not isinstance(titles, list):
                raise TypeError("titles must be a list of strings if provided")
            if len(titles) != len(nets):
                raise ValueError(
                    f"Length of titles ({len(titles)}) must match number of nets ({len(nets)})"
                )
            for idx, title in enumerate(titles):
                if not isinstance(title, str):
                    raise TypeError(f"titles[{idx}] must be string, got {type(title)}")

        # Calculate layout: 3 rows, columns = total nets // 3
        n_rows = 3
        n_cols = len(nets) // n_rows

        # Set default figsize if not provided
        if figsize is None:
            figsize = (6 * n_cols, 18)

        # Validate subplot_spacing
        if not isinstance(subplot_spacing, tuple) or len(subplot_spacing) != 2:
            raise ValueError("subplot_spacing must be a tuple of (hspace, wspace)")

        # Create figure and subplots with custom spacing
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=figsize,
            squeeze=False,
            gridspec_kw={'hspace': subplot_spacing[0], 'wspace': subplot_spacing[1]}
        )
        axes = axes.flatten()  # Flatten to 1D array for easy indexing

        # Calculate global min/max if not provided
        if height_min is None or height_max is None:
            all_height_valid = []
            for net in nets:
                construction_mask = net.status == 1
                all_height_valid.extend(net.height[construction_mask].tolist())
            all_height_valid = np.array(all_height_valid)
            if height_min is None:
                height_min = all_height_valid.min() if len(all_height_valid) > 0 else 0.0
            if height_max is None:
                height_max = all_height_valid.max() if len(all_height_valid) > 0 else 1.0

        if temp_min is None or temp_max is None:
            all_temp_valid = []
            for net in nets:
                vacant_mask = net.status == 0
                all_temp_valid.extend(net.temperature[vacant_mask].tolist())
            all_temp_valid = np.array(all_temp_valid)
            if temp_min is None:
                temp_min = all_temp_valid.min() if len(all_temp_valid) > 0 else 0.0
            if temp_max is None:
                temp_max = all_temp_valid.max() if len(all_temp_valid) > 0 else 1.0

        # Plot each net and set title
        for idx, (net, ax) in enumerate(zip(nets, axes)):
            net.plot_(
                height_min=height_min,
                height_max=height_max,
                temp_min=temp_min,
                temp_max=temp_max,
                ax=ax,
                interpolation=interpolation,
                **kwargs
            )
            # Set subplot title if provided
            if titles is not None:
                ax.set_title(
                    titles[idx],
                    fontsize=title_fontsize,
                    pad=title_pad,
                    wrap=True
                )

        return fig

    @staticmethod
    def plot_multiple_nets_in_line(
            nets: List['Network'],
            titles: Optional[List[str]] = None,
            height_min: Optional[float] = None,
            height_max: Optional[float] = None,
            temp_min: Optional[float] = None,
            temp_max: Optional[float] = None,
            figsize: Optional[Tuple[float, float]] = None,
            subplot_spacing: float = 1.0,
            title_fontsize: int = 12,
            title_pad: int = 10,
            interpolation: str = 'none',
            **kwargs: Dict[str, Any]
    ) -> plt.Figure:
        """
        Plot multiple Network objects in a single row.

        Supports custom titles for each subplot and consistent scaling across all plots.

        Parameters:
            nets (List[Network]): List of Network objects
            titles (List[str], optional): List of strings for subplot titles
            height_min (float, optional): Global minimum value for height scale
            height_max (float, optional): Global maximum value for height scale
            temp_min (float, optional): Global minimum value for temperature scale
            temp_max (float, optional): Global maximum value for temperature scale
            figsize (Tuple[float, float], optional): Figure size
            subplot_spacing (float): Horizontal spacing between subplots
            title_fontsize (int): Font size of subplot titles
            title_pad (int): Padding between title and subplot
            interpolation (str): Interpolation method for imshow
            **kwargs: Additional parameters for imshow

        Returns:
            plt.Figure: Matplotlib Figure object
        """
        # Validate input nets
        if not isinstance(nets, list) or len(nets) == 0:
            raise ValueError("nets must be a non-empty list of Network objects")
        for idx, net in enumerate(nets):
            if not isinstance(net, Network):
                raise TypeError(f"nets[{idx}] must be Network object, got {type(net)}")

        # Validate titles (if provided)
        if titles is not None:
            if not isinstance(titles, list):
                raise TypeError("titles must be a list of strings if provided")
            if len(titles) != len(nets):
                raise ValueError(
                    f"Length of titles ({len(titles)}) must match number of nets ({len(nets)})"
                )
            for idx, title in enumerate(titles):
                if not isinstance(title, str):
                    raise TypeError(f"titles[{idx}] must be string, got {type(title)}")

        # Layout: Fixed 1 row, columns = number of nets
        n_rows = 1
        n_cols = len(nets)

        # Set default figsize if not provided
        if figsize is None:
            figsize = (6 * n_cols, 6)

        # Create figure and single-row subplots with horizontal spacing
        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=figsize,
            squeeze=False,
            gridspec_kw={'wspace': subplot_spacing, 'hspace': 0.0}
        )
        axes = axes.flatten()  # Flatten to 1D array for easy indexing

        # Calculate global min/max if not provided
        if height_min is None or height_max is None:
            all_height_valid = []
            for net in nets:
                construction_mask = net.status == 1
                all_height_valid.extend(net.height[construction_mask].tolist())
            all_height_valid = np.array(all_height_valid)
            if height_min is None:
                height_min = all_height_valid.min() if len(all_height_valid) > 0 else 0.0
            if height_max is None:
                height_max = all_height_valid.max() if len(all_height_valid) > 0 else 1.0

        if temp_min is None or temp_max is None:
            all_temp_valid = []
            for net in nets:
                vacant_mask = net.status == 0
                all_temp_valid.extend(net.temperature[vacant_mask].tolist())
            all_temp_valid = np.array(all_temp_valid)
            if temp_min is None:
                temp_min = all_temp_valid.min() if len(all_temp_valid) > 0 else 0.0
            if temp_max is None:
                temp_max = all_temp_valid.max() if len(all_temp_valid) > 0 else 1.0

        # Plot each net in single row
        for idx, (net, ax) in enumerate(zip(nets, axes)):
            net.plot_(
                height_min=height_min,
                height_max=height_max,
                temp_min=temp_min,
                temp_max=temp_max,
                ax=ax,
                interpolation=interpolation,
                **kwargs
            )
            # Set subplot title if provided
            if titles is not None:
                ax.set_title(
                    titles[idx],
                    fontsize=title_fontsize,
                    pad=title_pad,
                    wrap=True
                )

        return fig


def plot_grid(grid):
    """
    Dynamically plot a 0/1 grid with red outer border.

    - 0 (walkable) is white, 1 (obstacle) is black
    - Only draws the outermost red border once
    - Updates image on subsequent calls without redrawing border

    Parameters:
        grid (np.ndarray): 2D array of 0s and 1s to plot
    """
    global _fig, _ax, _img, _outer_border_drawn

    # Data processing
    grid = (255 * (1 - grid / np.max(grid)))
    n1, n2 = grid.shape  # n1: rows, n2: columns

    # First call: initialize figure and image
    if _fig is None or _ax is None or _img is None:
        plt.ion()  # Turn on interactive mode
        _fig, _ax = plt.subplots(figsize=(8, 6))
        # Plot initial image (zorder=1 ensures it's below the border)
        _img = _ax.imshow(grid, cmap='gray', vmin=0, vmax=255, zorder=1)
        _ax.axis('off')  # Turn off axes, only keep outer border
        _fig.tight_layout()

    # Draw red outer border (only once on first call)
    if not _outer_border_drawn:
        # Left border: x=0 (left edge of leftmost column)
        _ax.axvline(x=-0.5, color='red', linewidth=2, zorder=2)
        # Right border: x=n2 (right edge of rightmost column)
        _ax.axvline(x=n2 - 0.5, color='red', linewidth=2, zorder=2)
        # Top border: y=0 (top edge of topmost row)
        _ax.axhline(y=-0.5, color='red', linewidth=2, zorder=2)
        # Bottom border: y=n1 (bottom edge of bottommost row)
        _ax.axhline(y=n1 - 0.5, color='red', linewidth=2, zorder=2)
        _outer_border_drawn = True  # Mark border as drawn

    # Subsequent calls: only update image data
    else:
        _img.set_data(grid)

    # Refresh display
    _fig.canvas.draw()
    _fig.canvas.flush_events()


if __name__ == "__main__":
    """ Example usage of the Network class for visualization. """
    nets = []
    baseTa = {'Beijing': 25.63, 'Shanghai': 27.61, 'Guangzhou': 30.53}

    # Load networks from different cities and iterations
    for iteration in [0, 1, 5, 10, 15]:
        for city in ['Beijing', 'Shanghai', 'Guangzhou']:
            net = Network.load(f"multi/record_{city}_3.0_0.4/{iteration}_0.npz")
            nets.append(net)

    # Plot multiple networks in a 3-row layout
    Network.plot_multiple_nets(nets,
                               subplot_spacing=(.2, .2),
                               height_max=20,
                               temp_max=10)
    plt.show()