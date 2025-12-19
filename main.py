import numpy as np
from cell import Network, plot_grid
import UHI
import copy
import os
from multiprocessing import Pool, cpu_count

# City configuration options
# Uncomment the desired city configuration

# # Guangzhou
# CITY = 'Guangzhou'
# Ta = 30.53  # Air temperature (°C)
# RadTotal = [0, 0, 0, 0, 0, 7.80, 93.2, 179.03, 289.29, 396.84, 489.53, 518.65, 461.18, 430.04, 389.56, 283.03, 181.07, 78.02, 2.53, 0, 0, 0, 0]  # Total radiation (W/m²)
# RadDiffuse = [0, 0, 0, 0, 0, 4.26, 53.03, 109.94, 178.51, 241.44, 287.12, 310.38, 309.23, 275.64, 238.52, 182.12, 107.60, 46.15, 1.59, 0, 0, 0, 0]  # Diffuse radiation (W/m²)
# Rh = 0.7232  # Relative humidity

# # Shanghai
# CITY = 'Shanghai'
# Ta = 27.61  # Air temperature (°C)
# RadTotal = [0.0, 0.0, 0.0, 0.0, 0.0, 1.333333, 63.774194, 168.129032, 284.494624, 384.709677, 516.430108, 556.236559, 560.27957, 529.688172, 476.376344, 363.107527, 260.16129, 149.591398, 43.27957, 0.0, 0.0, 0.0, 0.0, 0.0]  # Total radiation (W/m²)
# RadDiffuse = [0.0, 0.0, 0.0, 0.0, 0.0, 0.580645, 27.548387, 73.333333, 120.580645, 173.354839, 218.569892, 242.978495, 243.204301, 233.204301, 198.430108, 161.602151, 112.580645, 59.83871, 18.698925, 0.0, 0.0, 0.0, 0.0, 0.0]  # Diffuse radiation (W/m²)
# Rh = 0.7713  # Relative humidity

# Beijing (currently selected)
CITY = 'Beijing'
Ta = 25.63  # Air temperature (°C)
RadDiffuse = [0.0, 0.0, 0.0, 0.0, 0.0, 14.666667, 73.55914, 147.096774, 226.956989, 281.849462, 323.215054, 359.268817,
              363.537634, 351.677419, 325.548387, 271.709677, 199.645161, 120.408602, 47.591398, 4.967742, 0.0, 0.0,
              0.0, 0.0]  # Diffuse radiation (W/m²)
RadTotal = [0.0, 0.0, 0.0, 0.0, 0.0, 15.010753, 85.021505, 203.290323, 351.978495, 477.107527, 574.870968, 649.408602,
            652.645161, 613.537634, 547.827957, 434.27957, 289.505376, 153.698925, 51.247312, 5.010753, 0.0, 0.0, 0.0,
            0.0]  # Total radiation (W/m²)
Rh = 0.6669  # Relative humidity

# Genetic algorithm parameters
INITIAL_POPULATION = 100  # Initial number of urban configurations
POPULATION = 100  # Population size for genetic algorithm
PRESERVE = 10  # Number of top performers to preserve
XSIZE = 40  # Grid width (number of cells)
YSIZE = 40  # Grid height (number of cells)
PLOTRATIO = 4.5  # Plot ratio (building height/area ratio)
BUILDINGDENSITY = 0.4  # Initial building density (0-1)
ITERATION = 20  # Number of genetic algorithm iterations
JITTER = 0.2  # Mutation rate (0-1)
Network.CELLSIZE = 15  # Cell size in meters


def smallest_indices(arr: np.ndarray, n: int = 10) -> np.ndarray:
    """
    Get indices of the smallest n elements in a 1D array.

    Uses numpy's argpartition for efficient selection of the smallest elements.
    The result is not sorted, but provides O(n) complexity.

    Parameters:
        arr (np.ndarray): Input 1D numpy array
        n (int): Number of smallest elements to find (default: 10)

    Returns:
        np.ndarray: Array of indices for the smallest n elements
    """
    n = min(n, len(arr))
    # Use argpartition to find the indices of the smallest n elements
    smallest_indices = np.argpartition(arr, n)[:n]
    return smallest_indices


def topNArr(arr: np.ndarray, n: int) -> list[tuple[int, int]]:
    """
    Get coordinates of the top n maximum values in a 2D array.

    Uses efficient argpartition method to find the top values with O(n) complexity.
    The result is sorted in descending order of values.

    Parameters:
        arr (np.ndarray): Input 2D numpy array
        n (int): Number of maximum values to find

    Returns:
        list[tuple[int, int]]: List of (row, column) coordinates sorted by value
    """
    # Ensure n does not exceed the number of elements
    n = min(n, arr.size)

    # Flatten the array while maintaining memory view (no data copy)
    flat_arr = arr.ravel()

    # Find the indices of the top n elements using argpartition
    # Negative sign is used to find maximum values (argpartition finds minima by default)
    top_indices_flat = np.argpartition(-flat_arr, n - 1)[:n]

    # Sort the top indices by value in descending order
    top_indices_flat_sorted = top_indices_flat[np.argsort(-flat_arr[top_indices_flat])]

    # Convert flat indices to 2D coordinates
    rows, cols = np.unravel_index(top_indices_flat_sorted, arr.shape)

    # Convert to list of (row, column) tuples
    top_coords = list(zip(rows.tolist(), cols.tolist()))

    return top_coords


def calculateUHI(net: Network, t: int = 14, rng: int = 5) -> np.ndarray:
    """
    Calculate Urban Heat Island (UHI) effect for the network.

    Computes temperature distribution across the urban grid using the UHI module.
    This function creates climate and site information for each cell and calculates
    the temperature changes due to urban heat island effects.

    Parameters:
        net (Network): Network object to calculate UHI for
        t (int): Time of day (hour) for the calculation (default: 14)
        rng (int): Radius of influence for each cell (default: 5)

    Returns:
        np.ndarray: 2D array of temperature values
    """
    # Return cached temperature if already calculated
    if net.temperature is not None:
        return net.temperature

    climateSeries = []
    siteSeries = []

    # Create climate and site information for each cell
    for x in range(net.status.shape[0]):
        for y in range(net.status.shape[1]):
            # Create climate information object
            climate = UHI.ClimateInfo(
                Ta=Ta,
                RadTotal=RadTotal,
                RadDiffuse=RadDiffuse,
                Rh=Rh
            )

            # Calculate total area for the site (2*rng x 2*rng cells)
            total_area = 2 * rng * Network.CELLSIZE * 2 * rng * Network.CELLSIZE

            # Create site information object with local urban metrics
            site = UHI.SiteInfo(
                totalArea=total_area,
                bldPercentage=net.buildingDensityPOI(x, y, rng)
            )
            site.SVF = net.SVF(x, y)  # Sky View Factor
            site.plotRatio = net.plotRatioPOI(x, y, rng)  # Plot ratio

            climateSeries.append(climate)
            siteSeries.append(site)

    # Calculate temperature changes using UHI module
    tempChanges = UHI.calculate(t, climateSeries, siteSeries)

    # Uncomment for debugging: print various heat components
    # print('total', np.mean(tempChanges['total']))
    # print('shortWave', np.mean(tempChanges['shortWave']))
    # print('longWave', np.mean(tempChanges['longWave']))
    # print('vapor', np.mean(tempChanges['vapor']))
    # print('activities', np.mean(tempChanges['activities']))

    # Reshape results to match network dimensions and cache
    tempChanges = tempChanges['fixedTa'].reshape(net.status.shape)
    net.temperature = tempChanges

    return tempChanges


def jitter(net: Network, t: int = 14, rng: int = 5, changeItems: float = 0.1) -> Network:
    """
    Apply mutation to the network by swapping high-temperature cells.

    This function identifies the hottest areas in the urban grid and swaps
    building locations to potentially reduce the urban heat island effect.
    It's used as the mutation operator in the genetic algorithm.

    Parameters:
        net (Network): Network object to mutate
        t (int): Time of day for UHI calculation (default: 14)
        rng (int): Radius of influence for UHI calculation (default: 5)
        changeItems (float): Proportion of cells to change (0-1, default: 0.1)

    Returns:
        Network: Mutated network object
    """
    # Calculate UHI and get temperature distribution (excluding borders)
    tempChanges = calculateUHI(net, t=t, rng=rng)[1:-1, 1:-1]

    # Calculate number of cells to change based on proportion
    num_cells = tempChanges.shape[0] * tempChanges.shape[1]
    change_count = int(num_cells * changeItems)

    # Get coordinates of the hottest cells
    for loc in topNArr(tempChanges, change_count):
        # Adjust coordinates to include border offset
        x, y = loc[0] + 1, loc[1] + 1

        # Only process open space cells (status=0)
        if net.status[x, y] == 0:
            # Find a random building cell to swap with
            tX, tY = np.random.randint(1, net.xSize + 1), np.random.randint(1, net.ySize + 1)
            while net.status[tX, tY] == 0:
                tX, tY = np.random.randint(1, net.xSize + 1), np.random.randint(1, net.ySize + 1)

            # Swap the cells: building becomes open space and vice versa
            net.status[tX, tY] = 0
            net.status[x, y] = 1

    return net


def process_net(net: Network) -> tuple[float, Network]:
    """
    Worker function to process a network in parallel.

    This function wraps the time-consuming operations of cellular automata
    iteration and UHI calculation, making it suitable for parallel processing.

    Parameters:
        net (Network): Original network instance to process

    Returns:
        tuple[float, Network]: Mean UHI value and processed network object
    """
    # Reset temperature to ensure consistent initial state
    net.temperature = None

    # Perform cellular automata iterations until convergence
    net.iterateConverse()

    # Calculate UHI effect for the processed network
    uhi_map = calculateUHI(net, t=20)
    mean_uhi = np.mean(uhi_map[1:-1, 1:-1])

    # Return both the result and the processed network
    return mean_uhi, net


if __name__ == '__main__':
    """
    Main execution function for the urban simulation and optimization.

    This script implements a genetic algorithm to optimize urban layouts
    for minimal Urban Heat Island (UHI) effect. It uses cellular automata
    for urban growth simulation and parallel processing for efficiency.
    """
    import time

    # Record start time for performance measurement
    start_time = time.time()

    # Iterate over different plot ratios and building densities
    for pltratio in range(25, 50, 5):
        for density in range(25, 70, 5):
            # Convert integer values to floating point parameters
            PLOTRATIO = pltratio / 10.0
            BUILDINGDENSITY = density / 100.0

            # Create directory for recording results
            record_dir = f'record_{CITY}_{PLOTRATIO}_{BUILDINGDENSITY}'
            os.makedirs(record_dir, exist_ok=True)

            # Initialize population with random urban configurations
            valid_nets = []
            nets = np.array([
                Network(XSIZE, YSIZE, PLOTRATIO, BUILDINGDENSITY)
                for _ in range(INITIAL_POPULATION)
            ])

            # Set number of parallel processes to CPU core count
            num_processes = cpu_count()
            print(f"Using {num_processes} parallel processes...")

            # Run genetic algorithm iterations
            for iteration in range(ITERATION):
                # ---------------------- Parallel processing: iterateConverse + calculateUHI ----------------------
                print(f"\n=== Iteration {iteration}: Processing population in parallel ===")

                # Use multiprocessing pool for parallel computation
                with Pool(processes=num_processes) as pool:
                    results = []
                    total_nets = len(nets)

                    # Process networks while maintaining order with imap
                    for i, (mean_uhi, net_new) in enumerate(pool.imap(process_net, nets)):
                        results.append((mean_uhi, net_new))
                        print(f"\rProgress: {i + 1}/{total_nets}", end='', flush=True)

                # Separate results: UHI values and processed networks
                uhi_values = np.array([r[0] for r in results])
                nets = np.array([r[1] for r in results])  # Update population with processed networks

                # ---------------------- Selection, preservation, and mutation ----------------------
                # Select top performers based on UHI values
                top_indices = smallest_indices(uhi_values, PRESERVE)
                top_nets = nets[top_indices]
                new_nets = []

                # Process each top performer
                for idx, net in enumerate(top_nets):
                    # Save the top performing network
                    net.save(f'{record_dir}/{iteration}_{idx}.npz')

                    # Preserve the top performer in the next generation
                    new_nets.append(copy.deepcopy(net))

                    # Generate mutated offspring
                    offspring_count = int(POPULATION / PRESERVE) - 1
                    for _ in range(offspring_count):
                        temp_net = copy.deepcopy(net)
                        new_nets.append(jitter(temp_net, t=20, changeItems=JITTER))

                # Update population, truncating to target size if necessary
                nets = np.array(new_nets[:POPULATION])

                # Calculate and print iteration time
                iteration_time = time.time() - start_time
                start_time = time.time()

                # Print iteration summary
                print(
                    f"\nIteration {iteration} completed | Minimum UHI: {np.min(uhi_values):.4f} | Population size: {len(nets)}")