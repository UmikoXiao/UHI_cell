from .vapor import vaporDifference
from .shortwave import shortWaveRadDifference
from .longwave import longWaveRadDifference
from .buildings import activityDifference
from .site import SiteInfo, ClimateInfo
import rasterio as rio
import numpy as np
from .constant import defaultValues, carHeatParameters


def bar(process, msg, dig=0, printed=True):
    q = round(process * 100, dig)
    hint = f"\r[{msg}: {'*' * round(q / 2)} {'_' * (50 - round(q / 2))} {q} %]"
    if printed:
        print(hint, end="")
    return hint


def getValue(rasterSeries, xy=None, noData=None):
    """mixture input of data:
    raster,list[raster],float,list[float]
    :param rasterSeries:
    :param xy:  sample position tuple, default None for float input
    :param noData: default NonData for the raster,default None
    :returns dataSeries used for input
    """
    if isinstance(rasterSeries, rio.io.DatasetReader):
        if xy is None:
            raise ValueError("sampling position xy is None")
        a = rasterSeries.sample([xy])
        a = next(a)
        if a <= -999:
            a = noData
        return a
    elif not isinstance(rasterSeries, list) and not isinstance(rasterSeries, tuple) and not isinstance(rasterSeries, np.ndarray):
        rasterSeries=[rasterSeries]
    series = []
    for raster in rasterSeries:
        if isinstance(raster, rio.io.DatasetReader):
            if xy is None:
                raise ValueError("sampling position xy is None")
            a = raster.sample([xy])
            a = next(a)
        else:
            a = raster
        if a <= -999:
            a = noData
        series.append(a)
    return series

def calculate(t: int, climateSeries: np.ndarray[ClimateInfo], siteSeries: np.ndarray[SiteInfo], **kwargs):
    """calculate the temperature change from series of climate and site info"""

    # record data shape
    if not isinstance(climateSeries,np.ndarray):
        climateSeries = np.array(climateSeries)
    if not isinstance(siteSeries,np.ndarray):
        siteSeries = np.array(siteSeries)
    if climateSeries.shape != siteSeries.shape:
        raise ValueError("climateSeries and siteSeries must have the same shape")
    dataShape = climateSeries.shape
    climateSeries = climateSeries.flatten()
    siteSeries = siteSeries.flatten()

    # apply kwargs
    for key in defaultValues.keys():
        if key in kwargs.keys():
            defaultValues[key] = kwargs[key]
    for key in carHeatParameters.keys():
        if key in kwargs.keys():
            carHeatParameters[key] = kwargs[key]

    # initialize
    xLen = len(siteSeries)
    tempChanges = {'shortWave': np.zeros_like(siteSeries).astype(np.float16),
                   'longWave': np.zeros_like(siteSeries).astype(np.float16),
                   'vapor': np.zeros_like(siteSeries).astype(np.float16),
                   'activities': np.zeros_like(siteSeries).astype(np.float16),
                   'total': np.zeros_like(siteSeries).astype(np.float16),
                   'fixedTa': np.zeros_like(siteSeries).astype(np.float16)}

    # calculate
    for i in range(len(siteSeries)):
        tempChanges['shortWave'][i] = shortWaveRadDifference(t, climateSeries[i], siteSeries[i], **kwargs)
        tempChanges['longWave'][i] = longWaveRadDifference(t, climateSeries[i], siteSeries[i], **kwargs)
        tempChanges['vapor'][i] = vaporDifference(t, climateSeries[i], siteSeries[i], **kwargs)
        tempChanges['activities'][i] = activityDifference(t, climateSeries[i], siteSeries[i], **kwargs)
        tempChanges['total'][i] = tempChanges['shortWave'][i] + tempChanges['longWave'][i] + \
                                     tempChanges['vapor'][i] + tempChanges['activities'][i]
        tempChanges['fixedTa'][i] = tempChanges['total'][i] + climateSeries[i].Ta[t]
        bar(i / xLen, 'deltaTCalculation', 2)

    # reshape data
    for key in tempChanges.keys():
        tempChanges[key]=tempChanges[key].reshape(dataShape)
    return tempChanges


def sampleAndCalculate(t: int, reference=None, Ta=None, Velocity=None, RadTotal=None, RadDiffuse=None, Rh=None,
                       building=None, ground=None, road=None, lanscape=None, water=None,
                       SVF=None, plotRatio=None, facadeArea=None, **kwargs):
    grid = None
    tifs = {'Ta': Ta, 'Velocity': Velocity, 'RadTotal': RadTotal, 'RadDiffuse': RadDiffuse, 'Rh': Rh,
            'building': building, 'ground': ground, 'road': road, 'lanscape': lanscape, 'water': water,
            'SVF': SVF, 'plotRatio': plotRatio, 'facadeArea': facadeArea}
    if reference is not None:
        if isinstance(reference, str):
            grid = raster2Grid(reference)
        else:
            grid = reference
    for tifKeys in tifs.keys():
        if tifs[tifKeys] is not None:
            if isinstance(tifs[tifKeys], str):
                if grid is None:
                    grid = raster2Grid(tifs[tifKeys])
                tifs[tifKeys] = rio.open(tifs[tifKeys])
    if grid is None: return None
    gridSize = grid[0, 1, 0] - grid[0, 0, 0]
    print(gridSize, gridSize * gridSize)
    tempChanges = {'shortWave': np.zeros((grid.shape[0], grid.shape[1])).astype(np.float32),
                   'longWave': np.zeros((grid.shape[0], grid.shape[1])).astype(np.float32),
                   'vapor': np.zeros((grid.shape[0], grid.shape[1])).astype(np.float32),
                   'activities': np.zeros((grid.shape[0], grid.shape[1])).astype(np.float32),
                   'total': np.zeros((grid.shape[0], grid.shape[1])).astype(np.float32),
                   'fixedTa': np.zeros((grid.shape[0], grid.shape[1])).astype(np.float32)}
    for i, lines in enumerate(grid):
        _cSeries, _sSeries = [], []
        for j, xy in enumerate(lines):
            Ta = getValue(tifs['Ta'], xy, 27.0) if tifs['Ta'] is not None else None
            Velocity = getValue(tifs['Velocity'], xy, 4.0) if tifs['Velocity'] is not None else None
            RadTotal = getValue(tifs['RadTotal'], xy, 0.0) if tifs['RadTotal'] is not None else None
            RadDiffuse = getValue(tifs['RadDiffuse'], xy, 0.0) if tifs['RadDiffuse'] is not None else None
            Rh = getValue(tifs['Rh'], xy, 70) if tifs['Rh'] is not None else None

            building = getValue(tifs['building'], xy, None) if tifs['building'] is not None else None
            ground = getValue(tifs['ground'], xy, None) if tifs['ground'] is not None else None
            road = getValue(tifs['road'], xy, None) if tifs['road'] is not None else None
            lanscape = getValue(tifs['lanscape'], xy, None) if tifs['lanscape'] is not None else None
            water = getValue(tifs['water'], xy, None) if tifs['water'] is not None else None

            SVF = getValue(tifs['SVF'], xy, 0.7) if tifs['SVF'] is not None else 0.7
            plotRatio = getValue(tifs['plotRatio'], xy, 3.0) if tifs['plotRatio'] is not None else 3.0
            facadeArea = getValue(tifs['facadeArea'], xy, 0.4) if tifs['facadeArea'] is not None else 0.4

            _cSeries.append(ClimateInfo(Ta=Ta,
                                        Velocity=Velocity,
                                        RadTotal=RadTotal,
                                        RadDiffuse=RadDiffuse,
                                        Rh=Rh))

            _sSeries.append(SiteInfo(totalArea=gridSize * gridSize,
                                     bldPercentage=building,
                                     groundPercentage=ground,
                                     roadPercentage=road,
                                     landscapePercentage=lanscape,
                                     waterPercentage=water))
            _sSeries[-1].SVF = SVF
            _sSeries[-1].plotRatio = plotRatio
            _sSeries[-1].AreaFacade = facadeArea
            bar((i * len(lines) + j) / len(lines) / len(grid), "Sampling", dig=2)
        changeSeries = calculate(t, np.array([_cSeries]), np.array([_sSeries]), **kwargs)
        for key in tempChanges.keys():
            tempChanges[key][i] = changeSeries[key]

    for key in tempChanges.keys():
        tempChanges[key] = np.reshape(tempChanges[key], (grid.shape[0], grid.shape[1]))
    for tifKeys in tifs.keys():
        if tifs[tifKeys] is not None:
            if isinstance(tifs[tifKeys], rio.io.DatasetReader):
                tifs[tifKeys].close()

    return tempChanges


def raster2Grid(imgPath):
    print('Extracting grid from raster')
    img = rio.open(imgPath)
    row, col = img.shape
    xy = [[img.xy(r, c) for c in range(col)] for r in range(row)]
    img.close()
    return np.array(xy)


def grid2Raster(xy: np.ndarray, data: np.ndarray, savingPath: str):
    from rasterio.transform import Affine
    transform = Affine.translation(float(xy[0, 0, 0]), float(xy[0, 0, 1])) * Affine.scale(
        float(xy[0, 1, 0] - xy[0, 0, 0]), float(xy[0, 0, 0] - xy[0, 1, 0]))
    print(transform)
    for i, _ in enumerate(data):
        for j, _ in enumerate(data[i]):
            if data[i][j] < -100 or data[i][j] > 100:
                data[i][j] = 0
    img_new = rio.open(savingPath,
                       'w+',
                       driver='GTiff',
                       height=data.shape[0],
                       width=data.shape[1],
                       dtype=np.float32,
                       count=1,
                       transform=transform,
                       nodata=0,
                       )
    img_new.write(data, 1)
    img_new.close()
