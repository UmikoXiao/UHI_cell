import numpy as np
from .site import SiteInfo, ClimateInfo
from .aT import airHeatTransferCoefficient
from .constant import carHeatParameters,qlx

def activityDifference(t, climate: ClimateInfo, site: SiteInfo, ReferenceHeight=100, a=0.22, R=0.4,
                    _carParams=None, coolingSetPoint=26, outSetPoint=34.5, inSetPoint=29.9,
                    loadCoefficient=qlx):
    if _carParams is None:
        _carParams = carHeatParameters
    carHeat = _carParams['annualDistance'] * _carParams['FE'] * _carParams['fuelDensity'] * \
              _carParams['NHC'] / 365 / 24 / 3600
    carHeat = carHeat * site.AreaRoad * _carParams['intensity']
    # print('tac: car heat intensity W/m2',carHeat / site.TotalArea)
    # print('tac: building heat intensity W/m2',HeatFlow(t, climate.Ta[t],site.TotalArea * site.plotRatio,coolingSetPoint, outSetPoint, inSetPoint,
    #                 loadCoefficient)/site.TotalArea)
    HFI = HeatFlow(t, climate.Ta[t],site.TotalArea * site.plotRatio,coolingSetPoint, outSetPoint, inSetPoint,
                    loadCoefficient)/site.TotalArea + carHeat / site.TotalArea
    aHC=airHeatTransferCoefficient(climate.Ta[t],climate.Velocity[t],ReferenceHeight,a, R)
    # print('tac: airHeatTransferCoefficient W/m2-k',aHC)
    return HFI / aHC


def HeatFlow(t, TaTMD, floorArea, coolingSetPoint=26, outSetPoint=34.5, inSetPoint=29.9,
                      loadCoefficient=qlx) -> float:
    coolingLoad = max(TaTMD - coolingSetPoint, 0)  * loadCoefficient[t]
    # print('coolingLoad', coolingLoad)
    # print('floorArea', floorArea)
    return coolingLoad * floorArea
