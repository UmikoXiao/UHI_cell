
import numpy as np
from .constant import *

class SiteInfo(object):
    __slots__ = ['TotalArea',
                 'AreaBuilding','AreaFacade','AreaRoad','AreaGround','AreaLandscape','AreaWater','AreaTreeShading',
                 'greenRoofPercentage', 'groundInfiltratePercentage',
                 'AbsoRoad','AbsoGround','AbsoLandscape','AbsoWater',
                 'vaporWater', 'vaporLandscape', 'vaporGround', 'vaporRoof',
                 'SVF','plotRatio','SDL','SDG','SRTL','SRTG','fPSA','CL','CG']

    """
    :param AreaBuilding: building occupied area (default: 40%)
    :param AreaRoad: area of road (default: 10%)
    :param AreaGround: area of ground (default: 20%)
    :param AreaLandscape: area of landscape (default: 25%)
    :param AreaWater: area of water  (default: 5%)
    :param greenRoofPercentage: area percentage of greening on the roof (default: 10%)
    :param groundInfiltratePercentage: area percentage of ground which allow infiltration (default: 50%)
    :param SVF: Average Sky View Factor in the area (default: 0.7)
    :param plotRatio: ratio of building gross floor area to total area (default: 1.2)
    
    :param AbsoRoad: absorption coefficient of road (default=0.74, concrete)
    :param AbsoGround: absorption coefficient of ground (default=0.74, concrete)
    :param AbsoLandscape: absorption coefficient of landscape (default=0.80, grass)
    :param AbsoWater: absorption coefficient of water (default=0.96)
    
    :param vaporWater: evaporation of water (kg/m3-h) (default set as series)
    :param vaporGround: evaporation of ground (kg/m3-h) (default set as series)
    :param vaporLandscape: evaporation of landscape (kg/m3-h) (default set as series)
    :param vaporRoof: evaporation of roof (kg/m3-h) (default set as series)
    
    :param SDG: Shading percentage of urban construction (default=0.1)
    :param SRTL: Transparency of lanscape (default: 0.4)
    :param SRTG: Transparency of urban construction (default: 0.2)
    :param fPSA: Shading percentage of building on the open space (default: 0.2)
    :param CL: Heat transfer coefficient of lanscape (default: 0.7)
    :param CG: Heat transfer coefficient of urban construction (default: 0.8)
    """
    def __init__(self,totalArea=1000,bldPercentage=None,roadPercentage=None,groundPercentage=None,landscapePercentage=None,waterPercentage=None):
        if not bldPercentage:
            bldPercentage=0.4
        if not landscapePercentage:
            landscapePercentage=0.3
        if not waterPercentage:
            waterPercentage=0.05
        scalePercentage = bldPercentage + landscapePercentage + waterPercentage
        if bldPercentage + landscapePercentage + waterPercentage > 0.8:
            bldPercentage *= 0.8*scalePercentage
            landscapePercentage *= 0.8 * scalePercentage
            waterPercentage *= 0.8 * scalePercentage
            roadPercentage_default = 0.05
            groundPercentage_default = 0.15
        else:
            roadPercentage_default=0.25*(1-scalePercentage)
            groundPercentage_default=0.75*(1-scalePercentage)
        if not groundPercentage:
            groundPercentage=groundPercentage_default
        if not roadPercentage:
            roadPercentage=roadPercentage_default
        sumPercentage = bldPercentage + landscapePercentage + waterPercentage + roadPercentage + groundPercentage

        self.TotalArea=totalArea
        self.AreaBuilding = self.TotalArea*bldPercentage/sumPercentage
        self.AreaRoad = self.TotalArea*roadPercentage/sumPercentage
        self.AreaGround = self.TotalArea*groundPercentage/sumPercentage
        self.AreaLandscape = self.TotalArea*landscapePercentage/sumPercentage
        self.AreaWater = self.TotalArea*waterPercentage/sumPercentage

        self.AreaTreeShading = self.AreaLandscape
        self.SVF = 0.7
        self.plotRatio=bldPercentage*3
        self.AreaFacade=0.5*self.TotalArea

        self.AbsoRoad = 0.74
        self.AbsoGround = 0.74
        self.AbsoLandscape = 0.80
        self.AbsoWater = 0.96

        # total:12.52
        self.vaporWater = defVaporWater
        # total:7.69
        self.vaporLandscape=defVaporLandscape
        # total:1.69
        self.vaporGround=defVaporGround
        # total:6.15
        self.vaporRoof = defVaporRoof

        self.greenRoofPercentage = 0.10
        self.groundInfiltratePercentage = 0.50

        self.SDL = self.AreaLandscape/self.TotalArea
        self.SDG = 0.1
        self.SRTL = 0.4
        self.SRTG = 0.2
        self.fPSA = 0.2
        self.CL = 0.7
        self.CG = 0.8

    def __str__(self):
        strs = []
        for attr in self.__slots__:
            strs.append(f"{attr} : {getattr(self, attr)}")
        return '\n'.join(strs)
class ClimateInfo(object):
    __slots__ =['RadTotal','RadDiffuse','Velocity','Ta','Rh']
    """
    All climate information should be a 24 length series of floats for each params.
    """

    def __init__(self,Ta=None,Velocity=None,RadTotal=None,RadDiffuse=None,Rh=None):
        self.RadTotal:np.ndarray[np.float32]=listObj2List(RadTotal) if RadTotal else listObj2List(defRadTotal)
        self.RadDiffuse:np.ndarray[np.float32]=listObj2List(RadDiffuse) if RadDiffuse else listObj2List(defRadDiffuse)
        self.Velocity:np.ndarray[np.float32]=listObj2List(Velocity) if Velocity else listObj2List(defVelocity)
        self.Ta:np.ndarray[np.float32]=listObj2List(Ta) if Ta else listObj2List(defTa)
        self.Rh:np.ndarray[np.float32]=listObj2List(Rh) if Rh else listObj2List(defRh)

    def __str__(self):
        strs = []
        for attr in self.__slots__:
            strs.append(f"{attr} : {getattr(self, attr)}")
        return '\n'.join(strs)

def listObj2List(listObj):
    if not isinstance(listObj,list) or not isinstance(listObj,np.ndarray):
        listObj = [listObj]
    while len(listObj)<24:
        listObj=np.append(listObj,listObj[-1])
    return np.array(listObj).astype(np.float32)

