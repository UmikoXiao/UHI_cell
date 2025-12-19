def AvgHeatTransfer(VaTMD, a=0.22, R=0.4):
    """
    Average surface heat transfer coefficient (W/m2-K)
    Following equation B.0.2-3 in JGJ 286-2013
    :param VaTMD: wind speed in specific daytime t
    :param a: roughness of the ground, 0.12 for sea, 0.16 for subUrban, 0.22 for Urban,0.30 for Central City (default: 0.22)
    :param R: relative velocity: Built Area/Open Area (default: 0.4)
    :return: Aheat transfer coefficient in specific daytime t
    """
    return 10.9 + 4.1 * referenceVelocity(VaTMD, a, R)


def referenceVelocity(VaTMD, a=0.22, R=0.4):
    """
    reference wind velocity on 1.5m height in specific daytime t
    :param
    :param VaTMD: wind speed in specific daytime t
    :param a: roughness of the ground, 0.12 for sea, 0.16 for subUrban, 0.22 for Urban,0.30 for Central City (default: 0.22)
    :param R: relative velocity: Built Area/Open Area (default: 0.4)
    :return: reference wind speed in specific daytime t
    """
    return (0.15 ** a) * VaTMD * R


def airHeatTransferCoefficient(TaTMD,VaTMD, ReferenceHeight=100, a=0.22, R=0.4)->float:
    """
    Average air heat transfer coefficient (W/m2-K)
    Following equation B.0.2-3 in JGJ 286-2013
    :param TaTMD: dry bulb temperature in specific daytime t
    :param VaTMD: wind speed in specific daytime t
    :param ReferenceHeight: reference height that where the maximum air can the heat be transferred (default: 100)
    :param a: roughness of the ground, 0.12 for sea, 0.16 for subUrban, 0.22 for Urban,0.30 for Central City (default: 0.22)
    :param R: relative velocity: Built Area/Open Area (default: 0.4)
    :return: Air heat transfer coefficient in specific daytime t
    """
    # print("general: heat transfer coff. to ground W/m2-k", AvgHeatTransfer(VaTMD, a, R))
    # print("general: heat transfer coff. to sky W/m2-k", 1.005*ReferenceHeight * (-0.0039*TaTMD+1.2822))

    return 1.005*ReferenceHeight * (-0.0039*TaTMD+1.2822) + AvgHeatTransfer(VaTMD, a, R)