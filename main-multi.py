import numpy as np
from cell import Network,plot_grid
import UHI
import copy,os
from multiprocessing import Pool, cpu_count
import csv

# # Guangzhou
# CITY='Guangzhou'
# Ta=30.53
# RadTotal = [0,0,0,0,0,7.80,93.2,179.03,289.29,396.84,489.53,518.65,461.18,430.04,389.56,283.03,181.07,78.02,2.53,0,0,0,0]
# RadDiffuse = [0,0,0,0,0,4.26,53.03,109.94,178.51,241.44,287.12,310.38,309.23,275.64,238.52,182.12,107.60,46.15,1.59,0,0,0,0]
# Rh=0.7232

# Shanghai
CITY='Shanghai'
Ta=27.61
RadTotal = [0.0, 0.0, 0.0, 0.0, 0.0, 1.333333, 63.774194, 168.129032, 284.494624, 384.709677, 516.430108, 556.236559, 560.27957, 529.688172, 476.376344, 363.107527, 260.16129, 149.591398, 43.27957, 0.0, 0.0, 0.0, 0.0, 0.0]
RadDiffuse = [0.0, 0.0, 0.0, 0.0, 0.0, 0.580645, 27.548387, 73.333333, 120.580645, 173.354839, 218.569892, 242.978495, 243.204301, 233.204301, 198.430108, 161.602151, 112.580645, 59.83871, 18.698925, 0.0, 0.0, 0.0, 0.0, 0.0]
Rh=0.7713

# Beijing
# CITY='Beijing'
# Ta=25.63
# RadDiffuse = [0.0, 0.0, 0.0, 0.0, 0.0, 14.666667, 73.55914, 147.096774, 226.956989, 281.849462, 323.215054, 359.268817, 363.537634, 351.677419, 325.548387, 271.709677, 199.645161, 120.408602, 47.591398, 4.967742, 0.0, 0.0, 0.0, 0.0]
# RadTotal = [0.0, 0.0, 0.0, 0.0, 0.0, 15.010753, 85.021505, 203.290323, 351.978495, 477.107527, 574.870968, 649.408602, 652.645161, 613.537634, 547.827957, 434.27957, 289.505376, 153.698925, 51.247312, 5.010753, 0.0, 0.0, 0.0, 0.0]
# Rh=0.6669

INITIAL_POPULATION = 100
POPULATION = 100
PRESERVE = 10
XSIZE = 40
YSIZE = 40
PLOTRATIO = 4.5
BUILDINGDENSITY = 0.4
ITERATION = 20
JITTER = 0.2
Network.CELLSIZE=15


def smallest_indices(arr: np.ndarray, n=10) -> np.ndarray:
    n = min(n, len(arr))
    smallest_indices = np.argpartition(arr, n)[:n]
    return smallest_indices


def topNArr(arr: np.ndarray, n: int) -> list[tuple[int, int]]:
    n = min(n, arr.size)
    flat_arr = arr.ravel()
    top_indices_flat = np.argpartition(-flat_arr, n - 1)[:n]
    top_indices_flat_sorted = top_indices_flat[np.argsort(-flat_arr[top_indices_flat])]
    rows, cols = np.unravel_index(top_indices_flat_sorted, arr.shape)
    top_coords = list(zip(rows.tolist(), cols.tolist()))
    return top_coords


def calculateUHI(net: Network, t=14, rng=5):
    if net.temperature is not None:
        return net.temperature
    climateSeries = []
    siteSeries = []
    for x in range(net.status.shape[0]):
        for y in range(net.status.shape[1]):
            climate = UHI.ClimateInfo(
                Ta=Ta,
                RadTotal=RadTotal,
                RadDiffuse=RadDiffuse,
                Rh=Rh
            )
            bldDensity = net.buildingDensityPOI(x, y, rng)
            svf = net.SVF(x, y)
            # 新增：检查site参数是否合法
            if not (0 <= bldDensity <= 1.0):
                print(f"警告：位置({x},{y})的建筑密度异常：{bldDensity}")
                bldDensity = np.clip(bldDensity, 0.0, 1.0)  # 限制在合理范围
            if not (0 <= svf <= 1):
                print(f"警告：位置({x},{y})的SVF异常：{svf}")
                svf = np.clip(svf, 0, 1.0)  # SVF（天空可见因子）应在0-1之间
            site = UHI.SiteInfo(
                totalArea=2 * rng * Network.CELLSIZE * 2 * rng * Network.CELLSIZE,
                bldPercentage=bldDensity
            )
            site.SVF = svf
            site.plotRatio = net.plotRatioPOI(x, y, rng)

            climateSeries.append(climate)
            siteSeries.append(site)

    tempChanges = UHI.calculate(t, climateSeries, siteSeries)
    tempChanges = tempChanges['total'].reshape(net.status.shape)

    # 新增：检测并处理温度变化中的异常值
    if np.any(np.isinf(tempChanges)):
        print(f"警告：迭代中出现无穷大温度值，已替换为0")
        tempChanges[np.isinf(tempChanges)] = 0
    if np.any(np.isnan(tempChanges)):
        print(f"警告：迭代中出现NaN温度值，已替换为0")
        tempChanges[np.isnan(tempChanges)] = 0
    # 限制温度变化在合理范围（根据实际业务调整，这里假设±50）
    tempChanges = np.clip(tempChanges, -50, 50)

    net.temperature = tempChanges
    return tempChanges


def jitter(net: Network, t=14, rng=5, changeItems=0.1):
    tempChanges = calculateUHI(net, t=t, rng=rng)[1:-1, 1:-1]
    changeItems = int(tempChanges.shape[0] * tempChanges.shape[1] * changeItems)
    for loc in topNArr(tempChanges, changeItems):
        x, y = loc[0] + 1, loc[1] + 1
        if net.status[x, y] == 0:
            tX, tY = np.random.randint(1, net.xSize + 1), np.random.randint(1, net.ySize + 1)
            while net.status[tX, tY] == 0:
                tX, tY = np.random.randint(1, net.xSize + 1), np.random.randint(1, net.ySize + 1)
            net.status[tX, tY] = 0
            net.status[x, y] = 1
    return net


def process_net(net):
    """修改为多目标优化，返回两个时刻的UHI均值（带异常值处理）"""
    net.temperature = None  # 重置温度缓存
    net.iterateConverse()

    # 计算t=20时的UHI
    uhi_map = calculateUHI(net, t=20)
    # 新增：计算均值前再次检查异常值
    valid_uhi1 = uhi_map[1:-1, 1:-1]
    valid_uhi1 = valid_uhi1[~np.isinf(valid_uhi1) & ~np.isnan(valid_uhi1)]  # 过滤异常值
    mean_uhi1 = np.mean(valid_uhi1) if len(valid_uhi1) > 0 else 0  # 避免空数组

    # 计算t=14时的UHI
    net.temperature = None
    uhi_map = calculateUHI(net, t=14)
    valid_uhi2 = uhi_map[1:-1, 1:-1]
    valid_uhi2 = valid_uhi2[~np.isinf(valid_uhi2) & ~np.isnan(valid_uhi2)]
    mean_uhi2 = np.mean(valid_uhi2) if len(valid_uhi2) > 0 else 0

    return mean_uhi1, mean_uhi2, net


def get_pareto_front(objectives):
    """获取帕累托前沿索引"""
    n = objectives.shape[0]
    is_pareto = np.ones(n, dtype=bool)

    for i in range(n):
        for j in range(n):
            if i != j and is_pareto[j]:
                if objectives[j, 0] <= objectives[i, 0] and objectives[j, 1] <= objectives[i, 1]:
                    if objectives[j, 0] < objectives[i, 0] or objectives[j, 1] < objectives[i, 1]:
                        is_pareto[i] = False
                        break
    return np.where(is_pareto)[0]


def select_pareto_individuals(objectives, preserve):
    """从帕累托前沿中选择指定数量的个体"""
    remaining = preserve
    selected = []
    all_indices = np.arange(len(objectives))
    remaining_indices = all_indices.copy()

    while remaining > 0 and len(remaining_indices) > 0:
        current_objectives = objectives[remaining_indices]
        front_indices = get_pareto_front(current_objectives)
        front_global_indices = remaining_indices[front_indices]

        if len(front_global_indices) <= remaining:
            selected.extend(front_global_indices)
            remaining -= len(front_global_indices)
            remaining_indices = np.delete(remaining_indices, front_indices)
        else:
            selected.extend(np.random.choice(front_global_indices, remaining, replace=False))
            remaining = 0

    return np.array(selected)


def write_log(csv_path, data, is_first=False):
    """写入日志到CSV文件"""
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if is_first:  # 写入表头
            writer.writerow(['iteration', 'no', 'uhi1', 'uhi2', 'selected'])
        writer.writerows(data)  # 写入数据行


if __name__ == '__main__':
    for pltratio in range(15,50,5):
        for density in [40]:
            PLOTRATIO = pltratio / 10.0
            BUILDINGDENSITY = density / 100.0
            recordDir = f'record_{CITY}_{PLOTRATIO}_{BUILDINGDENSITY}'
            os.makedirs(recordDir, exist_ok=True)
            csv_path = os.path.join(recordDir, 'record.csv')

            # 初始化种群
            nets = np.array([Network(XSIZE, YSIZE, PLOTRATIO, BUILDINGDENSITY)
                             for _ in range(INITIAL_POPULATION)])

            num_processes = cpu_count()
            print(f"使用 {num_processes} 个进程并行处理...")

            for iteration in range(ITERATION):
                print(f"\n=== 迭代 {iteration}：并行处理种群 ===")
                with Pool(processes=num_processes) as pool:
                    results = []
                    total_nets = len(nets)
                    for i, (uhi1, uhi2, net_new) in enumerate(pool.imap(process_net, nets)):
                        # 新增：最终检查UHI值是否合法
                        if np.isinf(uhi1) or np.isnan(uhi1):
                            uhi1 = 0
                            print(f"迭代{iteration}，个体{i}的uhi1异常，已重置为0")
                        if np.isinf(uhi2) or np.isnan(uhi2):
                            uhi2 = 0
                            print(f"迭代{iteration}，个体{i}的uhi2异常，已重置为0")
                        results.append((uhi1, uhi2, net_new))
                        print(f"\r进度：{i + 1}/{total_nets}", end='', flush=True)

                # 提取目标值和网络
                objectives = np.array([(r[0], r[1]) for r in results])
                nets = np.array([r[2] for r in results])

                # 帕累托前沿选择
                selected_indices = select_pareto_individuals(objectives, PRESERVE)
                vaildNet = nets[selected_indices]

                # 准备日志数据
                log_data = []
                for idx in range(len(results)):
                    uhi1, uhi2, _ = results[idx]
                    # 判断当前个体是否被选中
                    is_selected = 'True' if idx in selected_indices else 'False'
                    log_data.append([
                        iteration,  # 迭代次数
                        idx,  # 子代编号
                        uhi1,  # uhi1
                        uhi2,  # uhi2
                        is_selected  # 是否被选中
                    ])

                # 写入日志：第一次迭代且是第一个参数组合时写表头
                is_first = (iteration == 0 and pltratio == 25 and density == 25)
                write_log(csv_path, log_data, is_first)

                # 生成新种群
                newNets = []
                for idx, net in enumerate(vaildNet):
                    # 保存最优个体
                    net.save(rf'{recordDir}\{iteration}_{idx}.npz')
                    # 保留最优个体
                    newNets.append(copy.deepcopy(net))
                    # 变异生成新个体
                    for _ in range(int(POPULATION / PRESERVE) - 1):
                        tempNet = copy.deepcopy(net)
                        newNets.append(jitter(tempNet, changeItems=JITTER))

                # 更新种群
                nets = np.array(newNets[:POPULATION])

                # 打印迭代信息
                print(f"\n迭代 {iteration} 完成 | 帕累托前沿个体数：{len(selected_indices)} | 种群规模：{len(nets)}")
    for pltratio in [30]:
        for density in range(25,70,5):
            PLOTRATIO = pltratio / 10.0
            BUILDINGDENSITY = density / 100.0
            recordDir = f'record_{CITY}_{PLOTRATIO}_{BUILDINGDENSITY}'
            os.makedirs(recordDir, exist_ok=True)
            csv_path = os.path.join(recordDir, 'record.csv')

            # 初始化种群
            nets = np.array([Network(XSIZE, YSIZE, PLOTRATIO, BUILDINGDENSITY)
                             for _ in range(INITIAL_POPULATION)])

            num_processes = cpu_count()
            print(f"使用 {num_processes} 个进程并行处理...")

            for iteration in range(ITERATION):
                print(f"\n=== 迭代 {iteration}：并行处理种群 ===")
                with Pool(processes=num_processes) as pool:
                    results = []
                    total_nets = len(nets)
                    for i, (uhi1, uhi2, net_new) in enumerate(pool.imap(process_net, nets)):
                        # 新增：最终检查UHI值是否合法
                        if np.isinf(uhi1) or np.isnan(uhi1):
                            uhi1 = 0
                            print(f"迭代{iteration}，个体{i}的uhi1异常，已重置为0")
                        if np.isinf(uhi2) or np.isnan(uhi2):
                            uhi2 = 0
                            print(f"迭代{iteration}，个体{i}的uhi2异常，已重置为0")
                        results.append((uhi1, uhi2, net_new))
                        print(f"\r进度：{i + 1}/{total_nets}", end='', flush=True)

                # 提取目标值和网络
                objectives = np.array([(r[0], r[1]) for r in results])
                nets = np.array([r[2] for r in results])

                # 帕累托前沿选择
                selected_indices = select_pareto_individuals(objectives, PRESERVE)
                vaildNet = nets[selected_indices]

                # 准备日志数据
                log_data = []
                for idx in range(len(results)):
                    uhi1, uhi2, _ = results[idx]
                    # 判断当前个体是否被选中
                    is_selected = 'True' if idx in selected_indices else 'False'
                    log_data.append([
                        iteration,  # 迭代次数
                        idx,  # 子代编号
                        uhi1,  # uhi1
                        uhi2,  # uhi2
                        is_selected  # 是否被选中
                    ])

                # 写入日志：第一次迭代且是第一个参数组合时写表头
                is_first = (iteration == 0 and pltratio == 25 and density == 25)
                write_log(csv_path, log_data, is_first)

                # 生成新种群
                newNets = []
                for idx, net in enumerate(vaildNet):
                    # 保存最优个体
                    net.save(rf'{recordDir}\{iteration}_{idx}.npz')
                    # 保留最优个体
                    newNets.append(copy.deepcopy(net))
                    # 变异生成新个体
                    for _ in range(int(POPULATION / PRESERVE) - 1):
                        tempNet = copy.deepcopy(net)
                        newNets.append(jitter(tempNet, changeItems=JITTER))

                # 更新种群
                nets = np.array(newNets[:POPULATION])

                # 打印迭代信息
                print(
                    f"\n迭代 {iteration} 完成 | 帕累托前沿个体数：{len(selected_indices)} | 种群规模：{len(nets)}")
