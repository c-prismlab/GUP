import math
import random
import itertools
from collections import Counter
import pandas as pd
import numpy as np
import torch
import dgl

#这段代码实现了一个会话推荐系统的数据预处理和增强模块
class AugmentedDataset:
    def __init__(self, df, read_sid=False, sort_by_length=True):
        if read_sid:
            df = df[['sessionId', 'userId', 'items']]# 若需要会话ID，选择这三列
        else:
            df = df[['userId', 'items']]# 否则只选择用户ID和物品序列列
        self.sessions = df.values# 将DataFrame转换为NumPy数组形式存储
        session_lens = df['items'].apply(len)# 计算每个会话的物品序列长度
        index = create_index(session_lens)# 生成会话索引和标签索引的映射表
        # 按标签索引降序排序，用于RNN模型加速数据加载
        if sort_by_length:
            # sort by labelIndex in descending order
            # it is to be used with BatchSampler to make data loading of RNN models faster
            ind = np.argsort(index[:, 1])[::-1]# 获取降序排列的索引
            index = index[ind]# 重新排列索引数组
        self.index = index# 存储最终索引

    def __getitem__(self, idx):
        sidx, lidx = self.index[idx]# 获取会话索引和标签索引
        sess = self.sessions[sidx]# 提取对应会话数据
        seq = sess[-1][:lidx]# 截取物品序列作为输入
        label = sess[-1][lidx]# 获取下一个物品作为标签
        item = (*sess[:-1], seq, label) # 组合用户ID、输入序列和标签
        return item# 返回单条训练样本

    def __len__(self):
        return len(self.index)# 返回数据集总样本数


class AnonymousAugmentedDataset:
    def __init__(self, df, sort_by_length=True):
        self.sessions = df['items'].values# 仅存储物品序列数据
        session_lens = np.fromiter(map(len, self.sessions), dtype=np.long) # 计算会话长度
        index = create_index(session_lens)# 生成索引映射表
        if sort_by_length:
            ind = np.argsort(index[:, 1])[::-1]# 按长度降序排序索引
            index = index[ind]# 重新排列索引
        self.index = index# 存储索引

    def __getitem__(self, idx):
        sidx, lidx = self.index[idx] # 获取索引信息
        sess = self.sessions[sidx]# 提取对应会话
        seq = sess[:lidx] # 截取输入序列
        label = sess[lidx] # 获取标签
        item = (0, seq, label) # 组合匿名用户ID(0)、序列和标签
        return item # 返回样本

    def __len__(self):
        return len(self.index)# 返回样本总数


class BatchSampler:
    """
    First, the sequences of the same length are grouped into the same batch
    Then, the remaining sequences of similar lengths are grouped into the same batch
    the sequences in a batch is sorted by length in desending order
    """
    """
    批次采样器：先将相同长度的序列分组到同一批次，
    再将剩余长度相近的序列分组，批次内按长度降序排列
    """
    def __init__(self, augmented_dataset, batch_size, drop_last=False, seed=None):
        df_index = pd.DataFrame(
            augmented_dataset.index, columns=['sessionId', 'labelIdx']# 创建索引DataFrame
        )
        self.groups = [df for _, df in df_index.groupby('labelIdx')] # 按标签索引分组
        self.groups.sort(key=lambda g: g.iloc[0].labelIdx, reverse=True) # 按长度降序排序组
        self.batch_size = batch_size# 设置批次大小
        num_batches = len(augmented_dataset) / batch_size # 计算总批次数
        if drop_last:
            self.num_batches = math.floor(num_batches) # 若丢弃最后不足批次的数据，向下取整
        else:
            self.num_batches = math.ceil(num_batches) # 否则向上取整
        self.drop_last = drop_last # 存储是否丢弃不足批次的数据
        self.seed = seed # 设置随机种子

    def _create_batch_indices(self):
        # shuffle sequences of the same length
        # 打乱同长度序列的顺序
        groups = [df.sample(frac=1, random_state=self.seed) for df in self.groups] # 每组内随机采样
        df_index = pd.concat(groups) # 合并所有组
        # shuffle batches
        # 创建批次索引
        batch_indices = [
            df.index
            for _, df in df_index.groupby(np.arange(len(df_index)) // self.batch_size)
        ][:self.num_batches]# 按批次大小分组 # 截取指定批次数
        random.seed(self.seed)# 设置随机种子
        random.shuffle(batch_indices) # 打乱批次顺序
        self.batch_indices = batch_indices # 存储批次索引
        if self.seed is not None:
            self.seed += 1# 更新种子以避免重复随机化

    def __iter__(self):
        self._create_batch_indices()  # 创建批次索引
        return iter(self.batch_indices) # 返回批次索引迭代器

    def __len__(self):
        return self.num_batches # 返回总批次数



def create_index(session_lens):
    num_sessions = len(session_lens) # 获取总会话数
    session_idx = np.repeat(np.arange(num_sessions), session_lens - 1) # 生成会话索引重复数组
    label_idx = map(lambda l: range(1, l), session_lens)# 生成每个会话的标签索引范围
    label_idx = itertools.chain.from_iterable(label_idx)  # 展平嵌套迭代器
    label_idx = np.fromiter(label_idx, dtype=np.long) # 转换为NumPy数组
    idx = np.column_stack((session_idx, label_idx)) # 组合会话索引和标签索引
    return idx # 返回索引数组


def read_sessions(filepath):
    df = pd.read_csv(filepath, sep='\t') # 读取制表符分隔的会话文件
    df['items'] = df['items'].apply(lambda x: [int(i) for i in x.split(',')])# 将物品字符串转换为整型列表
    return df# 返回处理后的DataFrame


def read_dataset(dataset_dir):
    stats = pd.read_csv(dataset_dir / 'stats.txt', sep='\t').iloc[0] # 读取数据集统计信息
    df_train = read_sessions(dataset_dir / 'train.txt')# 读取训练集
    df_valid = read_sessions(dataset_dir / 'valid.txt')# 读取验证集
    df_test = read_sessions(dataset_dir / 'test.txt')# 读取测试集
    return df_train, df_valid, df_test, stats# 返回所有数据和统计信息


def read_social_network(csv_file):
    df = pd.read_csv(csv_file, sep='\t') # 读取社交网络数据
    g = dgl.graph((df.followee.values, df.follower.values))# 构建DGL图对象（关注关系）
    return g# 返回图对象


def build_social_graph(df_train, social_network, do_count_clipping=True):
    print('building social knowledge graph...')  # 打印构建社交知识图谱提示

    # 获取所有用户和物品的ID
    all_users = set()

    # 从训练数据中收集所有用户和物品ID
    for _, row in df_train.iterrows():
        uid = row['userId']
        all_users.add(uid)

    # 从社交网络中获取更多用户ID
    followed_edges = social_network.edges()
    follower_ids = followed_edges[0].numpy() if hasattr(followed_edges[0], 'numpy') else followed_edges[0]
    followee_ids = followed_edges[1].numpy() if hasattr(followed_edges[1], 'numpy') else followed_edges[1]
    all_users.update(follower_ids)
    all_users.update(followee_ids)

    # 确保用户和物品ID从0开始连续
    max_user_id = max(all_users)
    print(f"社交数据中的用户ID范围: 0-{max_user_id}")

    user_self_loops = [(uid, uid) for uid in range(max_user_id + 1)]

    # 构建异构图，确保包含所有节点
    kg = dgl.heterograph({
        ('user', 'followedby', 'user'): followed_edges,  # 添加用户关注关系
        ('user', 'self_loop', 'user'): user_self_loops,  # 添加用户自环确保所有用户节点存在
    }, num_nodes_dict={'user': max_user_id + 1})  # 明确指定节点数量

    print(f"社交知识图谱构建完成 - 用户节点: {kg.num_nodes('user')}")

    return kg  # 返回知识图谱


def build_knowledge_graph(df_train, social_network, do_count_clipping=True):
    print('building heterogeneous knowledge graph...')  # 打印构建知识图谱提示

    # 获取所有用户和物品的ID
    all_users = set()
    all_items = set()

    # 从训练数据中收集所有用户和物品ID
    for _, row in df_train.iterrows():
        uid = row['userId']
        seq = row['items']
        all_users.add(uid)
        for iid in seq:
            all_items.add(iid)

    # 从社交网络中获取更多用户ID
    followed_edges = social_network.edges()
    follower_ids = followed_edges[0].numpy() if hasattr(followed_edges[0], 'numpy') else followed_edges[0]
    followee_ids = followed_edges[1].numpy() if hasattr(followed_edges[1], 'numpy') else followed_edges[1]
    all_users.update(follower_ids)
    all_users.update(followee_ids)

    # 确保用户和物品ID从0开始连续
    max_user_id = max(all_users)
    max_item_id = max(all_items)
    print(f"数据中的用户ID范围: 0-{max_user_id}, 物品ID范围: 0-{max_item_id}")

    # 统计点击和转移
    clicks = Counter()  # 初始化用户-物品点击计数器
    transits = Counter()  # 初始化物品-物品转移计数器
    for _, row in df_train.iterrows():
        uid = row['userId']  # 获取用户ID
        seq = row['items']  # 获取物品序列
        for iid in seq:
            clicks[(uid, iid)] += 1  # 统计用户对物品的点击次数
        transits.update(zip(seq, seq[1:]))  # 统计物品间的转移次数

    # 为没有交互的用户和物品添加自环，确保所有节点都在图中
    # 添加用户自环
    user_self_loops = [(uid, uid) for uid in range(max_user_id + 1)]
    # 添加物品自环
    item_self_loops = [(iid, iid) for iid in range(max_item_id + 1)]

    clicks_u, clicks_i = zip(*clicks.keys()) if clicks else ([], [])  # 分离用户和物品点击索引
    prev_i, next_i = zip(*transits.keys()) if transits else ([], [])  # 分离转移物品对索引

    # 构建异构图，确保包含所有节点
    kg = dgl.heterograph({
        ('user', 'followedby', 'user'): followed_edges,  # 添加用户关注关系
        ('user', 'self_loop', 'user'): user_self_loops,  # 添加用户自环确保所有用户节点存在
        ('user', 'clicks', 'item'): (clicks_u, clicks_i) if clicks_u else ([], []),  # 添加用户点击物品关系
        ('item', 'clickedby', 'user'): (clicks_i, clicks_u) if clicks_i else ([], []),  # 添加物品被用户点击关系
        ('item', 'transitsto', 'item'): (prev_i, next_i) if prev_i else ([], []),  # 添加物品转移关系
        ('item', 'item_self_loop', 'item'): item_self_loops,  # 添加物品自环确保所有物品节点存在
    }, num_nodes_dict={'user': max_user_id + 1, 'item': max_item_id + 1})  # 明确指定节点数量

    print(f"知识图谱构建完成 - 用户节点: {kg.num_nodes('user')}, 物品节点: {kg.num_nodes('item')}")

    # 处理边特征
    if clicks:
        click_cnts = np.array(list(clicks.values()))  # 获取点击次数数组
        if do_count_clipping:
            click_cnts = clip_counts(click_cnts)  # 裁剪点击次数
        click_cnts = torch.LongTensor(click_cnts) - 1  # 转换为PyTorch张量并调整索引（从0开始）
        kg.edges['clicks'].data['cnt'] = click_cnts  # 为点击边添加次数特征
        kg.edges['clickedby'].data['cnt'] = click_cnts  # 为被点击边添加次数特征

    # if transits:
    #     transit_cnts = np.array(list(transits.values()))  # 获取转移次数数组
    #     if do_count_clipping:
    #         transit_cnts = clip_counts(transit_cnts)  # 裁剪转移次数
    #     transit_cnts = torch.LongTensor(transit_cnts) - 1  # 转换为PyTorch张量并调整索引（从0开始）
    #     kg.edges['transitsto'].data['cnt'] = transit_cnts  # 为转移边添加次数特征

    return kg  # 返回知识图谱



def find_max_count(counts):
    max_cnt = np.max(counts)# 获取最大计数值
    density = np.histogram(
        counts, bins=np.arange(1, max_cnt + 2), range=(1, max_cnt + 1), density=True
    )[0] # 计算计数分布的直方图
    cdf = np.cumsum(density) # 计算累积分布函数
    for i in range(max_cnt):
        if cdf[i] > 0.95:# 找到95%分位数
            return i + 1# 返回阈值
    return max_cnt # 返回最大计数值


def clip_counts(counts):
    """
    Truncate the counts to the maximum value of the smallest 95% counts.
    This could avoid outliers and reduce the number of count embeddings.
    """
    """
    将计数裁剪到最小95%计数的最大值，避免异常值并减少计数嵌入数量
    """
    max_cnt = find_max_count(counts)# 获取裁剪阈值
    counts = np.minimum(counts, max_cnt) # 裁剪超过阈值的计数
    return counts# 返回裁剪后的计数


def compute_visible_time_list(in_neighbors, zero_hop_visible_time, num_layers):
    visible_time_list = [zero_hop_visible_time]# 初始化可见时间列表（0跳）
    num_nodes = len(zero_hop_visible_time) # 获取节点数量
    for n in range(1, num_layers + 1): # 逐层计算
        prev_visible_time = visible_time_list[-1]# 获取上一层的可见时间
        n_hop_visible_time = []# 初始化当前层可见时间列表
        for node in range(num_nodes):# 遍历每个节点
            if len(in_neighbors[node]) == 0: # 若无入邻居
                neigh_vis_time = float('inf') # 设置邻居可见时间为无穷大
            else:
                neigh_vis_time = min([
                    prev_visible_time[neigh] for neigh in in_neighbors[node]
                ])# 计算邻居中最小的可见时间
            node_vis_time = max(neigh_vis_time, zero_hop_visible_time[node])# 计算当前节点的可见时间
            n_hop_visible_time.append(node_vis_time) # 添加到列表
        visible_time_list.append(n_hop_visible_time) # 将当前层可见时间添加到总列表
    return visible_time_list# 返回所有层的可见时间列表



#未调用
def compute_visible_time_list_and_in_neighbors(df_train, dataset_dir, num_layers):
    df_edges = pd.read_csv(dataset_dir / 'edges.txt', sep='\t')# 读取边数据
    num_nodes = df_edges.values.max() + 1# 计算节点总数
    in_neighbors = [[] for i in range(num_nodes)]# 初始化入邻居列表
    pd_series = df_edges.groupby('follower').followee.apply(list)# 按关注者分组获取被关注者列表
    for follower, followees in pd_series.items():
        in_neighbors[follower] = followees# 存储每个节点的入邻居

    visible_time = df_train.groupby('userId').sessionId.min().values # 计算每个用户的首次出现时间
    visible_time_list = compute_visible_time_list(
        in_neighbors, visible_time, num_layers# 计算多层可见时间
    )
    return visible_time_list, in_neighbors# 返回可见时间列表和入邻居信息


def filter_invalid_sessions(*dfs, L_hop_visible_time):
    print('filtering invalid sessions')# 打印过滤无效会话提示
    dfs_filtered = []# 初始化过滤后的数据列表
    for df in dfs:# 遍历每个数据集
        sids_to_keep = []# 初始化要保留的会话ID列表
        for _, row in df.iterrows():
            sid = row['sessionId']# 获取会话ID
            uid = row['userId']# 获取用户ID
            if L_hop_visible_time[uid] <= sid: # 检查会话是否有效（在可见时间之后）
                sids_to_keep.append(sid)# 添加到保留列表
        df_filtered = df[df.sessionId.isin(sids_to_keep)]# 过滤无效会话
        dfs_filtered.append(df_filtered) # 添加到结果列表
    return dfs_filtered# 返回过滤后的数据集列表
