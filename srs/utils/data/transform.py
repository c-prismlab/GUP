import torch
import dgl
import numpy as np
from collections import Counter


# 标记图中的最后一个节点
def label_last(g, last_nid):
    is_last = torch.zeros(g.number_of_nodes(), dtype=torch.int32)# 创建全零张量，大小等于图中节点数
    is_last[last_nid] = 1 # 将最后一个节点的位置标记为1
    g.ndata['last'] = is_last # 将标记信息添加到图的节点数据中，键名为'last'
    return g# 返回修改后的图

 # 将序列转换为无权图（边没有权重）
def seq_to_unweighted_graph(seq, item_size=None):
    # 过滤掉填充值，只保留有效的物品ID
    # 如果没有传递item_size，使用传统的-1过滤
    if item_size is not None:
        seq = [x for x in seq if x < item_size and x >= 0]  # 确保索引非负且小于item_size
    else:
        seq = [x for x in seq if x >= 0]
    # 如果过滤后序列为空，返回一个空图
    if not seq:
        g = dgl.graph(([], []), num_nodes=0)
        g.ndata['iid'] = torch.LongTensor([])
        g.ndata['cnt'] = torch.FloatTensor([])
        # 为空图添加last标记（全为0）
        g.ndata['last'] = torch.zeros(0, dtype=torch.int32)
        return g
    
    iid, seq_nid, cnt = np.unique(seq, return_inverse=True, return_counts=True)
    # 使用np.unique获取序列中的唯一值(iid)、每个元素在唯一值中的索引(seq_nid)和每个唯一值的出现次数(cnt)
    num_nodes = len(iid)# 计算图中节点的数量（唯一值的数量）

    if len(seq_nid) > 1:# 如果序列长度大于1（有边存在）
        edges = zip(seq_nid, seq_nid[1:])# 创建边列表，每个元素与下一个元素形成一条边
        counter = Counter(edges)# 统计每条边出现的次数（对于无权图，实际上不会使用这个计数）
        unique_edges = counter.keys() # 获取所有唯一的边（去除重复边）
        src, dst = zip(*unique_edges) # 分离源节点和目标节点
        # 如果序列长度小于等于1
    else:
        src = torch.LongTensor([]) # 创建空的源节点张量
        dst = torch.LongTensor([])# 创建空的目标节点张量

    g = dgl.graph((src, dst), num_nodes=num_nodes)# 使用源节点和目标节点创建DGL图
    g.ndata['iid'] = torch.LongTensor(iid)# 将原始物品ID添加到节点数据中
    g.ndata['cnt'] = torch.FloatTensor(cnt)# 将每个物品的出现次数添加到节点数据中
    label_last(g, seq_nid[-1]) # 标记序列中的最后一个节点
    return g # 返回创建的图

# 将序列转换为带权图（边有权重，权重为转移次数）
def seq_to_weighted_graph(seq, item_size=None):
    # 过滤掉填充值，只保留有效的物品ID
    # 如果没有传递item_size，使用传统的-1过滤
    if item_size is not None:
        seq = [x for x in seq if x < item_size and x >= 0]  # 确保索引非负且小于item_size
    else:
        seq = [x for x in seq if x >= 0]
    # 如果过滤后序列为空，返回一个空图
    if not seq:
        g = dgl.graph(([], []), num_nodes=0)
        g.ndata['iid'] = torch.LongTensor([])
        g.ndata['cnt'] = torch.FloatTensor([])
        g.edata['w'] = torch.FloatTensor([]).view(0, 1)
        # 为空图添加last标记（全为0）
        g.ndata['last'] = torch.zeros(0, dtype=torch.int32)
        return g
    
    iid, seq_nid, cnt = np.unique(seq, return_inverse=True, return_counts=True)# 获取序列中的唯一值、索引和计数
    num_nodes = len(iid)# 计算节点数量

    if len(seq_nid) > 1: # 如果序列长度大于1
        counter = Counter(zip(seq_nid, seq_nid[1:])) # 统计每条边出现的次数（作为权重）
        src, dst = zip(*counter.keys())# 分离源节点和目标节点
        weight = torch.FloatTensor(list(counter.values()))# 将边的出现次数转换为权重张量
        # 如果序列长度小于等于1
    else:
        src = torch.LongTensor([])# 创建空的源节点张量
        dst = torch.LongTensor([])# 创建空的目标节点张量
        weight = torch.FloatTensor([])# 创建空的权重张量

    g = dgl.graph((src, dst), num_nodes=num_nodes)# 创建DGL图
    g.ndata['iid'] = torch.LongTensor(iid)# 添加原始物品ID到节点数据
    g.ndata['cnt'] = torch.FloatTensor(cnt)# 添加物品出现次数到节点数据
    g.edata['w'] = weight.view(g.num_edges(), 1)# 添加权重到边数据，并调整形状为(num_edges, 1)
    label_last(g, seq_nid[-1]) # 标记最后一个节点
    return g# 返回创建的图
