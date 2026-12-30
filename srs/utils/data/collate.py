import random
import numpy as np
import pandas as pd
import torch
import dgl
import random
import copy


# Fix random seed for reproducibility
# 设置PyTorch的随机种子
def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():# 检查CUDA是否可用
        torch.cuda.manual_seed(seed)# 设置当前GPU的随机种子
        torch.cuda.manual_seed_all(seed) # 设置所有GPU的随机种子
    np.random.seed(seed)# 设置numpy的随机种子
    random.seed(seed)# 设置Python random模块的随机种子
    torch.backends.cudnn.benchmark = False# 关闭cuDNN的基准模式，确保可重复性
    torch.backends.cudnn.deterministic = True# 启用cuDNN的确定性模式，确保可重复性


same_seeds(0)# 调用same_seeds函数，设置随机种子为0


class Crop(object):
    """Randomly crop a subseq from the original sequence""" # 从原始序列中随机裁剪子序列

    def __init__(self, tao=0.2):
        self.tao = tao# 初始化裁剪比例，默认为0.2

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)# 深拷贝序列，避免修改原序列
        sub_seq_length = int(self.tao * len(copied_sequence))# 计算子序列长度
        # randint generate int x in range: a <= x <= b
        start_index = random.randint(0, len(copied_sequence) - sub_seq_length - 1) # 随机生成起始索引
        # 如果子序列长度小于1
        if sub_seq_length < 1:
            return [copied_sequence[start_index]]# 返回单个元素的列表
        else:
            cropped_seq = copied_sequence[start_index: start_index + sub_seq_length]# 裁剪子序列
            return cropped_seq# 返回裁剪后的序列


class Mask(object):
    """Randomly mask k items given a sequence"""# 随机掩码序列中的k个物品

    def __init__(self, gamma=0.2):
        self.gamma = gamma# 初始化掩码比例，默认为0.2

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)# 深拷贝序列，避免修改原序列
        mask_nums = int(self.gamma * len(copied_sequence))# 计算掩码数量
        mask = [0 for i in range(mask_nums)]# 创建掩码值列表（用0表示掩码）
        mask_idx = random.sample([i for i in range(len(copied_sequence))], k=mask_nums)# 随机选择掩码位置
        for idx, mask_value in zip(mask_idx, mask):# 遍历掩码位置和值
            copied_sequence[idx] = mask_value# 将序列中对应位置替换为掩码值
        return copied_sequence# 返回掩码后的序列


class Substitute1(object):
    """Randomly substitute k items given a sequence"""# 随机替换序列中的k个物品

    def __init__(self, knowledge_graph, gamma=0.2):
        self.gamma = gamma # 初始化替换比例，默认为0.2
        self.knowledge_graph = knowledge_graph# 保存知识图谱
        self.saved_substitute = self.find_substitute()# 预计算每个物品的替代物品

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence) # 深拷贝序列，避免修改原序列
        if len(sequence) == 1:# 如果序列长度为1
            copied_sequence[0] = self.saved_substitute[sequence[0]]# 直接替换单个物品
            return copied_sequence# 返回替换后的序列
        mask_nums = int(self.gamma * len(copied_sequence)) # 计算替换数量
        mask_idx = random.sample([i for i in range(len(copied_sequence))], k=mask_nums)# 随机选择替换位置
        # 遍历替换位置
        for idx in mask_idx:
            copied_sequence[idx] = self.saved_substitute[sequence[idx]]# 替换物品
        return copied_sequence # 返回替换后的序列

    def find_substitute(self):
        # iteratively find the substitute
        return_dict = {}# 初始化返回字典
        # 遍历知识图谱中的所有物品节点
        for each_id in self.knowledge_graph.nodes('item'):
            # find items ids:
            original_id = each_id.item()# 获取物品ID
            max_cnt = -1# 初始化最大计数
            new_id = original_id# 初始化替代物品ID为原物品ID
            # 遍历当前物品的转移后继
            for item in self.knowledge_graph.successors(original_id, etype='transitsto').tolist():
                edge_id = self.knowledge_graph.edge_ids(original_id, item, etype='transitsto')# 获取边ID
                cnt = self.knowledge_graph.edges['transitsto'].data['cnt'][edge_id]# 获取转移次数
                # 如果转移次数更大
                if cnt > max_cnt:
                    new_id = item# 更新替代物品ID
                    max_cnt = cnt # 更新最大计数
            return_dict[original_id] = new_id# 记录原物品ID到替代物品ID的映射
        return return_dict# 返回替代字典


class Reorder(object):
    """Randomly shuffle a continuous sub-sequence"""# 随机重排连续子序列

    def __init__(self, beta=0.2):
        self.beta = beta# 初始化重排比例，默认为0.2

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence) # 深拷贝序列，避免修改原序列
        sub_seq_length = int(self.beta * len(copied_sequence)) # 计算子序列长度
        start_index = random.randint(0, len(copied_sequence) - sub_seq_length - 1) # 随机生成起始索引
        sub_seq = copied_sequence[start_index: start_index + sub_seq_length]# 获取子序列
        random.shuffle(sub_seq)# 随机重排子序列
        reordered_seq = copied_sequence[:start_index] + sub_seq + copied_sequence[start_index + sub_seq_length:] # 重组序列
        assert len(copied_sequence) == len(reordered_seq) # 断言长度不变
        return reordered_seq# 返回重排后的序列

 # 每次调用时插入相似物品
class Insert(object):
    """Insert similar items every time call"""

    def __init__(self, item_similarity_model, insert_rate=0.2):

        self.item_similarity_model = item_similarity_model # 保存物品相似度模型
        self.insert_rate = insert_rate# 初始化插入比例，默认为0.2
        self.max_len = 50# 设置最大序列长度

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)# 深拷贝序列，避免修改原序列
        insert_nums = max(int(self.insert_rate * len(copied_sequence)), 1)# 计算插入数量，至少为1
        insert_idx = random.sample([i for i in range(len(copied_sequence))], k=insert_nums) # 随机选择插入位置
        inserted_sequence = []# 初始化新序列
        # 遍历原序列
        for index, item in enumerate(copied_sequence):
            # 如果当前位置需要插入
            if index in insert_idx:
                inserted_sequence += [self.item_similarity_model.most_similar(item)]# 插入相似物品
            inserted_sequence += [item]# 添加当前物品

        if len(inserted_sequence) > self.max_len: # 如果新序列超过最大长度
            return inserted_sequence[-(self.max_len):] # 截取最后部分
        else:
            return inserted_sequence# 返回新序列


class Substitute(object):
    """Substitute with similar items""" # 用相似物品替换

    def __init__(self, item_similarity_model, substitute_rate=0.2):
        self.item_similarity_model = item_similarity_model# 保存物品相似度模型
        self.substitute_rate = substitute_rate# 初始化替换比例，默认为0.2

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence) # 深拷贝序列，避免修改原序列
        substitute_nums = max(int(self.substitute_rate * len(copied_sequence)), 1)# 计算替换数量，至少为1
        substitute_idx = random.sample([i for i in range(len(copied_sequence))], k=substitute_nums)# 随机选择替换位置
        inserted_sequence = []# 初始化新序列（变量名有误，实际是替换）
        # 遍历替换位置
        for index in substitute_idx:
            copied_sequence[index] = self.item_similarity_model.most_similar(copied_sequence[index])# 替换为相似物品
        return copied_sequence# 返回替换后的序列

def sample_blocks(g,uniq_uids, uniq_iids, fanouts):
    print("采样层数",fanouts)
    seeds = {'user': torch.LongTensor(uniq_uids), 'item': torch.LongTensor(uniq_iids)}# 创建种子节点字典
    blocks = []# 初始化块列表
    # 遍历每层的fanout值
    for fanout in fanouts:
        if fanout <= 0: # 如果fanout小于等于0
            frontier = dgl.in_subgraph(g, seeds) # 获取入子图
            # 否则采样邻居
        else:
            frontier = dgl.sampling.sample_neighbors(
                g, seeds, fanout, copy_ndata=False, copy_edata=True
            ) # 不复制节点数据，复制边数据
        block = dgl.to_block(frontier, seeds)# 将子图转换为块
        seeds = {ntype: block.srcnodes[ntype].data[dgl.NID] for ntype in block.srctypes}# 更新种子节点为源节点ID
        blocks.insert(0, block)# 将块插入列表开头
    return blocks,seeds# 返回块和种子节点



def sample_social_blocks(g,social_g, uniq_uids,  fanouts):
    social_seeds = {'user': torch.LongTensor(uniq_uids)}  # 创建种子节点字典
    print("社交图采样节点",social_seeds)
    social_blocks = []

    for fanout in fanouts:
        if fanout <= 0:  # 如果fanout小于等于0
            frontier = dgl.in_subgraph(social_g, social_seeds)  # 获取入子图
            # 否则采样邻居
        else:
            frontier = dgl.sampling.sample_neighbors(
                social_g, social_seeds, fanout, copy_ndata=False, copy_edata=True
            )  # 不复制节点数据，复制边数据
        block = dgl.to_block(frontier, social_seeds)  # 将子图转换为块
        social_seeds = {ntype: block.srcnodes[ntype].data[dgl.NID] for ntype in block.srctypes}  # 更新种子节点为源节点ID
        social_blocks.insert(0, block)  # 将块插入列表开头

    pre_blocks = []

    pre_seeds = social_seeds
    pre_social_seeds = social_seeds  # 采样后的用户节点，包括目标用户与社交好友
    print("Pre抽样节点",pre_social_seeds)
    for fanout in fanouts:
        if fanout <= 0:  # 如果fanout小于等于0
            frontier = dgl.in_subgraph(g, pre_social_seeds)  # 获取入子图
            # 否则采样邻居
        else:
            frontier = dgl.sampling.sample_neighbors(
                g, pre_social_seeds, fanout, copy_ndata=False, copy_edata=True
            )  # 不复制节点数据，复制边数据
        block = dgl.to_block(frontier, pre_social_seeds)  # 将子图转换为块
        pre_seeds = {ntype: block.srcnodes[ntype].data[dgl.NID] for ntype in block.srctypes}  # 更新种子节点为源节点ID
        pre_blocks.insert(0, block)  # 将块插入列表开头
    return social_blocks,social_seeds, pre_blocks, pre_seeds  # 返回块和种子节点


class CollateFnContrativeLearning:
    """
    Collation function for Contrastive Learning.
    """
    # 对比学习的整理函数
    def __init__(self, knowledge_graph,social_graph, num_layers, num_neighbors, seq_to_graph_fns, noise_ratio, num_items,
                 similarity_model, augment_type, num_users=None, **kwargs):
        self.knowledge_graph = knowledge_graph# 保存知识图谱
        self.social_graph = social_graph #保存社交图谱
        self.num_layers = num_layers# 保存层数
        self.seq_to_graph_fns = seq_to_graph_fns# 保存序列转图函数列表
        self.fanouts = num_neighbors * num_layers if len(num_neighbors) != num_layers else num_neighbors# 计算fanouts
        self.max_len = 50# 设置最大序列长度
        self.noise_ratio = noise_ratio # 保存噪声比例
        self.item_size = num_items # 保存物品数量
        self.num_users = num_users # 保存用户数量
        self.similarity_model = similarity_model # 保存相似度模型
        self.augmentations = self._initialize_augmentations(similarity_model)  # 初始化增强策略
        self.base_transform = self.augmentations[augment_type] # 设置基础增强变换
        print(f"Creating Contrastive Learning Dataset using '{augment_type}' data augmentation")# 打印信息

    def _initialize_augmentations(self, similarity_model):
        """
        Initialize data augmentation strategies.
        """
        # 初始化数据增强策略
        return {
            'crop': Crop(),
            'mask': Mask(),
            'reorder': Reorder(),
            'substitute': Substitute(similarity_model),
            'insert': Insert(similarity_model),
        }
    # 裁剪增强 # 掩码增强# 重排增强 # 替换增强# 插入增强
    def _one_pair_data_augmentation(self, input_ids):
        """
        Provides two positive samples given one sequence.
        """
        # 给定一个序列，提供两个正样本
        # 如果序列长度小于2
        if len(input_ids) < 2:
            return input_ids, input_ids
        # 返回两个相同的序列
        augmented_seqs = [self.base_transform(input_ids) for _ in range(2)] # 生成两个增强序列
        return augmented_seqs[0], augmented_seqs[1]# 返回两个增强序列

    def _process_sequences(self, seqs):
        """
        Processes sequences for unique ID mapping.
        """
        # 处理序列以进行唯一ID映射
        iids = np.concatenate(seqs)# 拼接所有序列的物品ID
        print("拼接后物品ID",iids)
        new_iids, uniq_iids = pd.factorize(iids, sort=True)# 因子化物品ID，获取新ID和唯一ID,返回重新编码序列和原序列唯一值
        print("因子化后物品ID",new_iids)
        new_seqs = self._factorize_sequences(seqs, new_iids)# 将序列映射到新ID空间
        return new_iids, uniq_iids, new_seqs # 返回新ID、唯一ID（原大小）和新序列

    def _factorize_sequences(self, seqs, new_iids):
        """
        Factorizes sequences into new ID space.# 将序列分解到新ID空间
        """
        cur_idx = 0# 初始化当前索引
        new_seqs = []# 初始化新序列列表
        # 遍历每个序列
        for seq in seqs:
            new_seq = new_iids[cur_idx:cur_idx + len(seq)]# 获取当前序列的新ID
            cur_idx += len(seq) # 更新当前索引
            new_seqs.append(new_seq)# 添加新序列到列表
        return new_seqs # 返回新序列列表

    def _pad_sequences(self, sequences):
        """
        Pads sequences to a fixed length.
        """
        # 将序列填充到固定长度
        padded_sequences = [] # 初始化填充后的序列列表
        # 遍历每个序列
        for seq in sequences:
            # 使用item_size作为填充索引（对应填充嵌入）
            padded_seq = [self.item_size] * self.max_len# 创建填充序列
            # 确保序列长度不超过最大长度
            seq_to_place = seq[-self.max_len:] if len(seq) > self.max_len else seq
            padded_seq[-len(seq_to_place):] = seq_to_place # 将原序列放在填充序列的末尾
            padded_sequences.append(padded_seq)# 添加到列表
        return torch.LongTensor(padded_sequences)# 转换为LongTensor

    def _create_input_tensors(self, new_uids, padded_seqs, uniq_uids, fanouts, session_ids=None):
        """
        Creates input tensors for the model.# 创建模型输入张量
        """
        pos = torch.arange(self.max_len)# 创建位置编码（0到max_len-1）
        inputs = [torch.LongTensor(new_uids), padded_seqs, pos]# 创建输入列表：用户ID、填充序列、位置编码
        # 遍历序列转图函数
        for seq_to_graph in self.seq_to_graph_fns:
            graphs = []
            for seq in padded_seqs:
                # 确保序列中的值在有效范围内
                seq_list = seq.tolist() if hasattr(seq, 'tolist') else list(seq)
                # 过滤无效值，确保在[0, item_size)范围内
                valid_seq = [x for x in seq_list if 0 <= x < self.item_size]
                if not valid_seq:  # 如果过滤后序列为空，使用一个有效的默认值
                    valid_seq = [0] if self.item_size > 0 else []
                graph = seq_to_graph(valid_seq, self.item_size)
                graphs.append(graph)#批次中每个用户的子图
            inputs.append(dgl.batch(graphs)) # 将图批量处理并添加到输入，一个批次中所有用户的子图
        social_blocks,social_seeds, pre_blocks, pre_seeds=sample_social_blocks(self.knowledge_graph,self.social_graph, uniq_uids, fanouts)
        inputs.append(social_blocks)
        inputs.append(social_seeds)
        inputs.append(pre_blocks)
        inputs.append(pre_seeds)
        # 如果提供了 session_ids，将其添加到输入列表末尾（索引 8）
        if session_ids is not None:
            inputs.append(torch.LongTensor(list(session_ids)))
        return inputs # 返回输入列表

    def _generate_augmented_views(self, original_seqs, new_uids, uniq_uids, fanouts, sids=None):
        """
        Generates augmented views of the sequences. # 生成序列的增强视图
        """
        augmented_seqs = [self._one_pair_data_augmentation(seq) for seq in original_seqs]# 对每个序列生成两个增强版本
        first_view, second_view = zip(*augmented_seqs)# 解压两个视图
        combined_seqs = list(first_view) + list(second_view)# 合并所有序列
        augmented_iids, augmented_new_seqs = self._process_augmented_sequences(combined_seqs)# 处理增强序列
        augmented_padded_seqs = self._pad_sequences(augmented_new_seqs) # 填充增强序列
        # 如果有 session_ids，将其复制两份以对应两个增强视图
        sids_dup = list(sids) + list(sids) if sids is not None else None
        augmented_inputs = self._create_input_tensors(torch.LongTensor(new_uids).repeat(2), augmented_padded_seqs,uniq_uids, fanouts, sids_dup)# 创建增强输入张量
        augmented_extra_inputs = sample_blocks(self.knowledge_graph, uniq_uids, augmented_iids, fanouts) # 采样知识图谱块

        return augmented_inputs, augmented_extra_inputs# 返回增强输入和额外输入

    def _process_augmented_sequences(self, augmented_seqs):
        """
        Processes augmented sequences for unique ID mapping.# 处理增强序列以进行唯一ID映射
        """
        augmented_iids = np.concatenate(augmented_seqs)# 拼接所有增强序列的物品ID
        augmented_new_iids, augmented_uniq_iids = pd.factorize(augmented_iids, sort=True) # 因子化物品ID
        augmented_new_seqs = self._factorize_sequences(augmented_seqs, augmented_new_iids) # 映射到新ID空间
        return augmented_uniq_iids, augmented_new_seqs# 返回唯一ID和新序列

    def _generate_original_views(self, original_seqs, new_uids, uniq_uids, fanouts, sids=None):
        """
        Generates original (non-augmented) views of the sequences.
        """
        # 处理原始序列（不增强）
        new_iids, uniq_iids_processed, original_new_seqs = self._process_sequences(original_seqs)
        original_padded_seqs = self._pad_sequences(original_new_seqs) #填充序列为固定长度
        
        original_inputs = self._create_input_tensors(torch.LongTensor(new_uids), original_padded_seqs, uniq_uids, fanouts, sids)
        original_extra_inputs = sample_blocks(self.knowledge_graph,uniq_uids, uniq_iids_processed, fanouts)#根据原uid
        
        return original_inputs, original_extra_inputs


    def collate_train(self, samples):
        """
        Collates samples for training.
        """
        # 检测样本是否包含 session_id（即 (sid, uid, seq, label) 4元组）
        if len(samples[0]) == 4:  # (sessionId, userId, seq, label)
            sids, uids, seqs, labels = zip(*samples)
        else:  # (userId, seq, label)
            sids = None
            uids, seqs, labels = zip(*samples)
        
        # 安全检查：确保用户ID在有效范围内
        uids = list(uids)
        max_valid_uid = getattr(self, 'num_users', float('inf')) - 1
        if hasattr(self, 'num_users') and max_valid_uid >= 0:
            for i, uid in enumerate(uids):
                if uid > max_valid_uid or uid < 0:
                    print(f"Warning: Invalid user ID {uid}, clamping to range [0, {max_valid_uid}]")
                    uids[i] = max(0, min(uid, max_valid_uid))

        # 生成原始输入（非增强），原始uids(可能包含重复，输入数据顺序)，去重uids（采集子图用）
        print("原交互序列",seqs)
        original_inputs, original_extra_inputs = self._generate_original_views(
            seqs, uids, np.unique(uids), self.fanouts, sids)
        print("原始输入uids",uids)
        print("唯一uids",np.unique(uids))
        # 生成增强视图
        augmented_inputs, augmented_extra_inputs = self._generate_augmented_views(
            seqs, uids, np.unique(uids), self.fanouts, sids)

        original_inputs = (original_inputs,)
        original_extra_inputs = (original_extra_inputs,)
        augmented_inputs = (augmented_inputs,)
        augmented_extra_inputs=(augmented_extra_inputs,)

        return (original_inputs, original_extra_inputs), (augmented_inputs, augmented_extra_inputs), torch.LongTensor(labels)


    def collate_test(self, samples):
        """
        Collates samples for testing, optionally adding noise.# 整理测试样本，可选添加噪声
        """
        # 检测样本是否包含 session_id（即 (sid, uid, seq, label) 4元组）
        if len(samples[0]) == 4:  # (sessionId, userId, seq, label)
            sids, uids, seqs, labels = zip(*samples)
        else:  # (userId, seq, label)
            sids = None
            uids, seqs, labels = zip(*samples)
        
        # 安全检查：确保用户ID在有效范围内
        uids = list(uids)
        max_valid_uid = getattr(self, 'num_users', float('inf')) - 1
        if hasattr(self, 'num_users') and max_valid_uid >= 0:
            for i, uid in enumerate(uids):
                if uid > max_valid_uid or uid < 0:
                    print(f"Warning: Invalid user ID {uid} in test, clamping to range [0, {max_valid_uid}]")
                    uids[i] = max(0, min(uid, max_valid_uid))
        
        padded_seqs = self._prepare_test_sequences(seqs)# 准备测试序列（填充和可能添加噪声）
        uids = torch.LongTensor(uids)# 将用户ID转换为张量
        labels = torch.LongTensor(labels)# 将标签转换为张量

        inputs = self._create_input_tensors(uids, padded_seqs, np.unique(uids), self.fanouts, sids) # 创建输入张量

        return (inputs,), labels# 返回输入和标签

    def _prepare_test_sequences(self, seqs):
        """
        Prepares test sequences, adding noise if specified.# 准备测试序列，如果指定则添加噪声
        """
        # 如果噪声比例不为0
        if self.noise_ratio != 0:
            noisy_seqs = [self._add_noise_interactions(seq) for seq in seqs]# 对每个序列添加噪声
            padded_seqs = self._pad_sequences(
                [seq[-self.max_len:] if len(seq) > self.max_len else seq for seq in noisy_seqs]) # 填充噪声序列
        else:
            padded_seqs = self._pad_sequences(seqs)# 直接填充序列
        return padded_seqs # 返回填充后的序列


    def collate_test_otf(self, samples):
        """
        Collates samples for on-the-fly testing.# 整理用于即时测试的样本
        """
        return self._collate_fn(samples, [0] * self.num_layers)# 调用内部整理函数，fanouts设为0

    def _add_noise_interactions(self, items):
        """
        Adds noise to the interaction sequences.# 向交互序列添加噪声
        """
        copied_sequence = copy.deepcopy(items)# 深拷贝序列
        insert_num = max(int(self.noise_ratio * len(copied_sequence)), 0)# 计算插入噪声数量
        # 如果数量为0
        if insert_num == 0:
            return copied_sequence# 返回原序列

        insert_idx = random.choices(range(len(copied_sequence)), k=insert_num)# 随机选择插入位置
        inserted_sequence = []# 初始化新序列
        # 遍历原序列
        for index, item in enumerate(copied_sequence):
            # 如果当前位置需要插入噪声
            if index in insert_idx:
                item_id = random.randint(1, self.item_size - 2) # 随机生成物品ID（避开0和最大ID）
                # 确保物品ID不在原序列中
                while item_id in copied_sequence:
                    item_id = random.randint(1, self.item_size - 2)# 重新生成
                inserted_sequence.append(item_id) # 添加噪声物品
            inserted_sequence.append(item)# 添加原物品
        return inserted_sequence # 返回添加噪声后的序列