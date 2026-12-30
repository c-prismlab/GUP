# -*- coding: utf-8 -*-
import  math
import os
import pickle
from tqdm import tqdm
import copy

import torch
import numpy as np
from collections import Counter

class OnlineItemSimilarity:
    """在线项目相似度计算类（基于嵌入向量）"""
    def __init__(self, device, num_items,**kwargs):
        self.item_size = num_items# 项目总数
        self.item_embeddings = None# 初始化项目嵌入矩阵
        self.device = device# 设备类型（CPU/GPU）
        # 创建所有项目的ID列表
        self.total_item_list = torch.tensor([i for i in range(self.item_size)],
                                            dtype=torch.long)
                
    def update_embedding_matrix(self, item_embeddings):
        """更新嵌入矩阵并计算相似度"""
        print("update embedding matrix!!!!")
        
        self.item_embeddings = copy.deepcopy(item_embeddings).cpu() # 深拷贝嵌入矩阵并转移到CPU
        self.base_embedding_matrix =self.item_embeddings(self.total_item_list)# 获取所有项目的嵌入向量
        self.max_score, self.min_score = self.get_maximum_minimum_sim_scores()# 计算最大最小相似度分数
        # cached epoch level
        # 缓存整个epoch级别的相似度字典
        print('cached embedding similarity on Epoch level')
        self.similarity_dict = self._generate_item_similarity() # 生成相似度字典

    def get_maximum_minimum_sim_scores(self):
        """计算所有项目间的最大最小相似度分数"""
        max_score, min_score = -1, 100# 初始化最大最小值
        # 遍历所有项目
        for item_idx in range(1, self.item_size):
            try:
                item_vector = self.item_embeddings(torch.tensor(item_idx)).view(-1, 1) # 获取项目向量
                item_similarity = torch.mm(self.base_embedding_matrix, item_vector).view(-1)# 计算与所有项目的相似度
                max_score = max(torch.max(item_similarity), max_score)# 更新最大最小值
                min_score = min(torch.min(item_similarity), min_score)
            except:
                print("ssssss")# 异常处理
                continue
        return max_score, min_score

        """生成所有项目的相似度字典"""
    def _generate_item_similarity(self):
        similar_dict = {}# 初始化相似度字典
        for item_idx in tqdm(range(self.item_size)):# 遍历所有项目并显示进度条
            similar_dict[item_idx] = self.most_similar_one(item_idx)# 计算每个项目的最相似项目
        return similar_dict
    
    def most_similar(self, item_idx):
        """获取项目的最相似项目"""
        return self.similarity_dict[item_idx]

    def most_similar_one(self, item_idx):
        """计算单个项目的最相似项目"""
        item_idx = torch.tensor(item_idx, dtype=torch.long)# 转换为张量
        item_vector = self.item_embeddings(item_idx).view(-1, 1)# 获取项目向量
        item_similarity = torch.mm(self.base_embedding_matrix, item_vector).view(-1)# 计算与所有项目的余弦相似度
        item_similarity = (item_similarity - self.min_score) / (self.max_score - self.min_score) # 归一化相似度分数
        # 移除项目自身
        #remove item idx itself
        values, indices = item_similarity.topk(2)# 获取前2个最相似项目

        item_list = indices.tolist()# 转换为列表
        # 移除自身
        if item_idx in item_list:
            item_list.remove(item_idx)
        return item_list[0]# 返回最相似项目

class OfflineItemSimilarity:
    """离线项目相似度计算类（基于用户行为数据）"""
    def __init__(self, df, similarity_path, similarity_method='ItemCF', **kwargs):
        
        self.similarity_path = similarity_path# 相似度模型保存路径
        # train_data_list used for ItemTrans, train_data_dict used for itemCF and itemCF-IUF
        self.train_data_list, self.train_item_list, self.train_data_dict = self._load_train_data(df)# 加载训练数据
        self.method = similarity_method# 相似度计算方法
        self.similarity_dict = self.load_similarity_model(self.similarity_path)# 加载相似度模型
    
    def _convert_data_to_dict(self, data):
        """
        split the data set
        testdata is a test data set
        traindata is a train set
        """
        """
        将数据转换为字典格式
        """
        train_data_dict = {}# 初始化字典
        # 遍历数据
        for user,item,record in data:
            train_data_dict.setdefault(user,{})# 设置用户键
            train_data_dict[user][item] = record# 添加项目记录
        return train_data_dict

    def _save_dict(self, dict_data, save_path = './similarity.pkl'):
        """保存字典数据到文件"""
        print("saving data to ", save_path)
        # 以二进制写入模式打开文件
        with open(save_path, 'wb') as write_file:
            pickle.dump(dict_data, write_file)# 序列化字典数据

    def _load_train_data(self, df):
        """
        read the data from the data file which is a data set
        """
        """
        从数据框中加载训练数据
        """
        # import pdb;pdb.set_trace()
        train_data = [] # 初始化训练数据列表
        train_data_list = []# 初始化项目序列列表
        train_data_set_list = []# 初始化项目集合列表
        # 遍历数据框行
        for index, row in df.iterrows():
            userid= row['userId']# 获取用户ID
            items = row['items']# 获取项目序列
            train_data_list.append(items)# 添加到项目序列列表
            train_data_set_list += items # 添加到项目集合列表
            # 遍历项目
            for itemid in items:
                train_data.append((userid,itemid,int(1)))# 添加用户-项目交互记录
        return train_data_list, set(train_data_set_list), self._convert_data_to_dict(train_data) # 返回三种格式的数据

    def _generate_item_similarity(self, train=None, save_path='./'):
        """
        calculate co-rated users between items
        """
        """
        计算项目间的共现相似度
        """
        print("getting item similarity...")
        train = train or self.train_data_dict# 使用提供的训练数据或默认数据
        C = dict()# 初始化共现矩阵
        N = dict()# 初始化项目流行度计数

        if self.method == 'ItemTrans':
            print("Step 1: Compute Statistics")
            transits = Counter()# 初始化转移计数器
            # 遍历所有序列
            for seq in self.train_data_list:
                transits.update(zip(seq,seq[1:]))# 统计项目转移次数
            
            prev_i, next_i = zip(*transits.keys()) # 解压转移对
            transits_cnts = np.array(list(transits.values()))# 获取转移次数
            # 遍历所有转移
            for idx in range(len(prev_i)):
                i = prev_i[idx] # 前项项目
                C.setdefault(i,{})# 初始化前项项目的共现字典
                
                j = next_i[idx]# 后项项目
                C[i].setdefault(j,0)# 初始化后项项目的计数
                C[i][j] += transits_cnts[idx]      # 增加转移计数

        elif self.method in ['ItemCF', 'ItemCF_IUF']:
            print("Step 1: Compute Statistics")
            data_iter = tqdm(enumerate(train.items()), total=len(train.items()))# 创建带进度条的迭代器
            # 遍历用户和他们的交互项目
            for idx, (u, items) in data_iter:
                if self.method == 'ItemCF':
                    for i in items.keys():# 遍历用户交互的项目
                        N.setdefault(i,0)# 初始化项目计数
                        N[i] += 1# 增加项目计数
                        for j in items.keys():# 遍历其他项目
                            if i == j:# 跳过自身
                                continue
                            C.setdefault(i,{}) # 初始化项目i的共现字典
                            C[i].setdefault(j,0)# 初始化项目j的计数
                            C[i][j] += 1# 增加共现计数
                elif self.method == 'ItemCF_IUF':
                    for i in items.keys():# 遍历用户交互的项目
                        N.setdefault(i,0)# 初始化项目计数
                        N[i] += 1 # 增加项目计数
                        for j in items.keys(): # 遍历其他项目
                            if i == j:# 跳过自身
                                continue
                            C.setdefault(i,{}) # 初始化项目i的共现字典
                            C[i].setdefault(j,0)# 初始化项目j的计数
                            C[i][j] += 1 / math.log(1 + len(items) * 1.0)# 使用逆用户频率加权
        
        print("Step 2: Compute co-rate matrix")
        self.itemSimBest = dict()# 初始化最佳相似度字典
        c_iter = tqdm(enumerate(C.items()), total=len(C.items()))# 创建带进度条的迭代器
        for idx, (cur_item, related_items) in c_iter:# 遍历共现矩阵
            max_score = 0# 初始化最大分数
            max_score_related_item = -1 # 初始化最相似项目
            for related_item, score in related_items.items(): # 遍历相关项目
                if self.method == 'ItemTrans': # 转移概率方法
                    this_score = score
                else:# 协同过滤方法
                    # 计算余弦相似度
                    this_score = score / math.sqrt(N[cur_item] * N[related_item])
                if this_score > max_score: # 更新最大分数
                    max_score = this_score
                    max_score_related_item = related_item
            self.itemSimBest[cur_item] = max_score_related_item # 保存最相似项目
            # only saved most similiar
            # 只保存最相似的项目
        self._save_dict(self.itemSimBest, save_path=save_path)# 保存相似度字典


    def load_similarity_model(self, similarity_model_path):
        """加载相似度模型"""
        if not similarity_model_path: # 检查路径有效性
            raise ValueError('invalid path')
        elif not os.path.exists(similarity_model_path): # 检查文件是否存在
            print("the similirity dict not exist, generating...")
            self._generate_item_similarity(save_path=self.similarity_path)# 生成相似度字典
        if self.method in ['ItemTrans', 'ItemCF', 'ItemCF_IUF']:# 检查方法有效性
            with open(similarity_model_path, 'rb') as read_file:# 以二进制读取模式打开文件
                similarity_dict = pickle.load(read_file)# 反序列化相似度字典
            return similarity_dict

    def most_similar(self, item):
        """获取项目的最相似项目"""
        if item not in self.similarity_dict.keys(): # 检查项目是否存在
            return item# 返回自身
        else:
            return self.similarity_dict[item] # 返回最相似项目

