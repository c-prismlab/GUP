import logging  # 导入日志模块
from collections import defaultdict  # 导入默认字典

import torch
from torch import nn  # 导入神经网络模块
import dgl  # 导入深度图神经网络库
import dgl.ops as F  # 导入DGL操作函数
from dgl.nn.pytorch import edge_softmax  # 导入边softmax函数

class PreHomoAttentionAggregationLayer(nn.Module):
    def __init__(
            self,
            qry_feats,  # 查询特征维度
            key_feats,  # 键特征维度
            val_feats,  # 值特征维度
            num_heads=1,  # 注意力头数
            feat_drop=0.0,  # 特征dropout率
            attn_drop=0.0,  # 注意力dropout率
            activation=None,  # 激活函数
            batch_norm=True,  # 是否使用批归一化
    ):
        super().__init__()
        if batch_norm:
            self.batch_norm_q = nn.BatchNorm1d(qry_feats)  # 查询特征批归一化
            self.batch_norm_k = nn.BatchNorm1d(key_feats)  # 键特征批归一化
        else:
            self.batch_norm_q = None
            self.batch_norm_k = None

        self.feat_drop = nn.Dropout(feat_drop)  # 特征dropout层
        self.attn_drop = nn.Dropout(attn_drop)  # 注意力dropout层

        self.fc_q = nn.Linear(qry_feats, val_feats, bias=True)  # 查询线性变换
        self.fc_k = nn.Linear(key_feats, val_feats, bias=False)  # 键线性变换
        self.fc_v = nn.Linear(qry_feats, val_feats, bias=False)  # 值线性变换
        self.attn_e = nn.Parameter(
            torch.randn(1, val_feats, dtype=torch.float), requires_grad=True
        )  # 注意力参数
        self.activation = activation  # 激活函数

        self.val_feats = val_feats  # 值特征维度
        self.num_heads = num_heads  # 注意力头数
        self.head_feats = val_feats // num_heads  # 每个头的特征维度

    def extra_repr(self):
        return '\n'.join([
            f'num_heads={self.num_heads}', f'(attn_e): Parameter(1, {self.val_feats})'
        ])  # 额外信息表示

    def forward(self, g, ft_q, ft_k, ft_e=None, return_ev=False):
        if self.batch_norm_q is not None:
            ft_q = self.batch_norm_q(ft_q)  # 查询特征批归一化
            ft_k = self.batch_norm_k(ft_k)  # 键特征批归一化
        q = self.fc_q(self.feat_drop(ft_q))  # 查询特征变换
        k = self.fc_k(self.feat_drop(ft_k))  # 键特征变换
        v = self.fc_v(self.feat_drop(ft_q)).view(-1, self.num_heads, self.head_feats)  # 值特征变换并重塑
        # print("异构子图", g)
        e = F.u_add_v(g, q, k)  # 计算边注意力分数
        # print("异构边注意力计算成功")
        if ft_e is not None:
            e = e + ft_e  # 添加边特征
        e = (self.attn_e * torch.sigmoid(e)).view(-1, self.num_heads, self.head_feats).sum(
            -1, keepdim=True
        )  # 计算最终注意力分数
        if return_ev:
            return e, v  # 返回注意力分数和值
        a = self.attn_drop(edge_softmax(g, e))  # 计算注意力权重
        rst = F.u_mul_e_sum(g, v, a).view(-1, self.val_feats)  # 聚合邻居信息
        if self.activation is not None:
            rst = self.activation(rst)  # 应用激活函数
        return rst  # 返回聚合结果


class PreHeteroAttentionAggregationLayer(nn.Module):
    """异构图注意力聚合层"""

    def __init__(
            self,
            kg,  # 知识图谱
            embedding_dim,  # 嵌入维度
            num_heads=1,  # 注意力头数
            batch_norm=True,  # 是否使用批归一化
            feat_drop=0.0,  # 特征dropout率
            relu=False,  # 是否使用ReLU激活
    ):
        super().__init__()
        self.batch_norm = nn.ModuleDict() if batch_norm else None  # 批归一化层字典
        self.feat_drop = nn.Dropout(feat_drop) if feat_drop > 0 else None  # 特征dropout层
        self.edge_aggregate = nn.ModuleDict()  # 边聚合层字典
        self.edge_embedding = nn.ModuleDict()  # 边嵌入层字典
        self.linear_agg = nn.ModuleDict()  # 聚合线性层字典
        self.linear_self = nn.ModuleDict()  # 自连接线性层字典
        self.activation = nn.ModuleDict()  # 激活函数字典
        self.vtype2eutypes = defaultdict(list)  # 目标节点类型到边类型的映射
        for utype, etype, vtype in kg.canonical_etypes:  # 遍历所有规范边类型
            # 创建同质注意力聚合层
            self.edge_aggregate[etype] = PreHomoAttentionAggregationLayer(
                embedding_dim,
                embedding_dim,
                embedding_dim,
                num_heads=num_heads,
                batch_norm=False,
                feat_drop=0.0,
                activation=None,
            )
            # 如果边有计数特征
            if 'cnt' in kg.edges[etype].data:
                num_cnt_embeddings = kg.edges[etype].data['cnt'].max() + 1  # 计算嵌入数量
                self.edge_embedding[etype] = nn.Embedding(
                    num_cnt_embeddings, embedding_dim
                )  # 创建边计数嵌入层
            self.vtype2eutypes[vtype].append((etype, utype))  # 添加边类型映射
            # 遍历所有目标节点类型
        for vtype in self.vtype2eutypes:
            self.linear_agg[vtype] = nn.Linear(embedding_dim, embedding_dim, bias=True)  # 聚合线性层
            self.linear_self[vtype] = nn.Linear(
                embedding_dim, embedding_dim, bias=False
            )  # 自连接线性层
            self.activation[vtype] = nn.ReLU() if relu else nn.PReLU(embedding_dim)  # 激活函数
            # 如果使用批归一化
        if self.batch_norm is not None:
            self.batch_norm.update({
                vtype: nn.BatchNorm1d(embedding_dim)  # 为每种节点类型创建批归一化层
                for vtype in self.vtype2eutypes
            })

    def forward(self, g, ft_src):
        if self.batch_norm is not None:  # 应用批归一化
            ft_src_f=ft_src
            ft_src = {}
            for ntype, ft in ft_src_f.items():
                if ft.size(0) == 1:  # batch size为1
                    ft_src[ntype] = ft  # 跳过BatchNorm
                else:
                    ft_src[ntype] = self.batch_norm[ntype](ft)
        if self.feat_drop is not None:  # 应用特征dropout
            ft_src = {ntype: self.feat_drop(ft) for ntype, ft in ft_src.items()}
        device = next(iter(ft_src.values())).device  # 获取设备信息
        # 获取目标节点特征
        # ft_dst = {
        #     vtype: ft_src[vtype][:g.number_of_dst_nodes(vtype)]
        #     for vtype in g.dsttypes
        # }  # number_of_dst_nodes获取该类型目标节点数量
        ft_dst = {}
        for vtype in g.dsttypes:
            num_dst_nodes = g.number_of_dst_nodes(vtype)
            if num_dst_nodes > 0 :
                ft_dst[vtype] = ft_src[vtype][:num_dst_nodes]
        feats = {}  # 初始化特征字典
        # 遍历每种目标节点类型
        for vtype, eutypes in self.vtype2eutypes.items():
            if vtype in ft_dst.keys():
                src_nid = []  # 源节点ID列表
                dst_nid = []  # 目标节点ID列表
                num_utypes_nodes = 0  # 源节点计数
                src_val = []  # 源节点值列表
                attn_score = []  # 注意力分数列表
                # 遍历每种边类型
                for etype, utype in eutypes:
                    sg = g[etype]  # 获取子图
                    ft_e = (
                        self.edge_embedding[etype](sg.edata['cnt'].to(device))
                        if etype in self.edge_embedding else None
                    )  # 获取边特征
                    e, v = self.edge_aggregate[etype](
                        sg,
                        ft_src[utype],
                        ft_dst[vtype],
                        ft_e=ft_e,
                        return_ev=True,
                    )  # 计算边注意力和值
                    uid, vid = sg.all_edges(form='uv', order='eid')  # 获取边连接的节点ID
                    src_nid.append(uid + num_utypes_nodes)  # 添加源节点ID
                    dst_nid.append(vid)  # 添加目标节点ID
                    num_utypes_nodes += sg.number_of_src_nodes()  # 更新源节点计数
                    src_val.append(v)  # 添加源节点值
                    attn_score.append(e)  # 添加注意力分数
                src_nid = torch.cat(src_nid, dim=0)  # 拼接源节点ID
                dst_nid = torch.cat(dst_nid, dim=0)  # 拼接目标节点ID
                # 创建异构图用于边softmax计算
                edge_softmax_g = dgl.heterograph(
                    data_dict={('utypes', 'etypes', 'vtype'): (src_nid, dst_nid)},
                    num_nodes_dict={
                        'utypes': num_utypes_nodes,
                        'vtype': g.number_of_dst_nodes(vtype)
                    },
                    device=device
                )
                src_val = torch.cat(src_val, dim=0)  # (num_utypes_nodes, num_heads, num_feats) # 拼接源节点值
                attn_score = torch.cat(attn_score, dim=0)  # (num_edges, num_heads, 1)# 拼接注意力分数
                attn_weight = F.edge_softmax(edge_softmax_g, attn_score)  # 计算注意力权重
                agg = F.u_mul_e_sum(edge_softmax_g, src_val, attn_weight)  # 聚合邻居信息
                agg = agg.view(g.number_of_dst_nodes(vtype), -1)  # 重塑聚合结果
                # 应用激活函数
                feats[vtype] = self.activation[vtype](
                    self.linear_agg[vtype](agg) + self.linear_self[vtype](ft_dst[vtype])  # 聚合和自连接
                )
        return feats  # 返回更新后的特征


class PreKnowledgeGraphEmbeddingLayer(nn.Module):
    """知识图谱嵌入层"""

    def __init__(
            self,
            knowledge_graph,  # 知识图谱
            node_feats,  # 节点特征维度
            num_layers,  # 层数
            residual=True,  # 是否使用残差连接
            batch_norm=True,  # 是否使用批归一化
            feat_drop=0.0,  # 特征dropout率
    ):
        super().__init__()
        # 创建多层异质注意力聚合层
        self.layers = nn.ModuleList([
            PreHeteroAttentionAggregationLayer(
                knowledge_graph,
                node_feats,
                batch_norm=batch_norm,
                feat_drop=feat_drop,
            ) for _ in range(num_layers)
        ])
        self.residual = residual  # 残差连接标志

    def forward(self, graphs, feats):
        for layer, g in zip(self.layers, graphs):  # 逐层前向传播
            out_feats = layer(g, feats)  # 获取当前层输出
            # 如果使用残差连接
            if self.residual:
                feats = {
                    ntype: out_feats[ntype] + feat[:len(out_feats[ntype])]
                    for ntype, feat in feats.items() if ntype in out_feats.keys()
                }  # 更新特征
            else:
                feats = out_feats  # 直接使用输出特征
        return feats  # 返回最终特征


"""同构图注意力聚合层"""
# 社交同构图注意力聚合层
class SocialHomoAttentionAggregationLayer(nn.Module):
    def __init__(
            self,
            qry_feats,  # 查询特征维度
            key_feats,  # 键特征维度
            val_feats,  # 值特征维度
            num_heads=1,  # 注意力头数
            feat_drop=0.0,  # 特征dropout率
            attn_drop=0.0,  # 注意力dropout率
            activation=None,  # 激活函数
            batch_norm=True,  # 是否使用批归一化
    ):
        super().__init__()
        if batch_norm:
            self.batch_norm_q = nn.BatchNorm1d(qry_feats)  # 查询特征批归一化
            self.batch_norm_k = nn.BatchNorm1d(key_feats)  # 键特征批归一化
        else:
            self.batch_norm_q = None
            self.batch_norm_k = None

        self.feat_drop = nn.Dropout(feat_drop)  # 特征dropout层
        self.attn_drop = nn.Dropout(attn_drop)  # 注意力dropout层

        self.fc_q = nn.Linear(qry_feats, val_feats, bias=True)  # 查询线性变换
        self.fc_k = nn.Linear(key_feats, val_feats, bias=False)  # 键线性变换
        self.fc_v = nn.Linear(qry_feats, val_feats, bias=False)  # 值线性变换
        self.attn_e = nn.Parameter(
            torch.randn(1, val_feats, dtype=torch.float), requires_grad=True
        )  # 注意力参数
        self.activation = activation  # 激活函数

        self.val_feats = val_feats  # 值特征维度
        self.num_heads = num_heads  # 注意力头数
        self.head_feats = val_feats // num_heads  # 每个头的特征维度

    def extra_repr(self):
        return '\n'.join([
            f'num_heads={self.num_heads}', f'(attn_e): Parameter(1, {self.val_feats})'
        ])  # 额外信息表示

    def forward(self, g, ft_q, ft_k, ft_e=None, return_ev=False):
        if self.batch_norm_q is not None:
            ft_q = self.batch_norm_q(ft_q)  # 查询特征批归一化
            ft_k = self.batch_norm_k(ft_k)  # 键特征批归一化
        # 查询特征、键特征归一化
        q = self.fc_q(self.feat_drop(ft_q))  # 查询特征变换
        k = self.fc_k(self.feat_drop(ft_k))  # 键特征变换
        v = self.fc_v(self.feat_drop(ft_q)).view(-1, self.num_heads, self.head_feats)  # 值特征变换并重塑
        e = F.u_add_v(g, q, k)  # 计算边注意力分数
        if ft_e is not None:
            e = e + ft_e  # 添加边特征
        e = (self.attn_e * torch.sigmoid(e)).view(-1, self.num_heads, self.head_feats).sum(
            -1, keepdim=True
        )  # 计算最终注意力分数
        if return_ev:
            return e, v  # 返回注意力分数和值
        a = self.attn_drop(edge_softmax(g, e))  # 计算注意力权重
        rst = F.u_mul_e_sum(g, v, a).view(-1, self.val_feats)  # 聚合邻居信息
        if self.activation is not None:
            rst = self.activation(rst)  # 应用激活函数
        return rst  # 返回聚合结果


class HomoAttentionAggregationLayer(nn.Module):
    def __init__(
            self,
            qry_feats,  # 查询特征维度
            key_feats,  # 键特征维度
            val_feats,  # 值特征维度
            num_heads=1,  # 注意力头数
            feat_drop=0.0,  # 特征dropout率
            attn_drop=0.0,  # 注意力dropout率
            activation=None,  # 激活函数
            batch_norm=True,  # 是否使用批归一化
    ):
        super().__init__()
        if batch_norm:
            self.batch_norm_q = nn.BatchNorm1d(qry_feats)  # 查询特征批归一化
            self.batch_norm_k = nn.BatchNorm1d(key_feats)  # 键特征批归一化
        else:
            self.batch_norm_q = None
            self.batch_norm_k = None

        self.feat_drop = nn.Dropout(feat_drop)  # 特征dropout层
        self.attn_drop = nn.Dropout(attn_drop)  # 注意力dropout层

        self.fc_q = nn.Linear(qry_feats, val_feats, bias=True)  # 查询线性变换
        self.fc_k = nn.Linear(key_feats, val_feats, bias=False)  # 键线性变换
        self.fc_v = nn.Linear(qry_feats, val_feats, bias=False)  # 值线性变换
        self.attn_e = nn.Parameter(
            torch.randn(1, val_feats, dtype=torch.float), requires_grad=True
        )  # 注意力参数
        self.activation = activation  # 激活函数

        self.val_feats = val_feats  # 值特征维度
        self.num_heads = num_heads  # 注意力头数
        self.head_feats = val_feats // num_heads  # 每个头的特征维度

    def extra_repr(self):
        return '\n'.join([
            f'num_heads={self.num_heads}', f'(attn_e): Parameter(1, {self.val_feats})'
        ])  # 额外信息表示

    def forward(self, g, ft_q, ft_k, ft_e=None, return_ev=False):
        if self.batch_norm_q is not None:
            ft_q = self.batch_norm_q(ft_q)  # 查询特征批归一化
            ft_k = self.batch_norm_k(ft_k)  # 键特征批归一化
        q = self.fc_q(self.feat_drop(ft_q))  # 查询特征变换
        k = self.fc_k(self.feat_drop(ft_k))  # 键特征变换
        v = self.fc_v(self.feat_drop(ft_q)).view(-1, self.num_heads, self.head_feats)  # 值特征变换并重塑
        # print("异构子图", g)
        e = F.u_add_v(g, q, k)  # 计算边注意力分数
        # print("异构边注意力计算成功")
        if ft_e is not None:
            e = e + ft_e  # 添加边特征
        e = (self.attn_e * torch.sigmoid(e)).view(-1, self.num_heads, self.head_feats).sum(
            -1, keepdim=True
        )  # 计算最终注意力分数
        if return_ev:
            return e, v  # 返回注意力分数和值
        a = self.attn_drop(edge_softmax(g, e))  # 计算注意力权重
        rst = F.u_mul_e_sum(g, v, a).view(-1, self.val_feats)  # 聚合邻居信息
        if self.activation is not None:
            rst = self.activation(rst)  # 应用激活函数
        return rst  # 返回聚合结果


class HeteroAttentionAggregationLayer(nn.Module):
    """异构图注意力聚合层"""

    def __init__(
            self,
            kg,  # 知识图谱
            embedding_dim,  # 嵌入维度
            num_heads=1,  # 注意力头数
            batch_norm=True,  # 是否使用批归一化
            feat_drop=0.0,  # 特征dropout率
            relu=False,  # 是否使用ReLU激活
    ):
        super().__init__()
        self.batch_norm = nn.ModuleDict() if batch_norm else None  # 批归一化层字典
        self.feat_drop = nn.Dropout(feat_drop) if feat_drop > 0 else None  # 特征dropout层
        self.edge_aggregate = nn.ModuleDict()  # 边聚合层字典
        self.edge_embedding = nn.ModuleDict()  # 边嵌入层字典
        self.linear_agg = nn.ModuleDict()  # 聚合线性层字典
        self.linear_self = nn.ModuleDict()  # 自连接线性层字典
        self.activation = nn.ModuleDict()  # 激活函数字典
        self.vtype2eutypes = defaultdict(list)  # 目标节点类型到边类型的映射
        for utype, etype, vtype in kg.canonical_etypes:  # 遍历所有规范边类型
            # 创建同质注意力聚合层
            self.edge_aggregate[etype] = HomoAttentionAggregationLayer(
                embedding_dim,
                embedding_dim,
                embedding_dim,
                num_heads=num_heads,
                batch_norm=False,
                feat_drop=0.0,
                activation=None,
            )
            # 如果边有计数特征
            if 'cnt' in kg.edges[etype].data:
                num_cnt_embeddings = kg.edges[etype].data['cnt'].max() + 1  # 计算嵌入数量
                self.edge_embedding[etype] = nn.Embedding(
                    num_cnt_embeddings, embedding_dim
                )  # 创建边计数嵌入层
            self.vtype2eutypes[vtype].append((etype, utype))  # 添加边类型映射
            # 遍历所有目标节点类型
        for vtype in self.vtype2eutypes:
            self.linear_agg[vtype] = nn.Linear(embedding_dim, embedding_dim, bias=True)  # 聚合线性层
            self.linear_self[vtype] = nn.Linear(
                embedding_dim, embedding_dim, bias=False
            )  # 自连接线性层
            self.activation[vtype] = nn.ReLU() if relu else nn.PReLU(embedding_dim)  # 激活函数
            # 如果使用批归一化
        if self.batch_norm is not None:
            self.batch_norm.update({
                vtype: nn.BatchNorm1d(embedding_dim)  # 为每种节点类型创建批归一化层
                for vtype in self.vtype2eutypes
            })

    def forward(self, g, ft_src):
        if self.batch_norm is not None:  # 应用批归一化
            ft_src_f = ft_src
            ft_src = {}
            for ntype, ft in ft_src_f.items():
                if ft.size(0) == 1:  # batch size为1
                    ft_src[ntype] = ft  # 跳过BatchNorm
                else:
                    ft_src[ntype] = self.batch_norm[ntype](ft)
        if self.feat_drop is not None:  # 应用特征dropout
            ft_src = {ntype: self.feat_drop(ft) for ntype, ft in ft_src.items()}
        device = next(iter(ft_src.values())).device  # 获取设备信息
        # 获取目标节点特征
        ft_dst = {
            vtype: ft_src[vtype][:g.number_of_dst_nodes(vtype)]
            for vtype in g.dsttypes
        }  # number_of_dst_nodes获取该类型目标节点数量
        feats = {}  # 初始化特征字典
        # 遍历每种目标节点类型
        for vtype, eutypes in self.vtype2eutypes.items():
            src_nid = []  # 源节点ID列表
            dst_nid = []  # 目标节点ID列表
            num_utypes_nodes = 0  # 源节点计数
            src_val = []  # 源节点值列表
            attn_score = []  # 注意力分数列表
            # 遍历每种边类型
            for etype, utype in eutypes:
                sg = g[etype]  # 获取子图
                ft_e = (
                    self.edge_embedding[etype](sg.edata['cnt'].to(device))
                    if etype in self.edge_embedding else None
                )  # 获取边特征
                e, v = self.edge_aggregate[etype](
                    sg,
                    ft_src[utype],
                    ft_dst[vtype],
                    ft_e=ft_e,
                    return_ev=True,
                )  # 计算边注意力和值
                uid, vid = sg.all_edges(form='uv', order='eid')  # 获取边连接的节点ID
                src_nid.append(uid + num_utypes_nodes)  # 添加源节点ID
                dst_nid.append(vid)  # 添加目标节点ID
                num_utypes_nodes += sg.number_of_src_nodes()  # 更新源节点计数
                src_val.append(v)  # 添加源节点值
                attn_score.append(e)  # 添加注意力分数
            src_nid = torch.cat(src_nid, dim=0)  # 拼接源节点ID
            dst_nid = torch.cat(dst_nid, dim=0)  # 拼接目标节点ID
            # 创建异构图用于边softmax计算
            edge_softmax_g = dgl.heterograph(
                data_dict={('utypes', 'etypes', 'vtype'): (src_nid, dst_nid)},
                num_nodes_dict={
                    'utypes': num_utypes_nodes,
                    'vtype': g.number_of_dst_nodes(vtype)
                },
                device=device
            )
            src_val = torch.cat(src_val, dim=0)  # (num_utypes_nodes, num_heads, num_feats) # 拼接源节点值
            attn_score = torch.cat(attn_score, dim=0)  # (num_edges, num_heads, 1)# 拼接注意力分数
            attn_weight = F.edge_softmax(edge_softmax_g, attn_score)  # 计算注意力权重
            agg = F.u_mul_e_sum(edge_softmax_g, src_val, attn_weight)  # 聚合邻居信息
            agg = agg.view(g.number_of_dst_nodes(vtype), -1)  # 重塑聚合结果
            # 应用激活函数
            feats[vtype] = self.activation[vtype](
                self.linear_agg[vtype](agg) + self.linear_self[vtype](ft_dst[vtype])  # 聚合和自连接
            )
        return feats  # 返回更新后的特征




class SocialHeteroAttentionAggregationLayer(nn.Module):
    """社交异构图注意力聚合层"""

    def __init__(
            self,
            kg,  # 知识图谱
            embedding_dim,  # 嵌入维度
            num_heads=1,  # 注意力头数
            batch_norm=True,  # 是否使用批归一化
            feat_drop=0.0,  # 特征dropout率
            relu=False,  # 是否使用ReLU激活
    ):
        super().__init__()
        self.batch_norm = nn.ModuleDict() if batch_norm else None  # 批归一化层字典
        self.feat_drop = nn.Dropout(feat_drop) if feat_drop > 0 else None  # 特征dropout层
        self.edge_aggregate = nn.ModuleDict()  # 边聚合层字典
        self.edge_embedding = nn.ModuleDict()  # 边嵌入层字典
        self.linear_agg = nn.ModuleDict()  # 聚合线性层字典
        self.linear_self = nn.ModuleDict()  # 自连接线性层字典
        self.activation = nn.ModuleDict()  # 激活函数字典
        self.vtype2eutypes = defaultdict(list)  # 目标节点类型到边类型的映射
        for utype, etype, vtype in kg.canonical_etypes:  # 遍历所有规范边类型
            # 创建同质注意力聚合层
            self.edge_aggregate[etype] = SocialHomoAttentionAggregationLayer(
                embedding_dim,
                embedding_dim,
                embedding_dim,
                num_heads=num_heads,
                batch_norm=False,
                feat_drop=0.0,
                activation=None,
            )
            # 如果边有计数特征
            if 'cnt' in kg.edges[etype].data:
                num_cnt_embeddings = kg.edges[etype].data['cnt'].max() + 1  # 计算嵌入数量
                self.edge_embedding[etype] = nn.Embedding(
                    num_cnt_embeddings, embedding_dim
                )  # 创建边计数嵌入层
            self.vtype2eutypes[vtype].append((etype, utype))  # 添加边类型映射
        for vtype in self.vtype2eutypes:

            self.linear_agg[vtype] = nn.Linear(embedding_dim, embedding_dim, bias=True)  # 聚合线性层
            self.linear_self[vtype] = nn.Linear(
                embedding_dim, embedding_dim, bias=False
            )  # 自连接线性层
            self.activation[vtype] = nn.ReLU() if relu else nn.PReLU(embedding_dim)  # 激活函数
            # 如果使用批归一化
        if self.batch_norm is not None:
            self.batch_norm.update({
                vtype: nn.BatchNorm1d(embedding_dim)  # 为每种节点类型创建批归一化层
                for vtype in self.vtype2eutypes
            })

    def forward(self, g, ft_src):
        if self.batch_norm is not None:  # 应用批归一化
            ft_src_f = ft_src
            ft_src = {}
            for ntype, ft in ft_src_f.items():
                if ft.size(0) == 1:  # batch size为1
                    ft_src[ntype] = ft  # 跳过BatchNorm
                else:
                    ft_src[ntype] = self.batch_norm[ntype](ft)
        if self.feat_drop is not None:  # 应用特征dropout
            ft_src = {ntype: self.feat_drop(ft) for ntype, ft in ft_src.items()}  # 随机dropout，形状不变
        device = next(iter(ft_src.values())).device  # 获取设备信息
        # 获取目标节点特征
        ft_dst = {
            vtype: ft_src[vtype][:g.number_of_dst_nodes(vtype)]
            for vtype in g.dsttypes
        }
        feats = {}  # 初始化特征字典
        # 遍历每种目标节点类型
        for vtype, eutypes in self.vtype2eutypes.items():
            src_nid = []  # 源节点ID列表
            dst_nid = []  # 目标节点ID列表
            num_utypes_nodes = 0  # 源节点计数
            src_val = []  # 源节点值列表
            attn_score = []  # 注意力分数列表
            # 遍历每种边类型
            for etype, utype in eutypes:
                sg = g[etype]  # 获取子图
                ft_e = (
                    self.edge_embedding[etype](sg.edata['cnt'].to(device))
                    if etype in self.edge_embedding else None
                )  # 获取边特征
                e, v = self.edge_aggregate[etype](
                    sg,
                    ft_src[utype],
                    ft_dst[vtype],
                    ft_e=ft_e,
                    return_ev=True,
                )  # 计算边注意力和值
                uid, vid = sg.all_edges(form='uv', order='eid')  # 获取边连接的节点ID
                src_nid.append(uid + num_utypes_nodes)  # 添加源节点ID
                dst_nid.append(vid)  # 添加目标节点ID
                num_utypes_nodes += sg.number_of_src_nodes()  # 更新源节点计数
                src_val.append(v)  # 添加源节点值
                attn_score.append(e)  # 添加注意力分数
            src_nid = torch.cat(src_nid, dim=0)  # 拼接源节点ID
            dst_nid = torch.cat(dst_nid, dim=0)  # 拼接目标节点ID
            # 创建异构图用于边softmax计算
            edge_softmax_g = dgl.heterograph(
                data_dict={('utypes', 'etypes', 'vtype'): (src_nid, dst_nid)},
                num_nodes_dict={
                    'utypes': num_utypes_nodes,
                    'vtype': g.number_of_dst_nodes(vtype)
                },
                device=device
            )
            src_val = torch.cat(src_val, dim=0)  # (num_utypes_nodes, num_heads, num_feats) # 拼接源节点值
            attn_score = torch.cat(attn_score, dim=0)  # (num_edges, num_heads, 1)# 拼接注意力分数
            attn_weight = F.edge_softmax(edge_softmax_g, attn_score)  # 计算注意力权重
            agg = F.u_mul_e_sum(edge_softmax_g, src_val, attn_weight)  # 聚合邻居信息
            agg = agg.view(g.number_of_dst_nodes(vtype), -1)  # 重塑聚合结果
            # 应用激活函数
            feats[vtype] = self.activation[vtype](
                self.linear_agg[vtype](agg) + self.linear_self[vtype](ft_dst[vtype])  # 聚合和自连接
            )
        return feats  # 返回更新后的特征


class SocialKnowledgeGraphEmbeddingLayer(nn.Module):
    """社交知识图谱嵌入层"""

    def __init__(
            self,
            social_knowledge_graph,  # 知识图谱
            node_feats,  # 节点特征维度
            num_layers,  # 层数
            residual=True,  # 是否使用残差连接
            batch_norm=True,  # 是否使用批归一化
            feat_drop=0.0,  # 特征dropout率
    ):
        super().__init__()
        # 创建多层异质注意力聚合层
        self.layers = nn.ModuleList([
            SocialHeteroAttentionAggregationLayer(
                social_knowledge_graph,
                node_feats,
                batch_norm=batch_norm,
                feat_drop=feat_drop,
            ) for _ in range(num_layers)
        ])
        self.residual = residual  # 残差连接标志

    def forward(self, graphs, feats):
        for layer, g in zip(self.layers, graphs):  # 逐层前向传播
            out_feats = layer(g, feats)  # 获取当前层输出
            if self.residual:
                feats = {
                    ntype: out_feats[ntype] + feat[:len(out_feats[ntype])]
                    for ntype, feat in feats.items()
                }  # 更新特征
            else:
                feats = out_feats  # 直接使用输出特征
        return feats  # 返回最终特征


class KnowledgeGraphEmbeddingLayer(nn.Module):
    """知识图谱嵌入层"""

    def __init__(
            self,
            knowledge_graph,  # 知识图谱
            node_feats,  # 节点特征维度
            num_layers,  # 层数
            residual=True,  # 是否使用残差连接
            batch_norm=True,  # 是否使用批归一化
            feat_drop=0.0,  # 特征dropout率
    ):
        super().__init__()
        # 创建多层异质注意力聚合层
        self.layers = nn.ModuleList([
            HeteroAttentionAggregationLayer(
                knowledge_graph,
                node_feats,
                batch_norm=batch_norm,
                feat_drop=feat_drop,
            ) for _ in range(num_layers)
        ])
        self.residual = residual  # 残差连接标志

    def forward(self, graphs, feats):
        for layer, g in zip(self.layers, graphs):  # 逐层前向传播
            out_feats = layer(g, feats)  # 获取当前层输出
            if self.residual:
                feats = {
                    ntype: out_feats[ntype] + feat[:len(out_feats[ntype])]
                    for ntype, feat in feats.items()
                }  # 更新特征
            else:
                feats = out_feats  # 直接使用输出特征
        return feats  # 返回最终特征


class SEFrame(nn.Module):
    """SEFrame模型主类"""

    def __init__(
            self,
            num_users,  # 用户数量
            num_items,  # 物品数量
            embedding_dim,  # 嵌入维度
            knowledge_graph,  # 知识图谱
            social_graph,  # 社交知识图谱
            num_layers,  # 层数
            batch_norm=True,  # 是否使用批归一化
            feat_drop=0.0,  # 特征dropout率
            **kwargs,
    ):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim, max_norm=1)  # 用户嵌入层
        self.user_indices = nn.Parameter(
            torch.arange(num_users, dtype=torch.long), requires_grad=False
        )  # 用户索引参数
        self.item_embedding = nn.Embedding(num_items, embedding_dim, max_norm=1)  # 物品嵌入层
        self.item_indices = nn.Parameter(
            torch.arange(num_items, dtype=torch.long), requires_grad=False
        )  # 物品索引参数
        self.knowledge_graph = knowledge_graph  # 知识图谱
        self.social_graph = social_graph  # 社交知识图谱
        # 知识图谱嵌入层
        self.KGE_layer = KnowledgeGraphEmbeddingLayer(
            knowledge_graph,
            embedding_dim,
            num_layers,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
        )
        self.SocialKGE_layer = SocialKnowledgeGraphEmbeddingLayer(
            social_graph,
            embedding_dim,
            num_layers,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
        )
        self.PreKGE_layer = PreKnowledgeGraphEmbeddingLayer(
            knowledge_graph,
            embedding_dim,
            num_layers,
            batch_norm=batch_norm,
            feat_drop=feat_drop,
        )

    def precompute_KG_embeddings(self):
        """预计算知识图谱嵌入"""
        self.eval()  # 设置为评估模式
        kg_device = self.knowledge_graph.device  # 获取知识图谱设备
        ft_device = self.user_indices.device  # 获取特征设备
        # 如果设备不一致
        if kg_device != ft_device:
            logging.debug(f'Copying knowledge graph from {kg_device} to {ft_device}')  # 日志记录
            self.knowledge_graph = self.knowledge_graph.to(ft_device)  # 转移知识图谱到特征设备

        # 禁用梯度计算
        with torch.no_grad():
            graphs = [self.knowledge_graph] * len(self.KGE_layer.layers)  # 创建图列表
            social_graphs = [self.social_graph] * len(self.SocialKGE_layer.layers)  # 创建社交图列表

            # 获取知识图谱中实际存在的用户和物品节点
            try:
                kg_num_users = self.knowledge_graph.num_nodes('user')
                kg_num_items = self.knowledge_graph.num_nodes('item')

                # 确保知识图谱的节点数不超过嵌入层的大小
                if kg_num_users > self.user_embedding.num_embeddings or kg_num_items > self.item_embedding.num_embeddings:
                    kg_num_users = min(kg_num_users, self.user_embedding.num_embeddings)
                    kg_num_items = min(kg_num_items, self.item_embedding.num_embeddings)

                # 使用实际存在的节点索引
                actual_user_indices = torch.arange(kg_num_users, dtype=torch.long, device=ft_device)
                actual_item_indices = torch.arange(kg_num_items, dtype=torch.long, device=ft_device)

                feats = {
                    'user': self.user_embedding(actual_user_indices),
                    'item': self.item_embedding(actual_item_indices),
                }  # 创建特征字典

                # social_feats = {
                #     'user': self.user_embedding(actual_user_indices)
                # }  # 创建特征字典

                self.KG_embeddings = self.KGE_layer(graphs, feats)

                # 设置 PreKG_embeddings
                Pre_feats = {
                    'user': self.user_embedding(actual_user_indices),
                }
                self.PreKG_embeddings = Pre_feats

            except Exception as e:
                import traceback
                traceback.print_exc()
                # 创建默认的嵌入
                feats = {
                    'user': self.user_embedding(self.user_indices),
                    'item': self.item_embedding(self.item_indices),
                }

                Pre_feats={
                    'user': self.user_embedding(self.user_indices),
                }
                self.KG_embeddings = feats
                self.PreKG_embeddings = Pre_feats

    def forward(self, inputs,extra_inputs,social_feats_dynamic,type='pre'):
        # 如果没有额外输入->没有子图（推理阶段）
        if extra_inputs is None:
            if type == 'pre':
                if not hasattr(self, 'KG_embeddings'):
                    self.precompute_KG_embeddings()
                uids, padded_seqs, pos, g, social_graphs, social_used_nodes, pre_graphs, pre_used_nodes = inputs[:8]
                pre_feats = {
                    'user': self.user_embedding(pre_used_nodes['user']),
                    'item': self.item_embedding(pre_used_nodes['item']),
                }
                pre_graphs_feats = self.PreKGE_layer(pre_graphs, pre_feats)
                return self.KG_embeddings, pre_graphs_feats #在输入为空时PreKG_embeddings并不使用
            if type == 'social':
                uids, padded_seqs, pos, g, social_graphs, social_used_nodes, pre_graphs, pre_used_nodes = inputs[:8]
                social_feats = {
                    'user': social_feats_dynamic,
                }  # 创建社交特征字典
                social_graphs_feats = self.SocialKGE_layer(social_graphs, social_feats)
                return social_graphs_feats  # 返回知识图谱嵌入层输出

        # 额外输入，子图训练，训练阶段
        else:
            if type == 'pre':
                uids, padded_seqs, pos, g, social_graphs, social_used_nodes, pre_graphs, pre_used_nodes = inputs[:8]
                graphs, used_nodes= extra_inputs  # 解包输入
                feats = {
                    'user': self.user_embedding(used_nodes['user']),
                    'item': self.item_embedding(used_nodes['item']),
                }
                pre_feats = {
                    'user': self.user_embedding(pre_used_nodes['user']),
                    'item': self.item_embedding(pre_used_nodes['item']),
                }

                graphs_feats = self.KGE_layer(graphs, feats)

                pre_graphs_feats = self.PreKGE_layer(pre_graphs, pre_feats)

                return graphs_feats, pre_graphs_feats  # 返回知识图谱嵌入层输出

            if type == 'social':
                uids, padded_seqs, pos, g, social_graphs, social_used_nodes, pre_graphs, pre_used_nodes = inputs[:8]
                social_feats = {
                    'user': social_feats_dynamic,
                }  # 创建社交特征字典

                social_graphs_feats = self.SocialKGE_layer(social_graphs, social_feats)
                return  social_graphs_feats # 返回知识图谱嵌入层输出



