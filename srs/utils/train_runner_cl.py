from collections import defaultdict
import logging
import time
import torch
from torch import nn, optim
import torch.nn.functional as F
import numpy as np
import faiss

class KMeans(object):
    def __init__(self, num_cluster, seed, hidden_size, gpu_id=0, device="cpu"):
        self.seed = seed
        self.num_cluster = min(num_cluster, 2000)  # 限制最大聚类数量以减少内存使用
        self.max_points_per_centroid = 2048  # 减少每个质心的最大点数
        self.min_points_per_centroid = 10  # 设置最小点数避免空聚类
        self.gpu_id = gpu_id
        self.device = device
        self.first_batch = True
        self.hidden_size = hidden_size
        self.clus, self.index = self.__init_cluster(self.hidden_size)
        self.centroids = []

    def __init_cluster(
        self, hidden_size, verbose=False, niter=20, nredo=5, max_points_per_centroid=4096, min_points_per_centroid=0
    ):
        clus = faiss.Clustering(hidden_size, self.num_cluster)
        clus.verbose = verbose
        clus.niter = niter
        clus.nredo = nredo
        clus.seed = self.seed
        clus.max_points_per_centroid = max_points_per_centroid
        clus.min_points_per_centroid = min_points_per_centroid

        # 优先使用CPU版本FAISS以避免CUBLAS内存问题
        try:
            index = faiss.IndexFlatL2(hidden_size)
        except Exception as e:
            try:
                # 如果CPU版本失败，尝试GPU版本但使用更保守的设置
                res = faiss.StandardGpuResources()
                # 设置更小的临时内存限制来避免CUBLAS错误
                res.setTempMemory(64 * 1024 * 1024)
                cfg = faiss.GpuIndexFlatConfig()
                cfg.useFloat16 = True  # 启用float16减少内存使用
                cfg.device = self.gpu_id
                index = faiss.GpuIndexFlatL2(res, hidden_size, cfg)
            except Exception as gpu_e:
                index = faiss.IndexFlatL2(hidden_size)
        
        return clus, index

    def train(self, x):
        # 确保样本数大于聚类数，并限制最大样本数以避免内存问题
        if x.shape[0] > self.num_cluster:
            max_samples = min(x.shape[0], self.num_cluster * 50)
            if x.shape[0] > max_samples:
                indices = np.random.choice(x.shape[0], max_samples, replace=False)
                x = x[indices]
            
            try:
                self.clus.train(x, self.index)
            except Exception as e:
                # 如果训练失败，创建随机质心
                centroids = np.random.randn(self.num_cluster, self.hidden_size).astype(np.float32)
                centroids = torch.Tensor(centroids).to(self.device)
                self.centroids = nn.functional.normalize(centroids, p=2, dim=1)
                return
        else:
            # 样本数不足时，创建随机质心
            centroids = np.random.randn(self.num_cluster, self.hidden_size).astype(np.float32)
            centroids = torch.Tensor(centroids).to(self.device)
            self.centroids = nn.functional.normalize(centroids, p=2, dim=1)
            return
            
        try:
            centroids = faiss.vector_to_array(self.clus.centroids).reshape(self.num_cluster, self.hidden_size)
            # convert to cuda Tensors for broadcast
            centroids = torch.Tensor(centroids).to(self.device)
            self.centroids = nn.functional.normalize(centroids, p=2, dim=1)
        except Exception as e:
            centroids = np.random.randn(self.num_cluster, self.hidden_size).astype(np.float32)
            centroids = torch.Tensor(centroids).to(self.device)
            self.centroids = nn.functional.normalize(centroids, p=2, dim=1)

    def query(self, x):
        if x.shape[1] != self.hidden_size:
            # 如果维度不匹配，使用随机分配
            seq2cluster = np.random.randint(0, self.num_cluster, size=x.shape[0])
            seq2cluster = torch.LongTensor(seq2cluster).to(self.device)
            return seq2cluster, self.centroids[seq2cluster]
        
        try:
            D, I = self.index.search(x, 1)
            seq2cluster = [int(n[0]) for n in I]
            seq2cluster = torch.LongTensor(seq2cluster).to(self.device)
            return seq2cluster, self.centroids[seq2cluster]
        except Exception as e:
            # 如果查询失败，使用随机分配
            seq2cluster = np.random.randint(0, self.num_cluster, size=x.shape[0])
            seq2cluster = torch.LongTensor(seq2cluster).to(self.device)
            return seq2cluster, self.centroids[seq2cluster]
    

class PCLoss(nn.Module):
    """ Reference: https://github.com/salesforce/PCL/blob/018a929c53fcb93fd07041b1725185e1237d2c0e/pcl/builder.py#L168
    """

    def __init__(self, temperature, device, contrast_mode="all"):
        super(PCLoss, self).__init__()
        self.contrast_mode = contrast_mode
        self.criterion = NCELoss(temperature, device)

    def forward(self, batch_sample_one, batch_sample_two, intents, intent_ids):
        """
        features: 
        intents: num_clusters x batch_size x hidden_dims
        """
        # instance contrast with prototypes
        mean_pcl_loss = 0
        # do de-noise
        if intent_ids is not None:
            for intent, intent_id in zip(intents, intent_ids):
                pos_one_compare_loss = self.criterion(batch_sample_one, intent, intent_id)
                pos_two_compare_loss = self.criterion(batch_sample_two, intent, intent_id)
                mean_pcl_loss += pos_one_compare_loss
                mean_pcl_loss += pos_two_compare_loss
            mean_pcl_loss /= 2 * len(intents)
        # don't do de-noise
        else:
            for intent in intents:
                pos_one_compare_loss = self.criterion(batch_sample_one, intent, intent_ids=None)
                pos_two_compare_loss = self.criterion(batch_sample_two, intent, intent_ids=None)
                mean_pcl_loss += pos_one_compare_loss
                mean_pcl_loss += pos_two_compare_loss
            mean_pcl_loss /= 2 * len(intents)
        return mean_pcl_loss


class NCELoss(nn.Module):
    def __init__(self, temperature, device):
        super(NCELoss, self).__init__()
        self.device = device
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.temperature = temperature
        self.cossim = nn.CosineSimilarity(dim=-1).to(self.device)

    def compute_stable_ce_loss(self, logits, labels, criterion, num_classes):
        nan_count = torch.isnan(logits).sum().item()
        inf_count = torch.isinf(logits).sum().item()
        
        if nan_count > 0:
            logits = torch.nan_to_num(logits, nan=0.0)
            
        if inf_count > 0:
            logits = torch.nan_to_num(logits, posinf=5.0, neginf=-5.0)

        logits = torch.clamp(logits, min=-15.0, max=15.0)
        
        invalid_labels = (labels >= num_classes) | (labels < 0)
        if invalid_labels.any():
            valid_mask = ~invalid_labels
            if valid_mask.sum() > 0:
                logits = logits[valid_mask]
                labels = labels[valid_mask]
            else:
                return torch.tensor(0.0, device=logits.device, requires_grad=True)

        if logits.shape[0] == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        try:
            loss = criterion(logits, labels)
            if torch.isnan(loss) or torch.isinf(loss):
                return torch.tensor(0.0, device=logits.device, requires_grad=True)
            return loss
        except Exception as e:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

    # #modified based on impl: https://github.com/ae-foster/pytorch-simclr/blob/dc9ac57a35aec5c7d7d5fe6dc070a975f493c1a5/critic.py#L5
    def forward(self, batch_sample_one, batch_sample_two, intent_ids=None):
        if batch_sample_one.dim() != 2:
            batch_sample_one = batch_sample_one.view(batch_sample_one.shape[0], -1)
        if batch_sample_two.dim() != 2:
            batch_sample_two = batch_sample_two.view(batch_sample_two.shape[0], -1)
            
        if batch_sample_one.shape[1] != batch_sample_two.shape[1]:
            min_dim = min(batch_sample_one.shape[1], batch_sample_two.shape[1])
            batch_sample_one = batch_sample_one[:, :min_dim]
            batch_sample_two = batch_sample_two[:, :min_dim]

        try:
            batch_sample_one_norm = F.normalize(batch_sample_one, p=2, dim=1)
            batch_sample_two_norm = F.normalize(batch_sample_two, p=2, dim=1)
            
            sim11 = torch.matmul(batch_sample_one_norm, batch_sample_one_norm.T) / self.temperature
            sim22 = torch.matmul(batch_sample_two_norm, batch_sample_two_norm.T) / self.temperature
            sim12 = torch.matmul(batch_sample_one_norm, batch_sample_two_norm.T) / self.temperature
            
            sim11 = torch.clamp(sim11, min=-10, max=10)
            sim22 = torch.clamp(sim22, min=-10, max=10)
            sim12 = torch.clamp(sim12, min=-10, max=10)
        except RuntimeError as e:
            raise e
        d = sim12.shape[-1]
        # avoid contrast against positive intents
        if intent_ids is not None:
            intent_ids = intent_ids.contiguous().view(-1, 1)
            mask_11_22 = torch.eq(intent_ids, intent_ids.T).long().to(self.device)
            sim11[mask_11_22 == 1] = float("-inf")
            sim22[mask_11_22 == 1] = float("-inf")
            eye_metrix = torch.eye(d, dtype=torch.long).to(self.device)
            mask_11_22[eye_metrix == 1] = 0
            sim12[mask_11_22 == 1] = float("-inf")
        else:
            mask = torch.eye(d, dtype=torch.long).to(self.device)
            sim11[mask == 1] = float("-inf")
            sim22[mask == 1] = float("-inf")

        # 替换-inf为大的负数，避免NaN传播
        sim11 = torch.where(torch.isinf(sim11), torch.full_like(sim11, -50.0), sim11)
        sim22 = torch.where(torch.isinf(sim22), torch.full_like(sim22, -50.0), sim22)
        sim12 = torch.where(torch.isinf(sim12), torch.full_like(sim12, -50.0), sim12)
        
        sim11 = torch.nan_to_num(sim11, nan=0.0)
        sim22 = torch.nan_to_num(sim22, nan=0.0)
        sim12 = torch.nan_to_num(sim12, nan=0.0)
        
        raw_scores1 = torch.cat([sim12, sim11], dim=-1)
        raw_scores2 = torch.cat([sim22, sim12.transpose(-1, -2)], dim=-1)
        
        raw_scores1 = torch.nan_to_num(raw_scores1, nan=0.0)
        raw_scores2 = torch.nan_to_num(raw_scores2, nan=0.0)
        
        logits = torch.cat([raw_scores1, raw_scores2], dim=-2)
        
        logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
        logits = torch.clamp(logits, min=-20.0, max=20.0)
        
        labels = torch.arange(2 * d, dtype=torch.long, device=logits.device)
        nce_loss = self.compute_stable_ce_loss(logits, labels, self.criterion, logits.size(1))
        return nce_loss


def evaluate(model, data_loader, prepare_batch, Ks=[20]):
    model.eval()
    results = defaultdict(float)
    max_K = max(Ks)
    num_samples = 0
    with torch.no_grad():
        for batch in data_loader:
            inputs,labels = prepare_batch(batch)
            _, logits,diffuloss = model(*inputs)
            batch_size = logits.size(0)
            num_samples += batch_size
            topk = torch.topk(logits, k=max_K, sorted=True)[1]
            labels = labels.unsqueeze(-1)
            for K in Ks:
                hit_ranks = torch.where(topk[:, :K] == labels)[1] + 1
                hit_ranks = hit_ranks.float().cpu()
                results[f'HR@{K}'] += hit_ranks.numel()
                results[f'MRR@{K}'] += hit_ranks.reciprocal().sum().item()
                results[f'NDCG@{K}'] += torch.log2(1 + hit_ranks).reciprocal().sum().item()

    for metric in results:
        results[metric] /= num_samples
    return results


def fix_weight_decay(model, ignore_list=['bias', 'batch_norm']):
    decay = []
    no_decay = []
    logging.debug('ignore weight decay for ' + ', '.join(ignore_list))
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(map(lambda x: x in name, ignore_list)):
            no_decay.append(param)
        else:
            decay.append(param)
    params = [{'params': decay}, {'params': no_decay, 'weight_decay': 0}]
    return params


def print_results(log_file, *results_list):
    metrics = list(results_list[0][1].keys())
    logging.warning('Metric\t' + '\t'.join(metrics))
    with open(log_file, 'a') as f:
        f.write('Metric\t' + '\t'.join(metrics))
        f.write('\n')
        for name, results in results_list:
            logging.warning(
                name + '\t' +
                '\t'.join([f'{round(results[metric] * 100, 2):.2f}' for metric in metrics])
            )
            f.write(
                name + '\t' +
                '\t'.join([f'{round(results[metric] * 100, 2):.2f}' for metric in metrics]) 
            )
            f.write('\n')


class TrainRunnerCL:
    def __init__(
        self,
        train_loader,
        valid_loader,
        test_loader,
        cluster_dataloader,
        gpu_id,
        model,
        prepare_batch,
        log_file,
        num_cluster,
        alpha,
        beta,
        embedding_dim,
        cluster_interval,
        hybrid_epoch,
        online_similarity_model,
            num_items,
        Ks=[20],
        lr=1e-3,
        weight_decay=0,
        ignore_list=None,
        patience=2,
        OTF=False,
        diffusion_weight=0.4,
        **kwargs,
    ):
        self.diffusion_weight = diffusion_weight
        self.model = model
        self.device = next(model.parameters()).device
        self.configure_optimizer(weight_decay, ignore_list, lr)
        self.criterion = nn.CrossEntropyLoss()

        self.hybrid_epoch = hybrid_epoch
        if hybrid_epoch >= 1:
            self.online_similarity_model = online_similarity_model

        self.configure_dataloaders(train_loader, cluster_dataloader)

        self.valid_loader = valid_loader
        self.test_loader = test_loader
        self.prepare_batch = prepare_batch
        self.Ks = Ks
        self.epoch = 0
        self.batch = 0
        self.patience = max(patience, 2)
        self.precompute = hasattr(model, 'KGE_layer') and not OTF

        self.log_file = log_file
        self.cluster_interval = cluster_interval
        self.num_intent_clusters = num_cluster
        self.alpha = alpha
        self.beta = beta * 0.1

        self.embedding_dim = embedding_dim

        self.num_classes=num_items

        # 延迟初始化聚类环境，确保模型已经完全初始化

        self.gpu_id = gpu_id
        self.clusters_initialized = False

    def compute_stable_ce_loss(self, logits, labels, criterion, num_classes):
        nan_count = torch.isnan(logits).sum().item()
        inf_count = torch.isinf(logits).sum().item()
        
        if nan_count > 0:
            logits = torch.nan_to_num(logits, nan=0.0)
            
        if inf_count > 0:
            logits = torch.nan_to_num(logits, posinf=5.0, neginf=-5.0)

        logits = torch.clamp(logits, min=-15.0, max=15.0)
        
        invalid_labels = (labels >= num_classes) | (labels < 0)
        if invalid_labels.any():
            valid_mask = ~invalid_labels
            if valid_mask.sum() > 0:
                logits = logits[valid_mask]
                labels = labels[valid_mask]
            else:
                return torch.tensor(0.0, device=logits.device, requires_grad=True)

        if logits.shape[0] == 0:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)
        
        try:
            loss = criterion(logits, labels)
            if torch.isnan(loss) or torch.isinf(loss):
                return torch.tensor(0.0, device=logits.device, requires_grad=True)
            return loss
        except Exception as e:
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

    def configure_optimizer(self, weight_decay, ignore_list, lr):
        params=self.model.parameters()
        if weight_decay > 0:
            params = fix_weight_decay(self.model, ignore_list) if ignore_list else self.model.parameters()
        self.optimizer = optim.Adam(params, lr=lr, weight_decay=weight_decay)

    def configure_dataloaders(self, train_loader, cluster_dataloader):
        if isinstance(train_loader, list):
            self.train_loader1, self.train_loader2 = train_loader
            self.cluster_dataloader1, self.cluster_dataloader2 = cluster_dataloader
        else:
            self.train_loader = self.cluster_dataloader = train_loader


    def setup_cluster_environment(self):
        if self.clusters_initialized:
            return
            
        self.device = torch.device(f"cuda:{self.gpu_id}") if (self.gpu_id is not None and self.gpu_id >= 0 and torch.cuda.is_available()) else torch.device("cpu")
        
        if self.num_intent_clusters != 0:
            self.clusters = [self.initialize_cluster()]
            self.temperature = 0.1
            self.cf_criterion = NCELoss(self.temperature, self.device)
            self.pcl_criterion = PCLoss(self.temperature, self.device)
            self.clusters_initialized = True
        else:
            self.clusters = []
            self.clusters_initialized = True

    def initialize_cluster(self):
        embedding_dim = getattr(self.model, 'embedding_dim', self.embedding_dim)
        return KMeans(
            num_cluster=self.num_intent_clusters,
            seed=1024,
            hidden_size=embedding_dim,
            gpu_id=self.gpu_id,
            device=self.device,
        )

    def handle_hybrid_training(self, epoch):
        if self.hybrid_epoch > 1:
            if epoch <= self.hybrid_epoch:
                self.cluster_dataloader = self.cluster_dataloader1
                self.train_loader = self.train_loader1
            else:
                self.cluster_dataloader = self.cluster_dataloader2
                self.train_loader = self.train_loader2
                self.online_similarity_model.update_embedding_matrix(self.model.item_embedding)
        elif self.hybrid_epoch == 1:
            self.online_similarity_model.update_embedding_matrix(self.model.item_embedding)

    def log_action(self, message):
        with open(self.log_file, 'a') as f:
            f.write(message)

    def collect_cluster_data(self):
        kmeans_training_data = []
        self.model.eval()
        batch_no = 0
        max_batches = 50

        with torch.no_grad():
            for batch in self.cluster_dataloader:
                if batch_no >= max_batches:
                    break
                try:
                    (inputs, extra_inputs), (augmented_inputs, augmented_extra_inputs), labels = batch
                    inputs = inputs[0]
                    inputs = self.prepare_batch(inputs)
                    if extra_inputs is not None:
                        extra_inputs = extra_inputs[0]
                        blocks, seeds = extra_inputs
                        blocks = self.prepare_batch(blocks)
                        seeds = self.prepare_batch(seeds)
                        extra_inputs = (blocks, seeds)
                    sequence_output, _, diffuloss = self.model(inputs, extra_inputs)
                    sequence_output = sequence_output.detach().cpu().numpy()
                    kmeans_training_data.append(sequence_output)
                    batch_no += 1
                    
                    if batch_no % 10 == 0:
                        torch.cuda.empty_cache()
                        
                except Exception as e:
                    continue
                    
        if not kmeans_training_data:
            embedding_dim = getattr(self.model, 'embedding_dim', 64)
            return np.random.randn(1000, embedding_dim).astype(np.float32)
            
        concatenated_data = np.concatenate(kmeans_training_data, axis=0)
        return concatenated_data

    def train_clusters(self, kmeans_training_data):
        self.log_action("Training Clusters:\n")
        for i, cluster in enumerate(self.clusters):
            cluster.train(kmeans_training_data)
            self.clusters[i] = cluster

    def perform_clustering_if_needed(self, epoch):
        if self.num_intent_clusters != 0 and epoch % self.cluster_interval == 0:
            self.setup_cluster_environment()
            
            self.log_action("Preparing Clustering:\n")
            kmeans_training_data = self.collect_cluster_data()
            self.train_clusters(kmeans_training_data)
            del kmeans_training_data
            import gc
            gc.collect()
        

    def train(self, epochs, log_interval=100):
        best_results, report_results = defaultdict(float), defaultdict(float)
        bad_counter, t, mean_loss = 0, time.time(), 0
        for epoch in range(epochs):
            self.handle_hybrid_training(epoch)
            self.perform_clustering_if_needed(epoch)

            self.log_action("Performing Rec model Training:\n")
            self.model.train()
            train_ts = time.time()
            batch_num = 0
            for batch in self.train_loader:
                (inputs, extra_inputs), (augmented_inputs, augmented_extra_inputs), labels = batch
                inputs = inputs[0]  # 解包外层包装得到[uids, padded_seqs, pos, g]
                inputs = self.prepare_batch(inputs)
                # 处理extra_inputs保持元组格式（先解包外层包装）
                if extra_inputs is not None:
                    extra_inputs = extra_inputs[0]
                    blocks, seeds = extra_inputs
                    blocks = self.prepare_batch(blocks)
                    seeds = self.prepare_batch(seeds)
                    extra_inputs = (blocks, seeds)
                
                augmented_inputs = augmented_inputs[0]
                augmented_inputs = self.prepare_batch(augmented_inputs)
                if augmented_extra_inputs is not None:
                    augmented_extra_inputs = augmented_extra_inputs[0]
                    aug_blocks, aug_seeds = augmented_extra_inputs
                    aug_blocks = self.prepare_batch(aug_blocks)
                    aug_seeds = self.prepare_batch(aug_seeds)
                    augmented_extra_inputs = (aug_blocks, aug_seeds)
                
                labels = labels.to(self.device)
                
                self.optimizer.zero_grad()
                # ---------- recommendation task ---------------#
                sequence_output,logits,diffuloss = self.model(inputs, extra_inputs)
                ce_loss = self.criterion(logits, labels)
                
                diffusion_loss = self.diffusion_weight * diffuloss
                loss = ce_loss + diffusion_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                self.optimizer.step()
                mean_loss += loss.item() / log_interval

                batch_num += 1


                if self.batch > 0 and self.batch % log_interval == 0:
                    logging.info(
                        f'Batch {self.batch}: Loss = {mean_loss:.4f}, Elapsed Time = {time.time() - t:.2f}'
                    )
                    t = time.time()
                    mean_loss = 0

                self.batch += 1
            
            eval_ts = time.time()
            logging.debug(
                f'Training time per {log_interval} batches: '
                f'{(eval_ts - train_ts) / len(self.train_loader) * log_interval:.2f}s'
            )
            if self.precompute:
                ts = time.time()
                self.model.precompute_KG_embeddings()
                te = time.time()
                logging.debug(f'Precomuting KG embeddings took {te - ts:.2f}s')

            # 评估和早停检查
            ts = time.time()
            valid_results = evaluate(
                self.model, self.valid_loader, self.prepare_batch, self.Ks
            )
            test_results = evaluate(
                self.model, self.test_loader, self.prepare_batch, self.Ks
            )
            if self.precompute:
                self.model.KG_embeddings = None
                torch.cuda.empty_cache()
            te = time.time()
            num_batches = len(self.valid_loader) + len(self.test_loader)
            logging.debug(
                f'Evaluation time per {log_interval} batches: '
                f'{(te - ts) / num_batches * log_interval:.2f}s'
            )

            logging.warning(f'Epoch {self.epoch}:')
            with open(self.log_file, 'a') as f:
                f.write(f'Epoch {self.epoch}:\n')
            
            print_results(self.log_file, ('Valid', valid_results), ('Test', test_results))

            any_better_result = False
            for metric in valid_results:
                if valid_results[metric] > best_results[metric]:
                    best_results[metric] = valid_results[metric]
                    report_results[metric] = test_results[metric]
                    any_better_result = True
            if any_better_result:
                bad_counter = 0
            else:
                bad_counter += 1
                if bad_counter == self.patience:
                    break
            self.epoch += 1
            t += time.time() - eval_ts

        print_results(self.log_file, ('Report', report_results))


