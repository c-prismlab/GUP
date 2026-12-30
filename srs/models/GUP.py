import math
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import dgl

from srs.layers.seframe import SEFrame
from srs.utils.data.collate import CollateFnContrativeLearning
from srs.utils.data.load import BatchSampler
from srs.utils.Dict import Dict
from srs.utils.prepare_batch import prepare_batch_factory_recursive
from srs.utils.data.transform import seq_to_weighted_graph


class DiffusionProcess(nn.Module):
    def __init__(self, noise_schedule, noise_scale, noise_min, noise_max, steps, device,
                 keep_num=10):
        super(DiffusionProcess, self).__init__()
        if steps < 1:
            raise ValueError('The diffusion horizon must be positive.')
        self.noise_schedule = noise_schedule
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.device = device

        self.keep_num = keep_num
        self.Lt_record = torch.zeros(steps, keep_num, dtype=torch.float64).to(device)
        self.Lt_count = torch.zeros(steps, dtype=int).to(device)
        self.beta_nums = torch.tensor(self.betas_num(), dtype=torch.float64).to(self.device)

        assert len(self.beta_nums.shape) == 1, "betas must be 1-D"
        assert len(self.beta_nums) == self.steps, "num of betas must equal to diffusion steps"
        if not ((self.beta_nums > 0).all() and (self.beta_nums < 1).all()):
            raise ValueError('Diffusion variances must be strictly between zero and one.')

        alphas = 1.0 - self.beta_nums
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

        ones_first = torch.ones(1, dtype=self.alphas_cumprod.dtype, device=self.device)
        zeros_last = torch.zeros(1, dtype=self.alphas_cumprod.dtype, device=self.device)
        self.alphas_cumprod_prev = torch.cat([ones_first, self.alphas_cumprod[:-1]], dim=0)  # (steps,)
        self.alphas_cumprod_next = torch.cat([self.alphas_cumprod[1:], zeros_last], dim=0)  # (steps,)

        self.sqrt_alphas_cumprod = torch.sqrt(torch.clamp(self.alphas_cumprod, min=1e-8))
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(torch.clamp(1.0 - self.alphas_cumprod, min=1e-8))
        self.log_one_minus_alphas_cumprod = torch.log(torch.clamp(1.0 - self.alphas_cumprod, min=1e-8))
        self.sqrt_recip_alphas_cumprod = torch.sqrt(torch.clamp(1.0 / self.alphas_cumprod, min=1, max=1e8))
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(torch.clamp(1.0 / self.alphas_cumprod - 1, min=0, max=1e8))

        denominator = torch.clamp(1.0 - self.alphas_cumprod, min=1e-8)
        self.posterior_variance = (
            self.beta_nums * (1.0 - self.alphas_cumprod_prev) / denominator
        )
        first_var = self.posterior_variance[1:2] if self.steps > 1 else self.posterior_variance[:1]
        rest_vars = self.posterior_variance[1:]
        clipped_variance = torch.clamp(torch.cat([first_var, rest_vars], dim=0), min=1e-8)
        self.posterior_log_variance_clipped = torch.log(clipped_variance)

        self.posterior_mean_coef1 = (
            self.beta_nums * torch.sqrt(torch.clamp(self.alphas_cumprod_prev, min=1e-8)) / denominator
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(torch.clamp(alphas, min=1e-8)) / denominator
        )
        for name in (
            'Lt_record', 'Lt_count', 'beta_nums', 'alphas_cumprod',
            'alphas_cumprod_prev', 'alphas_cumprod_next', 'sqrt_alphas_cumprod',
            'sqrt_one_minus_alphas_cumprod', 'log_one_minus_alphas_cumprod',
            'sqrt_recip_alphas_cumprod', 'sqrt_recipm1_alphas_cumprod',
            'posterior_variance', 'posterior_log_variance_clipped',
            'posterior_mean_coef1', 'posterior_mean_coef2',
        ):
            self.register_buffer(name, self.__dict__.pop(name))

    def betas_num(self):
        st_bound = self.noise_scale * self.noise_min
        e_bound = self.noise_scale * self.noise_max
        if self.noise_schedule == "linear":
            return np.linspace(st_bound, e_bound, self.steps, dtype=np.float64)
        else:
            return betas_from_linear_variance(self.steps, np.linspace(st_bound, e_bound, self.steps, dtype=np.float64))

    def caculate_losses(self, model, emb_s, guide):
        ts, _ = self.sample_timesteps(emb_s.size(0), emb_s.device, 'uniform')
        noise = torch.randn_like(emb_s)
        emb_t = self.forward_process(emb_s, ts, noise)
        predicted_noise = model(emb_t, ts, guide)
        return {
            "loss": (noise - predicted_noise).square().flatten(1).sum(dim=1),
            "pred_xstart": self._predict_xstart_from_eps(emb_t, ts, predicted_noise),
        }

    def p_sample(self, model, emb_s, steps, guide=None, sampling_noise=True):
        if not 0 <= steps <= self.steps:
            raise ValueError("Sampling steps must be between zero and the diffusion horizon.")
        if steps == 0:
            return emb_s
        t = torch.full((emb_s.size(0),), steps - 1, device=emb_s.device, dtype=torch.long)
        emb_t = self.forward_process(emb_s, t)
        for i in reversed(range(steps)):
            t = torch.full((emb_s.size(0),), i, device=emb_s.device, dtype=torch.long)
            out = self.p_mean_variance(model, emb_t, t, guide)
            emb_t = out["mean"]
            if sampling_noise and i > 0:
                emb_t = emb_t + out["variance"].sqrt() * torch.randn_like(emb_t)
        return emb_t

    def sample_timesteps(self, batch_size, device, method='uniform', uniform_prob=0.001):
        if method == 'importance':
            if not (self.Lt_count == self.keep_num).all():
                return self.sample_timesteps(batch_size, device, method='uniform')

            Lt_sqrt = torch.sqrt(torch.mean(self.Lt_record ** 2, axis=-1))
            pt_all = Lt_sqrt / torch.sum(Lt_sqrt)
            pt_all *= 1 - uniform_prob
            pt_all += uniform_prob / len(pt_all)

            assert pt_all.sum(-1) - 1. < 1e-5

            t = torch.multinomial(pt_all, num_samples=batch_size, replacement=True)
            pt = pt_all.gather(dim=0, index=t) * len(pt_all)

            return t, pt

        elif method == 'uniform':
            t = torch.randint(0, self.steps, (batch_size,), device=device).long()
            pt = torch.ones_like(t).float()

            return t, pt

        else:
            raise ValueError

    def forward_process(self, emb_s, t, noise=None):
        if noise is None:
            noise = torch.randn_like(emb_s)
        assert noise.shape == emb_s.shape

        return (
                self._extract_into_tensor(self.sqrt_alphas_cumprod, t, emb_s.shape) * emb_s
                + self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, emb_s.shape)
                * noise
        )

    def q_posterior_mean_variance(self, emb_s, emb_t, t):
        """
        Compute the mean and variance of the diffusion posterior:
            q(x_{t-1} | x_t, x_0)
        """
        #emb_s表示x_start，与x_t合并预测x_t-1
        assert emb_s.shape == emb_t.shape
        posterior_mean = (
                self._extract_into_tensor(self.posterior_mean_coef1, t, emb_t.shape) * emb_s
                + self._extract_into_tensor(self.posterior_mean_coef2, t, emb_t.shape) * emb_t
        )
        posterior_variance = self._extract_into_tensor(self.posterior_variance, t, emb_t.shape)
        posterior_log_variance_clipped = self._extract_into_tensor(
            self.posterior_log_variance_clipped, t, emb_t.shape
        )
        assert (
                posterior_mean.shape[0]
                == posterior_variance.shape[0]
                == posterior_log_variance_clipped.shape[0]
                == emb_s.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, model, x, t, guide=None):
        """
        Apply the model to get p(x_{t-1} | x_t), as well as a prediction of
        the initial x, x_0.
        """
        B, C = x.shape[:2]
        assert t.shape == (B,)
        model_output = model(x, t, guide)

        model_variance = self.posterior_variance
        model_log_variance = self.posterior_log_variance_clipped

        model_variance = self._extract_into_tensor(model_variance, t, x.shape)
        model_log_variance = self._extract_into_tensor(model_log_variance, t, x.shape)
        pred_xstart = self._predict_xstart_from_eps(x, t, model_output)

        model_mean, _, _ = self.q_posterior_mean_variance(emb_s=pred_xstart, emb_t=x, t=t)

        assert (
                model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        )

        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }

    def _predict_xstart_from_eps(self, emb_t, t, eps):
        assert emb_t.shape == eps.shape
        return (
                self._extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, emb_t.shape) * emb_t
                - self._extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, emb_t.shape) * eps
        )

    def SNR(self, model_output, t):
        self.alphas_cumprod = self.alphas_cumprod.to(t.device)
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])

    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        """
        :param arr: the 1-D tensor of shape (steps,).
        :param broadcast_shape: a larger shape of K dimensions with the batch
                                dimension equal to the length of timesteps.
        """
        arr = arr.to(timesteps.device)
        res = arr[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)


# 根据目标方差生成 beta 值，确保 alpha_bar 线性变化
def betas_from_linear_variance(steps, variance, max_beta=0.999):
    alpha_bar = 1 - variance
    betas = []
    betas.append(1 - alpha_bar[0])
    for i in range(1, steps):
        betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], max_beta))
    return np.array(betas)


class SDNet(nn.Module):
    def __init__(self, embedding_dim, time_emb_dim, hidden_dim=256):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.network = nn.Sequential(
            nn.Linear(2 * embedding_dim + time_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x, timesteps, guide):
        time_emb = timestep_embedding(timesteps, self.time_emb_dim).to(x)
        return self.network(torch.cat([x, time_emb, guide], dim=-1))


def timestep_embedding(timesteps, dim, max_period=10000):
    """
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class GUP(SEFrame):
    def __init__(self, num_users, num_items, embedding_dim, knowledge_graph,
                 social_graph, num_layers, noise_schedule, noise_scale, noise_min,
                 noise_max, emb_size, steps, device, profile_emb_path=None, **kwargs):
        nn.Module.__init__(self)
        self.embedding_dim = embedding_dim
        self.num_items = num_items
        self.num_layers = num_layers
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.pos_embedding = nn.Embedding(50, embedding_dim)
        self.layer_weights = nn.Parameter(torch.zeros(num_layers + 1))

        click_users, click_items = knowledge_graph.edges(etype='clicks')
        src = torch.cat([click_users, click_items + num_users])
        dst = torch.cat([click_items + num_users, click_users])
        node_count = num_users + num_items
        degree = torch.bincount(src, minlength=node_count).float().clamp_min(1)
        values = (degree[src] * degree[dst]).rsqrt()
        adjacency = torch.sparse_coo_tensor(
            torch.stack([src, dst]), values, (node_count, node_count)
        ).coalesce()
        self.register_buffer('interaction_adjacency', adjacency)

        friends, targets = social_graph.edges(etype='followedby')
        keep = friends != targets
        friends, targets = friends[keep], targets[keep]
        order = torch.argsort(targets)
        counts = torch.bincount(targets, minlength=num_users)
        self.register_buffer('friend_ids', friends[order])
        self.register_buffer('friend_ptr', torch.cat([counts.new_zeros(1), counts.cumsum(0)]))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=4, dim_feedforward=4 * embedding_dim,
            dropout=0.1, activation='gelu', batch_first=True,
        )
        self.session_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc_social_sr = nn.Linear(2 * embedding_dim, embedding_dim)
        self.profile_adapter = nn.Sequential(
            nn.Linear(768, 384), nn.ReLU(), nn.Linear(384, embedding_dim)
        )
        self.fc_sr = nn.Sequential(
            nn.Linear(4 * embedding_dim, embedding_dim), nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.denoise_net = SDNet(embedding_dim, emb_size)
        self.diffusion = DiffusionProcess(
            noise_schedule, noise_scale, noise_min, noise_max, steps, device
        )
        self.steps = steps

        if not profile_emb_path:
            raise ValueError('Set profile_emb_path to the generated user_profile_emb.pkl cache.')
        with open(profile_emb_path, 'rb') as stream:
            profiles = pickle.load(stream)
        if not isinstance(profiles, dict) or profiles.get('format') != 'gup-history-v1':
            raise ValueError('Regenerate the history-aware user profile cache with generate_user_profile.py.')
        users = np.asarray(profiles['user_embeddings'], dtype=np.float32)
        history = np.asarray(profiles['profile_embeddings'], dtype=np.float32)
        if users.ndim != 2 or users.shape[0] < num_users or users.shape[1] != 768:
            raise ValueError('User profile rows must cover all user IDs and have 768 dimensions.')
        if history.ndim != 2 or history.shape[1] != 768 or not np.isfinite(history).all():
            raise ValueError('Historical profile embeddings must be finite 768-dimensional vectors.')
        if not np.isfinite(users).all() or history.shape[0] == 0 or np.any(history[0]):
            raise ValueError('Profiles must be finite and history row zero must represent no history.')
        self.user_profile_emb = nn.Embedding.from_pretrained(torch.from_numpy(users), freeze=True)
        self.history_profile_emb = nn.Embedding.from_pretrained(torch.from_numpy(history), freeze=True)
        row_map, owner_map = profiles['session_profile_rows'], profiles['session_users']
        max_sid = max(row_map, default=-1)
        rows = torch.full((max_sid + 1,), -1, dtype=torch.long)
        owners = torch.full_like(rows, -1)
        for sid, row in row_map.items():
            uid = owner_map[sid]
            if not 0 <= row < len(history) or not 0 <= uid < num_users or sid < 0:
                raise ValueError('Invalid session owner or historical profile row in cache.')
            rows[sid], owners[sid] = row, uid
        self.register_buffer('session_profile_rows', rows)
        self.register_buffer('session_profile_users', owners)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
        for embedding in (self.user_embedding, self.item_embedding, self.pos_embedding):
            nn.init.xavier_uniform_(embedding.weight)

    def global_embeddings(self):
        features = torch.cat([self.user_embedding.weight, self.item_embedding.weight])
        weights = self.layer_weights.softmax(dim=0)
        combined = weights[0] * features
        for layer in range(self.num_layers):
            features = torch.sparse.mm(self.interaction_adjacency, features)
            combined = combined + weights[layer + 1] * features
        return combined[:self.user_embedding.num_embeddings], combined[self.user_embedding.num_embeddings:]

    def social_interest(self, session_interest, uids, user_features):
        starts = self.friend_ptr[uids]
        counts = self.friend_ptr[uids + 1] - starts
        batch_rows = torch.repeat_interleave(torch.arange(len(uids), device=uids.device), counts)
        offsets = torch.arange(batch_rows.numel(), device=uids.device)
        offsets = offsets - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
        friend_rows = torch.repeat_interleave(starts, counts) + offsets
        features = user_features[self.friend_ids[friend_rows]]
        similarity = F.cosine_similarity(session_interest[batch_rows], features, dim=-1)
        weights = dgl.ops.segment_softmax(counts, similarity.unsqueeze(-1))
        return dgl.ops.segment_reduce(counts, weights * features, reducer='sum')

    def profile_interest(self, uids, session_ids):
        if session_ids is None:
            encoded = self.user_profile_emb(uids)
        else:
            if ((session_ids < 0) | (session_ids >= len(self.session_profile_rows))).any():
                raise ValueError('Session ID is missing from the historical profile cache.')
            rows = self.session_profile_rows[session_ids]
            if (rows < 0).any() or not torch.equal(self.session_profile_users[session_ids], uids):
                raise ValueError('Session and user IDs do not match the historical profile cache.')
            encoded = self.history_profile_emb(rows)
        return self.profile_adapter(encoded)

    def forward(self, inputs, extra_inputs=None):
        uids, padded_seqs, pos = inputs[:3]
        session_ids = inputs[8] if len(inputs) > 8 else None
        user_features, item_features = self.global_embeddings()
        mask = padded_seqs == self.num_items
        if mask.all(dim=1).any():
            raise ValueError('Each session must contain at least one observed item.')
        global_items = padded_seqs.clone()
        if extra_inputs is not None:
            used_nodes = extra_inputs[1]
            global_items[~mask] = used_nodes['item'][padded_seqs[~mask]]
        global_items[mask] = 0
        sequence = item_features[global_items] + self.pos_embedding(pos).unsqueeze(0)
        hidden = self.session_encoder(sequence, src_key_padding_mask=mask)
        valid_hidden = hidden.masked_fill(mask.unsqueeze(-1), 0)
        session_interest = valid_hidden.sum(dim=1) / (~mask).sum(dim=1, keepdim=True)
        social_interest = self.social_interest(session_interest, uids, user_features)
        social = self.fc_social_sr(torch.cat([session_interest, social_interest], dim=-1))
        profile = self.profile_interest(uids, session_ids)
        if self.training:
            diffusion_loss = self.diffusion.caculate_losses(self.denoise_net, social, profile)['loss'].mean()
        else:
            diffusion_loss = social.new_zeros(())
        denoised = self.diffusion.p_sample(self.denoise_net, social, self.steps, profile)
        last_positions = pos.unsqueeze(0).expand_as(global_items).masked_fill(mask, -1).max(dim=1).values
        last_items = global_items.gather(1, last_positions.unsqueeze(1)).squeeze(1)
        last_item_features = item_features[last_items]
        representation = self.fc_sr(torch.cat([user_features[uids], profile, denoised, last_item_features], dim=-1))
        logits = representation @ item_features.t()
        return representation, logits, diffusion_loss


def seq_to_graph_with_item_size(seq, item_size):
    return seq_to_weighted_graph(seq, item_size)


seq_to_graph_fns = [seq_to_graph_with_item_size]
config = Dict({
    'Model': GUP,
    'CollateFn': CollateFnContrativeLearning,
    'seq_to_graph_fns': seq_to_graph_fns,
    'BatchSampler': BatchSampler,
    'prepare_batch_factory': prepare_batch_factory_recursive,
})


