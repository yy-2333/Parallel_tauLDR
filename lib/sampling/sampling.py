import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.integrate
import math
from tqdm import tqdm

import lib.sampling.sampling_utils as sampling_utils

def get_initial_samples(N, D, device, S, initial_dist, initial_dist_std=None):
    if initial_dist == 'uniform':
        x = torch.randint(low=0, high=S, size=(N, D), device=device)
    elif initial_dist == 'gaussian':
        target = np.exp(
            - ((np.arange(1, S+1) - S//2)**2) / (2 * initial_dist_std**2)
        )
        target = target / np.sum(target)

        cat = torch.distributions.categorical.Categorical(
            torch.from_numpy(target)
        )
        x = cat.sample((N*D,)).view(N,D)
        x = x.to(device)
    else:
        raise NotImplementedError('Unrecognized initial dist ' + initial_dist)
    return x


@sampling_utils.register_sampler
class TauLeaping():
    def __init__(self, cfg):
        self.cfg =cfg

    def sample(self, model, N, num_intermediates):
        t = 1.0  #N:batch size
        C,H,W = self.cfg.data.shape #channel height width
        D = C*H*W #image tensor size
        S = self.cfg.data.S #num of colour
        scfg = self.cfg.sampler
        num_steps = scfg.num_steps
        min_t = scfg.min_t
        eps_ratio = scfg.eps_ratio
        initial_dist = scfg.initial_dist
        if initial_dist == 'gaussian':
            initial_dist_std  = model.Q_sigma
        else:
            initial_dist_std = None
        device = model.device

        with torch.no_grad():
            x = get_initial_samples(N, D, device, S, initial_dist,
                initial_dist_std)


            ts = np.concatenate((np.linspace(1.0, min_t, num_steps), np.array([0])))
            save_ts = ts[np.linspace(0, len(ts)-2, num_intermediates, dtype=int)]

            x_hist = []
            x0_hist = []

            counter = 0
            for idx, t in tqdm(enumerate(ts[0:-1])):
                h = ts[idx] - ts[idx+1]

                qt0 = model.transition(t * torch.ones((N,), device=device)) # (N, S, S)
                rate = model.rate(t * torch.ones((N,), device=device)) # (N, S, S)

                p0t = F.softmax(model(x, t * torch.ones((N,), device=device)), dim=2) # (N, D, S)


                x_0max = torch.max(p0t, dim=2)[1]
                if t in save_ts:
                    x_hist.append(x.clone().detach().cpu().numpy())
                    x0_hist.append(x_0max.clone().detach().cpu().numpy())



                qt0_denom = qt0[
                    torch.arange(N, device=device).repeat_interleave(D*S),
                    torch.arange(S, device=device).repeat(N*D),
                    x.long().flatten().repeat_interleave(S)
                ].view(N,D,S) + eps_ratio

                # First S is x0 second S is x tilde

                qt0_numer = qt0 # (N, S, S)

                forward_rates = rate[
                    torch.arange(N, device=device).repeat_interleave(D*S),
                    torch.arange(S, device=device).repeat(N*D),
                    x.long().flatten().repeat_interleave(S)
                ].view(N, D, S)

                inner_sum = (p0t / qt0_denom) @ qt0_numer # (N, D, S)

                reverse_rates = forward_rates * inner_sum # (N, D, S)

                reverse_rates[
                    torch.arange(N, device=device).repeat_interleave(D),
                    torch.arange(D, device=device).repeat(N),
                    x.long().flatten()
                ] = 0.0

                diffs = torch.arange(S, device=device).view(1,1,S) - x.view(N,D,1)
                poisson_dist = torch.distributions.poisson.Poisson(reverse_rates * h)
                jump_nums = poisson_dist.sample()
                adj_diffs = jump_nums * diffs
                overall_jump = torch.sum(adj_diffs, dim=2)
                xp = x + overall_jump
                x_new = torch.clamp(xp, min=0, max=S-1)

                x = x_new

            x_hist = np.array(x_hist).astype(int)
            x0_hist = np.array(x0_hist).astype(int)

            p_0gt = F.softmax(model(x, min_t * torch.ones((N,), device=device)), dim=2) # (N, D, S)
            x_0max = torch.max(p_0gt, dim=2)[1]
            return x_0max.detach().cpu().numpy().astype(int), x_hist, x0_hist

@sampling_utils.register_sampler
class PCTauLeaping():
    def __init__(self, cfg):
        self.cfg =cfg

    def sample(self, model, N, num_intermediates):
        t = 1.0

        C,H,W = self.cfg.data.shape
        D = C*H*W
        S = self.cfg.data.S
        scfg = self.cfg.sampler
        num_steps = scfg.num_steps
        min_t = scfg.min_t
        eps_ratio = scfg.eps_ratio
        num_corrector_steps = scfg.num_corrector_steps
        corrector_step_size_multiplier = scfg.corrector_step_size_multiplier
        corrector_entry_time = scfg.corrector_entry_time
        device = model.device

        initial_dist = scfg.initial_dist
        if initial_dist == 'gaussian':
            initial_dist_std = model.Q_sigma
        else:
            initial_dist_std = None

        with torch.no_grad():
            x = get_initial_samples(N, D, device, S, initial_dist,
                initial_dist_std)

            h = 1.0 / num_steps # approximately 
            ts = np.linspace(1.0, min_t+h, num_steps)
            save_ts = ts[np.linspace(0, len(ts)-2, num_intermediates, dtype=int)]

            x_hist = []
            x0_hist = []

            for idx, t in tqdm(enumerate(ts[0:-1])):

                h = ts[idx] - ts[idx+1]

                def get_rates(in_x, in_t):
                    qt0 = model.transition(in_t * torch.ones((N,), device=device)) # (N, S, S)
                    rate = model.rate(in_t * torch.ones((N,), device=device)) # (N, S, S)

                    p0t = F.softmax(model(in_x, in_t * torch.ones((N,), device=device)), dim=2) # (N, D, S)


                    x_0max = torch.max(p0t, dim=2)[1]

                    qt0_denom = qt0[
                        torch.arange(N, device=device).repeat_interleave(D*S),
                        torch.arange(S, device=device).repeat(N*D),
                        in_x.long().flatten().repeat_interleave(S)
                    ].view(N,D,S) + eps_ratio

                    # First S is x0 second S is x tilde

                    qt0_numer = qt0 # (N, S, S)

                    forward_rates = rate[
                        torch.arange(N, device=device).repeat_interleave(D*S),
                        torch.arange(S, device=device).repeat(N*D),
                        in_x.long().flatten().repeat_interleave(S)
                    ].view(N, D, S)

                    reverse_rates = forward_rates * ((p0t / qt0_denom) @ qt0_numer) # (N, D, S)

                    reverse_rates[
                        torch.arange(N, device=device).repeat_interleave(D),
                        torch.arange(D, device=device).repeat(N),
                        in_x.long().flatten()
                    ] = 0.0

                    transpose_forward_rates = rate[
                        torch.arange(N, device=device).repeat_interleave(D*S),
                        in_x.long().flatten().repeat_interleave(S),
                        torch.arange(S, device=device).repeat(N*D)
                    ].view(N, D, S)

                    return transpose_forward_rates, reverse_rates, x_0max

                def take_poisson_step(in_x, in_reverse_rates, in_h):
                    diffs = torch.arange(S, device=device).view(1,1,S) - in_x.view(N,D,1)
                    poisson_dist = torch.distributions.poisson.Poisson(in_reverse_rates * in_h)
                    jump_nums = poisson_dist.sample()
                    adj_diffs = jump_nums * diffs
                    overall_jump = torch.sum(adj_diffs, dim=2)
                    unclip_x_new = in_x + overall_jump
                    x_new = torch.clamp(unclip_x_new, min=0, max=S-1)

                    return x_new

                transpose_forward_rates, reverse_rates, x_0max = get_rates(x, t)

                if t in save_ts:
                    x_hist.append(x.detach().cpu().numpy())
                    x0_hist.append(x_0max.detach().cpu().numpy())

                x = take_poisson_step(x, reverse_rates, h)

                if t <= corrector_entry_time:
                    for _ in range(num_corrector_steps):
                        transpose_forward_rates, reverse_rates, _ = get_rates(x, t-h)
                        corrector_rate = transpose_forward_rates + reverse_rates
                        corrector_rate[
                            torch.arange(N, device=device).repeat_interleave(D),
                            torch.arange(D, device=device).repeat(N),
                            x.long().flatten()
                        ] = 0.0
                        x = take_poisson_step(x, corrector_rate, 
                            corrector_step_size_multiplier * h)

            x_hist = np.array(x_hist).astype(int)
            x0_hist = np.array(x0_hist).astype(int)

            p_0gt = F.softmax(model(x, min_t * torch.ones((N,), device=device)), dim=2) # (N, D, S)
            x_0max = torch.max(p_0gt, dim=2)[1]
            return x_0max.detach().cpu().numpy().astype(int), x_hist, x0_hist

@sampling_utils.register_sampler
class ConditionalTauLeaping():
    def __init__(self, cfg):
        self.cfg = cfg

    def sample(self, model, N, num_intermediates, conditioner):
        assert conditioner.shape[0] == N

        t = 1.0
        condition_dim = self.cfg.sampler.condition_dim
        total_D = self.cfg.data.shape[0]
        sample_D = total_D - condition_dim
        S = self.cfg.data.S
        scfg = self.cfg.sampler
        num_steps = scfg.num_steps
        min_t = scfg.min_t
        eps_ratio = scfg.eps_ratio
        reject_multiple_jumps = scfg.reject_multiple_jumps
        initial_dist = scfg.initial_dist
        if initial_dist == 'gaussian':
            initial_dist_std  = model.Q_sigma
        else:
            initial_dist_std = None
        device = model.device

        with torch.no_grad():
            x = get_initial_samples(N, sample_D, device, S, initial_dist,
                initial_dist_std)


            ts = np.concatenate((np.linspace(1.0, min_t, num_steps), np.array([0])))
            save_ts = ts[np.linspace(0, len(ts)-2, num_intermediates, dtype=int)]

            x_hist = []
            x0_hist = []

            counter = 0
            for idx, t in tqdm(enumerate(ts[0:-1])):
                h = ts[idx] - ts[idx+1]

                qt0 = model.transition(t * torch.ones((N,), device=device)) # (N, S, S)
                rate = model.rate(t * torch.ones((N,), device=device)) # (N, S, S)

                model_input = torch.concat((conditioner, x), dim=1)
                p0t = F.softmax(model(model_input, t * torch.ones((N,), device=device)), dim=2) # (N, D, S)
                p0t = p0t[:, condition_dim:, :]


                x_0max = torch.max(p0t, dim=2)[1]
                if t in save_ts:
                    x_hist.append(x.clone().detach().cpu().numpy())
                    x0_hist.append(x_0max.clone().detach().cpu().numpy())



                qt0_denom = qt0[
                    torch.arange(N, device=device).repeat_interleave(sample_D*S),
                    torch.arange(S, device=device).repeat(N*sample_D),
                    x.long().flatten().repeat_interleave(S)
                ].view(N,sample_D,S) + eps_ratio

                # First S is x0 second S is x tilde

                qt0_numer = qt0 # (N, S, S)

                forward_rates = rate[
                    torch.arange(N, device=device).repeat_interleave(sample_D*S),
                    torch.arange(S, device=device).repeat(N*sample_D),
                    x.long().flatten().repeat_interleave(S)
                ].view(N, sample_D, S)

                inner_sum = (p0t / qt0_denom) @ qt0_numer # (N, D, S)

                reverse_rates = forward_rates * inner_sum # (N, D, S)

                reverse_rates[
                    torch.arange(N, device=device).repeat_interleave(sample_D),
                    torch.arange(sample_D, device=device).repeat(N),
                    x.long().flatten()
                ] = 0.0

                diffs = torch.arange(S, device=device).view(1,1,S) - x.view(N,sample_D,1)
                poisson_dist = torch.distributions.poisson.Poisson(reverse_rates * h)
                jump_nums = poisson_dist.sample()

                if reject_multiple_jumps:
                    jump_num_sum = torch.sum(jump_nums, dim=2)
                    jump_num_sum_mask = jump_num_sum <= 1
                    masked_jump_nums = jump_nums * jump_num_sum_mask.view(N, sample_D, 1)
                    adj_diffs = masked_jump_nums * diffs
                else:
                    adj_diffs = jump_nums * diffs


                adj_diffs = jump_nums * diffs
                overall_jump = torch.sum(adj_diffs, dim=2)
                xp = x + overall_jump
                x_new = torch.clamp(xp, min=0, max=S-1)

                x = x_new

            x_hist = np.array(x_hist).astype(int)
            x0_hist = np.array(x0_hist).astype(int)

            model_input = torch.concat((conditioner, x), dim=1)
            p_0gt = F.softmax(model(model_input, min_t * torch.ones((N,), device=device)), dim=2) # (N, D, S)
            p_0gt = p_0gt[:, condition_dim:, :]
            x_0max = torch.max(p_0gt, dim=2)[1]
            output = torch.concat((conditioner, x_0max), dim=1)
            return output.detach().cpu().numpy().astype(int), x_hist, x0_hist


@sampling_utils.register_sampler
class ConditionalPCTauLeaping():
    def __init__(self, cfg):
        self.cfg = cfg

    def sample(self, model, N, num_intermediates, conditioner):
        assert conditioner.shape[0] == N

        t = 1.0
        condition_dim = self.cfg.sampler.condition_dim
        total_D = self.cfg.data.shape[0]
        sample_D = total_D - condition_dim
        S = self.cfg.data.S
        scfg = self.cfg.sampler
        num_steps = scfg.num_steps
        min_t = scfg.min_t
        reject_multiple_jumps = scfg.reject_multiple_jumps
        eps_ratio = scfg.eps_ratio

        num_corrector_steps = scfg.num_corrector_steps
        corrector_step_size_multiplier = scfg.corrector_step_size_multiplier
        corrector_entry_time = scfg.corrector_entry_time

        initial_dist = scfg.initial_dist
        if initial_dist == 'gaussian':
            initial_dist_std  = model.Q_sigma
        else:
            initial_dist_std = None
        device = model.device

        with torch.no_grad():
            x = get_initial_samples(N, sample_D, device, S, initial_dist,
                initial_dist_std)


            h = 1.0 / num_steps # approximately 
            ts = np.linspace(1.0, min_t+h, num_steps)
            save_ts = ts[np.linspace(0, len(ts)-2, num_intermediates, dtype=int)]

            x_hist = []
            x0_hist = []

            for idx, t in tqdm(enumerate(ts[0:-1])):
                h = ts[idx] - ts[idx+1]

                def get_rates(in_x, in_t):
                    qt0 = model.transition(in_t * torch.ones((N,), device=device)) # (N, S, S)
                    rate = model.rate(in_t * torch.ones((N,), device=device)) # (N, S, S)

                    model_input = torch.concat((conditioner, in_x), dim=1)
                    p0t = F.softmax(model(model_input, in_t * torch.ones((N,), device=device)), dim=2) # (N, D, S)
                    p0t = p0t[:, condition_dim:, :]


                    x_0max = torch.max(p0t, dim=2)[1]


                    qt0_denom = qt0[
                        torch.arange(N, device=device).repeat_interleave(sample_D*S),
                        torch.arange(S, device=device).repeat(N*sample_D),
                        x.long().flatten().repeat_interleave(S)
                    ].view(N,sample_D,S) + eps_ratio

                    # First S is x0 second S is x tilde

                    qt0_numer = qt0 # (N, S, S)

                    forward_rates = rate[
                        torch.arange(N, device=device).repeat_interleave(sample_D*S),
                        torch.arange(S, device=device).repeat(N*sample_D),
                        in_x.long().flatten().repeat_interleave(S)
                    ].view(N, sample_D, S)

                    reverse_rates = forward_rates * ((p0t/qt0_denom) @ qt0_numer) # (N, D, S)

                    reverse_rates[
                        torch.arange(N, device=device).repeat_interleave(sample_D),
                        torch.arange(sample_D, device=device).repeat(N),
                        in_x.long().flatten()
                    ] = 0.0

                    transpose_forward_rates = rate[
                        torch.arange(N, device=device).repeat_interleave(sample_D*S),
                        in_x.long().flatten().repeat_interleave(S),
                        torch.arange(S, device=device).repeat(N*sample_D)
                    ].view(N, sample_D, S)

                    return transpose_forward_rates, reverse_rates, x_0max

                def take_poisson_step(in_x, in_reverse_rates, in_h):
                    diffs = torch.arange(S, device=device).view(1,1,S) - in_x.view(N,sample_D,1)
                    poisson_dist = torch.distributions.poisson.Poisson(in_reverse_rates * in_h)
                    jump_nums = poisson_dist.sample()

                    if reject_multiple_jumps:
                        jump_num_sum = torch.sum(jump_nums, dim=2)
                        jump_num_sum_mask = jump_num_sum <= 1
                        masked_jump_nums = jump_nums * jump_num_sum_mask.view(N, sample_D, 1)
                        adj_diffs = masked_jump_nums * diffs
                    else:
                        adj_diffs = jump_nums * diffs

                    overall_jump = torch.sum(adj_diffs, dim=2)
                    xp = in_x + overall_jump
                    x_new = torch.clamp(xp, min=0, max=S-1)
                    return x_new

                transpose_forward_rates, reverse_rates, x_0max = get_rates(x, t)

                if t in save_ts:
                    x_hist.append(x.clone().detach().cpu().numpy())
                    x0_hist.append(x_0max.clone().detach().cpu().numpy())

                x = take_poisson_step(x, reverse_rates, h)
                if t <= corrector_entry_time:
                    for _ in range(num_corrector_steps):
                        transpose_forward_rates, reverse_rates, _ = get_rates(x, t-h)
                        corrector_rate = transpose_forward_rates + reverse_rates
                        corrector_rate[
                            torch.arange(N, device=device).repeat_interleave(sample_D),
                            torch.arange(sample_D, device=device).repeat(N),
                            x.long().flatten()
                        ] = 0.0
                        x = take_poisson_step(x, corrector_rate,
                            corrector_step_size_multiplier * h)



            x_hist = np.array(x_hist).astype(int)
            x0_hist = np.array(x0_hist).astype(int)

            model_input = torch.concat((conditioner, x), dim=1)
            p_0gt = F.softmax(model(model_input, min_t * torch.ones((N,), device=device)), dim=2) # (N, D, S)
            p_0gt = p_0gt[:, condition_dim:, :]
            x_0max = torch.max(p_0gt, dim=2)[1]
            output = torch.concat((conditioner, x_0max), dim=1)
            return output.detach().cpu().numpy().astype(int), x_hist, x0_hist



@sampling_utils.register_sampler
class FastParallelTauLeapingV2():

    def __init__(self, cfg):
        self.cfg = cfg
        self.scfg = self.cfg.sampler

        total_steps = int(self.scfg.num_steps)
        self.N_blocks = self.scfg.N_blocks
        
        self.M_steps_per_block = total_steps // self.N_blocks
        # ---------------------------------------------------

        self.K_iterations = self.scfg.K_iterations
        self.min_t = self.scfg.min_t
        self.eps_ratio = self.scfg.eps_ratio
        self.initial_dist = self.scfg.initial_dist
        
        C, H, W = self.cfg.data.shape
        self.D = C * H * W
        self.S = self.cfg.data.S
        
        # Pre-allocate reusable tensors
        self._preallocate_buffers()
    
    def _preallocate_buffers(self):
        """Pre-allocate frequently used index tensors"""
        self.idx_cache = {}
        self.tensor_cache = {}
    
    def _get_indices(self, M, N, device):
        """Cache and reuse index tensors"""
        key = (M, N, device)
        if key not in self.idx_cache:
            # Pre-compute all indices once
            MN = M * N
            self.idx_cache[key] = {
                'MN_idx': torch.arange(MN, device=device),
                'MN_D_idx': torch.arange(MN, device=device).repeat_interleave(self.D),
                'MN_DS_idx': torch.arange(MN, device=device).repeat_interleave(self.D * self.S),
                'D_idx': torch.arange(self.D, device=device),
                'D_repeat': torch.arange(self.D, device=device).repeat(MN),
                'S_idx': torch.arange(self.S, device=device),
                'S_repeat': torch.arange(self.S, device=device).repeat(MN * self.D),
            }
        return self.idx_cache[key]

    def _get_parallel_jumps(self, model, x_k_trajectory, block_ts, h):
        N = x_k_trajectory.shape[1]
        device = x_k_trajectory.device
        M = self.M_steps_per_block
        MN = M * N
        
        # Get cached indices
        idx = self._get_indices(M, N, device)
        
        # Reshape once
        flat_x_k = x_k_trajectory.reshape(MN, self.D)
        flat_t_k = block_ts.repeat_interleave(N)

        # Batch model calls - removed autocast to avoid dtype issues
        qt0 = model.transition(flat_t_k)  # Shape: (MN, S, S)
        rate = model.rate(flat_t_k)       # Shape: (MN, S, S)
        p0t = F.softmax(model(flat_x_k, flat_t_k), dim=2)  # Shape: (MN, D, S)

        # Pre-compute flattened x indices for reuse
        flat_x_k_long = flat_x_k.long()
        x_k_flat_repeat = flat_x_k_long.flatten().repeat_interleave(self.S)
        
        # Vectorized extraction using pre-computed indices
        qt0_denom = qt0[idx['MN_DS_idx'], idx['S_repeat'], x_k_flat_repeat].reshape(MN, self.D, self.S)
        qt0_denom = qt0_denom + self.eps_ratio  # Changed from in-place to avoid dtype issues
        
        forward_rates = rate[idx['MN_DS_idx'], idx['S_repeat'], x_k_flat_repeat].reshape(MN, self.D, self.S)
        
        # Matrix multiplication using batched matmul instead of einsum for better dtype handling
        inner_sum = torch.bmm(
            (p0t / qt0_denom).view(MN, self.D, self.S),
            qt0.view(MN, self.S, self.S)
        ).view(MN, self.D, self.S)
        
        reverse_rates_flat = forward_rates * inner_sum
        
        # Zero self-transitions using advanced indexing
        reverse_rates_flat[
            idx['MN_D_idx'],
            idx['D_repeat'],
            flat_x_k_long.flatten()
        ] = 0.0
        
        # Reshape for output
        all_rates_k = reverse_rates_flat.reshape(M, N, self.D, self.S)

        # Compute jumps efficiently
        diffs = idx['S_idx'].view(1, 1, 1, self.S) - x_k_trajectory.unsqueeze(-1)
        
        # Fused Poisson sampling and multiplication
        poisson_lambda = all_rates_k * h
        jump_nums = torch.poisson(poisson_lambda)
        delta_y = (jump_nums * diffs).sum(dim=3)
        
        return delta_y

    def sample(self, model, N, num_intermediates):
        device = model.device
        
        if self.initial_dist == 'gaussian':
            initial_dist_std = model.Q_sigma
        else:
            initial_dist_std = None

        with torch.no_grad():
            # Enable cudnn optimizations
            torch.backends.cudnn.benchmark = True
            
            x = get_initial_samples(N, self.D, device, self.S, self.initial_dist, initial_dist_std)
            block_time_points = np.linspace(1.0, self.min_t, self.N_blocks + 1)
            
            # Pre-allocate reusable tensors
            x_k_trajectory = torch.empty(self.M_steps_per_block, N, self.D, device=device)
            cumulative_jumps = torch.empty_like(x_k_trajectory)
            
            for n in tqdm(range(self.N_blocks), desc="Outer Blocks"):
                t_start, t_end = block_time_points[n], block_time_points[n+1]
                x_block_start = x

                # Pre-compute block timesteps
                block_ts = torch.linspace(t_start, t_end, self.M_steps_per_block + 1, device=device)[:-1]
                h = (t_start - t_end) / self.M_steps_per_block

                # Initialize trajectory efficiently
                x_k_trajectory[:] = x_block_start.unsqueeze(0)
                
                # Picard iterations
                for k in range(self.K_iterations):
                    delta_y = self._get_parallel_jumps(model, x_k_trajectory, block_ts, h)
                    
                    # Optimized cumsum and update
                    torch.cumsum(delta_y, dim=0, out=cumulative_jumps)
                    x_k_trajectory = x_block_start.unsqueeze(0) + cumulative_jumps
                    x_k_trajectory.clamp_(min=0, max=self.S-1)

                x = x_k_trajectory[-1].contiguous()  # Ensure contiguous memory

            x_hist = []
            p_0gt = F.softmax(model(x, self.min_t * torch.ones((N,), device=device)), dim=2)
            x_0max = torch.max(p_0gt, dim=2)[1]
            x0_hist = []

            return x_0max.detach().cpu().numpy().astype(int), x_hist, x0_hist
        


@sampling_utils.register_sampler
class PredictorCorrectorSampler(): #failed

    def __init__(self, cfg):
        self.cfg = cfg
        self.scfg = self.cfg.sampler

        total_steps = int(self.scfg.num_steps)
        self.N_blocks = self.scfg.N_blocks
        if self.N_blocks <= 0: 
            raise ValueError("N_blocks must be a positive integer.")
        if total_steps < self.N_blocks: 
            raise ValueError(f"total_steps ({total_steps}) must be >= N_blocks ({self.N_blocks}).")
        
        self.M_steps_per_block = total_steps // self.N_blocks
        self.K_iterations = self.scfg.K_iterations
        self.min_t = self.scfg.min_t
        self.eps_ratio = self.scfg.eps_ratio
        self.initial_dist = self.scfg.initial_dist
        
        C, H, W = self.cfg.data.shape
        self.D = C * H * W
        self.S = self.cfg.data.S
        self.num_corrector_steps = getattr(self.scfg, 'num_corrector_steps', 1)
        
        # Pre-allocate index tensors
        self._idx_cache = {}

    def _get_cached_indices(self, N, device):
        """Cache frequently used index tensors"""
        if N not in self._idx_cache:
            self._idx_cache[N] = {
                'batch_idx': torch.arange(N, device=device),
                'D_idx': torch.arange(self.D, device=device),
                'S_idx': torch.arange(self.S, device=device),
            }
        return self._idx_cache[N]

    def _get_all_transition_rates(self, model, x, t):
        """Compute forward and reverse transition rates efficiently"""
        N = x.shape[0]
        device = x.device
        
        # Ensure correct dtype
        x = x.float()
        
        if isinstance(t, float) or t.ndim == 0:
            t_tensor = t * torch.ones((N,), device=device)
        else:
            t_tensor = t
        
        # Model calls without autocast to avoid dtype issues
        qt0 = model.transition(t_tensor)  # Shape: (N, S, S)
        rate = model.rate(t_tensor)  # Shape: (N, S, S)
        p0t = F.softmax(model(x, t_tensor), dim=2)  # Shape: (N, D, S)
        
        # Get indices
        idx = self._get_cached_indices(N, device)
        x_long = x.long()
        
        # Efficient extraction of forward rates using advanced indexing
        batch_idx_expanded = idx['batch_idx'].repeat_interleave(self.D * self.S)
        s_idx_tiled = idx['S_idx'].repeat(N * self.D)
        x_idx_expanded = x_long.flatten().repeat_interleave(self.S)
        
        forward_rates = rate[batch_idx_expanded, s_idx_tiled, x_idx_expanded].view(N, self.D, self.S)
        
        # Extract qt0_denom efficiently
        qt0_denom = qt0[batch_idx_expanded, s_idx_tiled, x_idx_expanded].view(N, self.D, self.S) + self.eps_ratio
        
        # Compute reverse rates
        inner_sum = torch.bmm(
            (p0t / qt0_denom).view(N, self.D, self.S),
            qt0.view(N, self.S, self.S)
        ).view(N, self.D, self.S)
        
        reverse_rates = forward_rates * inner_sum
        
        # Zero self-transitions
        batch_dim_idx = idx['batch_idx'].repeat_interleave(self.D)
        dim_idx = idx['D_idx'].repeat(N)
        reverse_rates[batch_dim_idx, dim_idx, x_long.flatten()] = 0.0
        
        return forward_rates, reverse_rates

    def _run_corrector_gibbs(self, model, x, t):
        """Gibbs sampling corrector step"""
        N = x.shape[0]
        device = x.device
        
        for _ in range(self.num_corrector_steps):
            # Get transition rates
            forward_rates, reverse_rates = self._get_all_transition_rates(model, x, t)
            
            # Combine rates: R_c = R + R_hat
            combined_rates = forward_rates + reverse_rates
            combined_rates.clamp_(min=1e-10)  # Numerical stability
            
            # Normalize to get probabilities
            probs = combined_rates.view(N, -1)
            probs = probs / probs.sum(dim=1, keepdim=True)
            
            # Sample transitions
            move_indices = torch.multinomial(probs, 1).squeeze(-1)
            
            # Decode dimension and state
            chosen_dims = move_indices // self.S
            chosen_states = move_indices % self.S
            
            # Apply transitions
            x[torch.arange(N, device=device), chosen_dims] = chosen_states.float()
            
        return x

    def _predictor_step(self, model, x_block_start, block_ts, h, N, device):
        """Parallelized predictor step with Picard iteration"""
        M = self.M_steps_per_block
        
        # Initialize trajectory
        x_k_trajectory = x_block_start.unsqueeze(0).expand(M, -1, -1).clone()
        
        for k in range(self.K_iterations):
            # Flatten for batch processing
            x_flat = x_k_trajectory.reshape(M * N, self.D)
            t_flat = block_ts.repeat_interleave(N)
            
            # Get reverse rates for all timesteps at once
            _, reverse_rates_flat = self._get_all_transition_rates(model, x_flat, t_flat)
            all_rates_k = reverse_rates_flat.reshape(M, N, self.D, self.S)
            
            # Compute jumps
            diffs = torch.arange(self.S, device=device).view(1, 1, 1, self.S) - x_k_trajectory.unsqueeze(-1)
            poisson_lambda = all_rates_k * h
            jump_nums = torch.poisson(poisson_lambda)
            delta_y = (jump_nums * diffs).sum(dim=3)
            
            # Update trajectory
            cumulative_jumps = torch.cumsum(delta_y, dim=0)
            x_k_trajectory = x_block_start.unsqueeze(0) + cumulative_jumps
            x_k_trajectory.clamp_(min=0, max=self.S-1)
        
        return x_k_trajectory[-1]

    def sample(self, model, N, num_intermediates):
        device = model.device
        
        if self.initial_dist == 'gaussian':
            initial_dist_std = model.Q_sigma
        else:
            initial_dist_std = None

        with torch.no_grad():
            # Enable optimizations
            torch.backends.cudnn.benchmark = True
            
            # Initialize samples
            x = get_initial_samples(N, self.D, device, self.S, self.initial_dist, initial_dist_std)
            x = x.float()  # Ensure float dtype
            
            block_time_points = np.linspace(1.0, self.min_t, self.N_blocks + 1)
            
            for n in tqdm(range(self.N_blocks), desc="Predictor-Corrector"):
                t_start, t_end = block_time_points[n], block_time_points[n+1]
                
                # Predictor step
                block_ts = torch.linspace(t_start, t_end, self.M_steps_per_block + 1, device=device)[:-1]
                h = (t_start - t_end) / self.M_steps_per_block
                
                x = self._predictor_step(model, x, block_ts, h, N, device)
                
                # Corrector step
                if self.num_corrector_steps > 0:
                    x = self._run_corrector_gibbs(model, x, t_end)
                
                x = x.contiguous()

            # Final prediction
            p_0gt = F.softmax(model(x, self.min_t * torch.ones((N,), device=device)), dim=2)
            x_0max = torch.max(p_0gt, dim=2)[1]
            
            return x_0max.detach().cpu().numpy().astype(int), [], []
        

