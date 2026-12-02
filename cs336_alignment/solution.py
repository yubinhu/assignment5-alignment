from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Literal
from jaxtyping import Float, Int, Bool
import math
from torch.optim import Optimizer
from transformers import PreTrainedTokenizer, PreTrainedModel
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from einops import rearrange
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions

@dataclass
class Task:
    prompt_params: dict
    prompt_template: str
    answer: str

    def format_prompt(self) -> str:
        return self.prompt_template.format(**self.prompt_params)


def load_gsm8k_examples(path: str | Path) -> list[tuple[str, str]]:
    """Load (question, final answer) pairs using the baseline's answer extraction."""
    with open(path) as f:
        records = [json.loads(line) for line in f]
    return [(record["question"], record["answer"].split("####")[-1].strip())
            for record in records]


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer,
) -> dict[str, torch.Tensor]:
    response_start = []
    response_end = []
    full_sequences = []

    for i, prompt in enumerate(prompt_strs):
        response = output_strs[i]
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        response_ids = tokenizer.encode(response, add_special_tokens=False)
        full_sequences.append(torch.tensor(prompt_ids + response_ids))
        response_start.append(len(prompt_ids) - 1) # -1 for switching into the labels coordinate system
        response_end.append(len(prompt_ids) + len(response_ids) - 1)

    out = {}
    padded = pad_sequence(full_sequences, batch_first=True, padding_value=tokenizer.pad_token_id)
    out['input_ids'] = padded[:, :-1]
    out['labels'] = padded[:, 1:]
    positions = torch.arange(out['labels'].shape[-1])
    positions = rearrange(positions, 'seq -> 1 seq')
    response_start = torch.tensor(response_start)
    response_start = rearrange(response_start, 'batch -> batch 1')
    response_end = torch.tensor(response_end)
    response_end = rearrange(response_end, "batch -> batch 1")
    response_mask = (positions >= response_start) & (positions < response_end)
    out['response_mask'] = response_mask

    return out

def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    model_output: CausalLMOutputWithCrossAttentions = model(input_ids)
    result: dict[str, torch.Tensor] = {}
    assert model_output.logits is not None
    log_prob = torch.log_softmax(model_output.logits, dim=-1)
    result["log_probs"] = log_prob.gather(-1, labels[:, :, None]).squeeze(-1)

    if return_token_entropy:
        # calculate token entropy
        entropy = torch.distributions.Categorical(logits=model_output.logits).entropy()
        result["token_entropy"] = entropy

    return result

def compute_rollout_rewards(
        reward_fn: Callable[[str, str], dict[str, float]],
        rollout_responses: list[str],
        repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    reward_dicts = [reward_fn(resp, truth) for resp, truth in zip(rollout_responses, repeated_ground_truths)]
    rewards = [reward['reward'] for reward in reward_dicts]
    meta = {}
    meta['avg_format_rewards'] = sum([reward['format_reward'] for reward in reward_dicts]) / len(reward_dicts)
    meta['avg_answer_rewards'] = sum([reward['answer_reward'] for reward in reward_dicts]) / len(reward_dicts)
    meta['avg_rewards'] = sum(rewards) / len(rewards)
    rewards = torch.tensor(rewards)
    return rewards, meta

def compute_group_normalized_rewards(
    raw_rewards: Float[Tensor, "rollout_batch_size"],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[Float[Tensor, "rollout_batch_size"], dict[str, float]]:

    rewards = rearrange(raw_rewards, '(prompt_num group_size) -> prompt_num group_size', group_size=group_size)
    
    if baseline == "mean":
        base = torch.mean(rewards, dim=1, keepdim=True)
    elif baseline == "none":
        base = 0
    else:
        raise NotImplementedError

    if advantage_normalizer == "std":
        norm = torch.std(rewards, dim=1, keepdim=True) + advantage_eps
    elif advantage_normalizer == "none":
        norm = 1
    elif advantage_normalizer == "mean":
        norm = torch.mean(rewards, dim=1, keepdim=True) + advantage_eps
    else:
        raise NotImplementedError

    advantages = (rewards - base) / norm
    advantages = rearrange(advantages, 'prompt_num group_size -> (prompt_num group_size)')

    metadata = {
        "raw_reward_mean": torch.mean(raw_rewards).item(),
        "raw_reward_std": torch.std(raw_rewards).item(),
    }

    return advantages, metadata

def compute_policy_gradient_loss(
    raw_rewards_or_advantages: Float[Tensor, "batch_size ..."],
    policy_log_probs: Float[Tensor, "batch_size seq_len"],
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: Float[Tensor, "batch_size seq_len"] | None = None,
    cliprange: float | None = None,
    response_mask: Float[Tensor, "batch_size seq_len"] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:

    metadata = {}
    per_token_policy_gradient_loss = None

    raw_rewards_or_advantages = rearrange(raw_rewards_or_advantages, "batch_size ... -> batch_size (...)")

    if importance_reweighting_method == "none":
        per_token_policy_gradient_loss = - raw_rewards_or_advantages * policy_log_probs
        return per_token_policy_gradient_loss, metadata

    if old_log_probs is None:
        raise ValueError("old_log_probs must be provided")
    assert old_log_probs.shape == policy_log_probs.shape
    log_importance_weights = policy_log_probs - old_log_probs
    importance_weights = torch.exp(log_importance_weights)
    # NOTE: technically, the importance weight could be stopgrad(exp(policy_log_probs - old_log_probs)), and the full expression stopgrad(exp(policy_log_probs - old_log_probs)) * policy_log_probs instead of exp(policy_log_probs - old_log_probs) alone. Since their derivatives with respect to policy_log_probs are identical, we use the Eq. (56) objective directly here.

    if importance_reweighting_method == "noclip":
        per_token_policy_gradient_loss = - raw_rewards_or_advantages * importance_weights
        return per_token_policy_gradient_loss, metadata

    assert cliprange is not None
    if importance_reweighting_method == "grpo":
        unclipped = raw_rewards_or_advantages * importance_weights
        clipped = raw_rewards_or_advantages * importance_weights.clamp(1 - cliprange, 1 + cliprange)
        per_token_policy_gradient_loss = - torch.min(unclipped, clipped)
    elif importance_reweighting_method == "gspo":
        assert response_mask is not None
        gspo_weights = torch.exp(
            torch.sum(log_importance_weights * response_mask, dim=1, keepdim=True) / torch.sum(response_mask, dim=1, keepdim=True).clamp(min=1)
        ).expand_as(policy_log_probs)
        unclipped = raw_rewards_or_advantages * gspo_weights
        clipped = raw_rewards_or_advantages * gspo_weights.clamp(1 - cliprange, 1 + cliprange)
        per_token_policy_gradient_loss = - torch.min(unclipped, clipped)
    else:
        raise NotImplementedError

    # Metrics tracking
    if response_mask is not None:
        # Clip fraction is not meaningful when response mask is not provided
        is_clipped = (clipped < unclipped).detach()
        mask_bool = response_mask.bool()
        metadata["clipped_tokens"] = (is_clipped & mask_bool).sum()
        metadata["total_tokens"] = mask_bool.sum()

    return per_token_policy_gradient_loss, metadata

def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: Float[Tensor, "batch_size seq_len"],
    mask: Bool[Tensor, "batch_size seq_len"],
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> Tensor:
    loss = None

    if loss_normalization == "sequence":
        masked = per_token_policy_gradient_loss.masked_fill(~mask, 0)
        seq_avg_loss = masked.sum(dim=1) / mask.sum(dim=1)
        loss = seq_avg_loss.mean()
    elif loss_normalization == "constant":
        masked = per_token_policy_gradient_loss.masked_fill(~mask, 0)
        loss = masked.sum() / normalization_constant
    else:
        raise NotImplementedError

    return loss

def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[Tensor, dict[str, Tensor | float]]:
    # Calculate advantages
    device = next(model.parameters()).device
    raw_rewards, crr_meta = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    advantages, cgnr_meta = compute_group_normalized_rewards(
        raw_rewards, group_size,
        baseline=baseline,
        advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer,
    )
    # Initiation
    loss = torch.zeros(1, device=device)
    meta: dict[str, Tensor | float] = {**crr_meta, **cgnr_meta}
    # Pruning based on advantages
    keep_indices = [i for i, a in enumerate(advantages) if a != 0]
    if not keep_indices:
        # Empty batch
        return loss, meta
    pruned_repeated_prompts = [repeated_prompts[i] for i in keep_indices]
    pruned_rollout_responses = [rollout_responses[i] for i in keep_indices]
    pruned_advantages = advantages[keep_indices].to(device)

    # Tokenize
    tokenization_output = tokenize_prompt_and_output(pruned_repeated_prompts, pruned_rollout_responses, tokenizer)

    # Deal with old_log_probs if it exists
    if old_log_probs is not None:
        pruned_old_log_probs = old_log_probs[keep_indices]
        pruned_old_log_probs = pruned_old_log_probs[:, :tokenization_output['input_ids'].shape[1]] # slice old log prob in case longest sequence got pruned. 

    # Microbatches
    microbatch_size = int(math.ceil(len(repeated_prompts) / gradient_accumulation_steps))
    response_entropy = 0
    response_tokens = 0
    clipped_tokens = None
    for i in range(gradient_accumulation_steps):
        advantages_microbatch = pruned_advantages[i*microbatch_size:i*microbatch_size+microbatch_size]
        this_batch_size = len(advantages_microbatch)
        if this_batch_size == 0:
            continue
        response_mask_microbatch = tokenization_output['response_mask'][i*microbatch_size:i*microbatch_size+microbatch_size].to(device)
        input_ids_microbatch = tokenization_output['input_ids'][i*microbatch_size:i*microbatch_size+microbatch_size].to(device)
        labels_microbatch = tokenization_output['labels'][i*microbatch_size:i*microbatch_size+microbatch_size].to(device)
        if old_log_probs is not None:
            old_log_probs_microbatch = pruned_old_log_probs[i*microbatch_size:i*microbatch_size+microbatch_size].to(device)

        # Calculate log probs
        log_probs_output = get_response_log_probs(model, input_ids_microbatch, labels_microbatch, return_token_entropy=True)

        # Entropy logging
        response_entropy += (log_probs_output['token_entropy'] * response_mask_microbatch).sum().detach()
        response_tokens += response_mask_microbatch.sum()

        # Calculate loss
        per_token_pg_loss, cpgl_meta = compute_policy_gradient_loss(
            advantages_microbatch, log_probs_output['log_probs'],
            importance_reweighting_method=importance_reweighting_method,
            cliprange=cliprange,
            response_mask=response_mask_microbatch,
            old_log_probs=old_log_probs_microbatch if old_log_probs is not None else None
        )
        # Clip-fraction logging
        if "clipped_tokens" in cpgl_meta:
            mb_clipped = cpgl_meta["clipped_tokens"].detach()
            clipped_tokens = mb_clipped if clipped_tokens is None else clipped_tokens + mb_clipped
        microbatch_loss = aggregate_loss_across_microbatch(
            per_token_pg_loss, response_mask_microbatch,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )
        # microbatch adjustement
        if loss_normalization == "sequence":
            microbatch_loss *= (this_batch_size / len(repeated_prompts))
        microbatch_loss.backward()
        loss += microbatch_loss.detach() # only for logging

    if max_grad_norm:
        meta['grad_norm'] = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm = max_grad_norm).detach()
    optimizer.step()
    optimizer.zero_grad()

    meta["avg_token_entropy"] = response_entropy / response_tokens if response_tokens else 0
    if clipped_tokens is not None and response_tokens:
        meta["importance_weight_clip_fraction"] = clipped_tokens / response_tokens

    return loss, meta

# think_about_length_normalization
# This term is going to encourage the model to output longer answers when the answer is wrong, because the reward gets divided by a larger factor. If the model knows it's going to get it wrong, it may as well output as many tokens as possible to try to reduce the penalty. 

# think_about_rft
# They have approximately the same expectation for larger G, since miu is not entirely independent of r_j. RFT is unbiased since it's the baseline always equals 0 case of PG. I expect DrGRPO to have lower variance in most cases assuming log-probability gradient norm is similar for most examples, but when the average reward is already close to zero (when the model rarely get it right and reward is very rare) there would not be much variance reduction from DrGRPO and RFT would be cheaper to compute. If we make some intuitive assumption on the log-probability gradient norm differences between examples, however, for example, that rarer (low probability) responses would have a high log-probability gradient norm, then we DrGRPO may not reduce the variance when the average reward is close to 1 either because the 0 reward examples would be rare (lower log probability, tho this remains an intuition and not proven) therefore high policy gradient, and their absolute reward value would increase when subtracting the baseline, resulting in higher variance. I.e. Increasing the large gradient examples while reducing the lower gradient examples by baselining could increase variance instead of decreasing. I experimentally validated this intuitive relationship between less probable responses and gradient norms in experiments/probability_gradient_norm. In summary, DrGRPO is good for when the response reward is fairly balanced but RFT could be prefered both when reward is rare and when the model is very accurate, which matches the intuition given in lecture. 

# grpo_experiments_variants_on_policy
# Dr.GRPO is the best performing overall. It has the fastest training early in the process and all GRPO methods are tied in the end. RFT has really high variance. RFT could potentially benefit from hyperparameter tuning and especially a smaller learning rate. GRPO constant has the lowest variance overall. 

# think_about_advantage_normalization
# Normalizing by group std amplifies losses associated with problems that are almost always right and ones that are almost never right which has smaller standard deviations. Normalizing by group mean amplifies losses associated with harder problems (whose average reward would be smaller). Doing no advantages normalization keeps the objective bias free. For optimizing on tasks that are already successful with the policy 90+% of the times, std normalization may help. For a diverse task set where some tasks are saturated and some are not, mean normalization may help. For cases where the RL environment rewards closely approximate the end goal, no normalization keeps the policy unbiased. 

# think_about_importance_reweighting
# no importance reweighting has the highest bias and potentially the lowest variance, since there's no additional variance from the importance reweighting term, assuming it is somewhat uncorrelated with the other terms. GSPO has the lowest bias of all because its formula is more mathematically similar to the "correct" off-policy update formula. It probably has lower variance than GRPO as well because it averages the entire rollout sequence in the reweighting. However, compred to GRPO, GSPO may be disadvantagous in terms of its sample efficiency (clipping stops learning for the entire example instead of for a few out-of-distribution tokens), and may miss clipping for rollouts where almost the entire sequence is boiler plate but a few key tokens have drifted significantly from the original policy. No reweighting may be preferred for compute and memory reasons if training LR is small and we are almost on-policy all the time such that gains from off-policy algorithms is small. 

# grpo_experiments_off_policy
# GSPO is the best training algorithm here by a reasonable margin. Off-policy naive (also just not a good strategy overall) and off-policy no-clip both displayed significant instabilities (2+ out of 4). GRPO off-policy with clip is also a little bit unstable (1 out of 4). GSPO has the lowest variance and highest final reward overall, including when compared to the on-policy options. On training speed, it is faster than on-policy GRPO but similar speed as DrGRPO. On clip fraction, GSPO is significantly higher than GRPO but reasonable at around 20% (essentially 20% of the rollouts wasted because of off-policyness). This is expected because of the token specificity when it comes to cliping for GRPO. The off-policy GRPO and off-policy noclip GRPO could potentially benefit from a lower learning rate. I would also try increasing the clip range for GSPO considering it's relatively stable and we are wasting 1/5 rollouts. Similarly, tightening the cliprange for off-policy GRPO could meaningfully reduce the variance and reduce failure rate. Specifically, reducing it to 0.1 would, other things staying equal, bring us to a similar measure of off-policyness to GSPO, assuming a 300 token response. We are not super confident with just 4 runs per method for the off-policy GRPO methods giving the huge variance between runs, while we are relatively confident with our GSPO results. 