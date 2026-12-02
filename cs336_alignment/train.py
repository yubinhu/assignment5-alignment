import argparse
from pathlib import Path
from cs336_alignment.vllm_utils import VLLMCompletion, VLLMServer
from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
from cs336_alignment.solution import get_response_log_probs, grpo_train_step, load_gsm8k_examples, compute_rollout_rewards, tokenize_prompt_and_output
import torch
import random
import wandb
import datetime
from zoneinfo import ZoneInfo


def generation_table(step, prompts, responses, ground_truths):
    """Build a fresh snapshot of generated text for inspection in W&B."""
    table = wandb.Table(columns=[
        "step", "prompt", "response", "ground_truth", "finish_reason",
    ])
    for prompt_text, response, ground_truth in zip(
        prompts, responses, ground_truths, strict=True
    ):
        table.add_data(
            step, prompt_text, response.text, ground_truth,
            response.finish_reason,
        )
    return table


# Parameters
parser = argparse.ArgumentParser(
    description="Run the GRPO training experiment.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--model-name", default="allenai/OLMo-2-0425-1B")
parser.add_argument("--prompt-path", default="cs336_alignment/prompts/r1_zero.prompt")
parser.add_argument("--train-file-path", default="data/gsm8k/train.jsonl")
parser.add_argument("--valid-file-path", default="data/gsm8k/test.jsonl")
parser.add_argument("--training-device", default="cuda:0")
parser.add_argument("--inference-gpu", type=int, default=1)
parser.add_argument("--learning-rate", type=float, default=1e-5)
parser.add_argument("--gradient-accumulation-steps", type=int, default=32)
parser.add_argument("--max-grad-norm", type=float, default=1.0)
parser.add_argument("--n-train-examples", type=int, default=6400)
parser.add_argument("--n-valid-examples", type=int, default=1024)
parser.add_argument("--rollout-batch-size", type=int, default=256)
parser.add_argument("--train-batch-size", type=int, default=256)
parser.add_argument("--group-size", type=int, default=8)
parser.add_argument("--baseline", choices=("mean", "none"), default="mean")
parser.add_argument("--advantage-normalizer", choices=("std", "none", "mean"), default="std")
parser.add_argument("--importance-reweighting-method", choices=("none", "noclip", "grpo", "gspo"), default="none")
parser.add_argument("--cliprange", type=float, default=None)
parser.add_argument("--loss-normalization", choices=("sequence", "constant"), default="sequence")
parser.add_argument("--normalization-constant", type=int)
parser.add_argument("--run-name", default=f"exp")
parser.add_argument("--rollout-steps", type=int, default=200)
parser.add_argument("--seed", type=int, default=random.randint(0, 10000))
args = parser.parse_args()
assert args.rollout_batch_size % args.train_batch_size == 0 and args.train_batch_size % args.group_size == 0
if args.loss_normalization == "constant" and (
    args.normalization_constant is None or args.normalization_constant <= 0
):
    parser.error("--loss-normalization constant requires a positive --normalization-constant")
if Path(args.prompt_path).name == "question_only.prompt":
    reward_fn = question_only_reward_fn
    stop_sequences = None
else:
    reward_fn = r1_zero_reward_fn
    stop_sequences = ["</answer>"]
# Pass vars(args) as the config when initializing a W&B run.
prompt = Path(args.prompt_path).read_text()

# Setup
random.seed(args.seed)
policy, tokenizer = get_model_and_tokenizer(args.model_name, args.training_device)
opitimizer = torch.optim.AdamW(
    policy.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.0
)
server = VLLMServer(args.model_name, gpu=args.inference_gpu)
run = wandb.init(
    project="grpo_experiments_standard_on_policy",
    config=vars(args),
    name=args.run_name+f"-{datetime.datetime.now
(ZoneInfo("America/Los_Angeles")):%Y%m%d-%H%M}",
)

# Load examples
train_examples = load_gsm8k_examples(args.train_file_path)[:args.n_train_examples]
valid_examples = load_gsm8k_examples(args.valid_file_path)[:args.n_valid_examples]
valid_prompts = [prompt.format(question=example[0]) for example in valid_examples]
valid_ground_truths = [example[1] for example in valid_examples]
groups_per_batch = args.rollout_batch_size // args.group_size

sample_param = {
    "temperature": 1.0,
    "max_tokens": 512,
    "n": args.group_size,
    "seed": args.seed,
    "stop": stop_sequences,
    "include_stop_str_in_output": True,
}

sample_param_valid = {
    "temperature": 1.0,
    "max_tokens": 512,
    "n": 1,
    "seed": args.seed,
    "stop": stop_sequences,
    "include_stop_str_in_output": True,
}


def evaluate(step):
    responses = server.generate_completions(
        valid_prompts,
        sample_param_valid,
        batch_size=args.rollout_batch_size,
    )
    _, meta = compute_rollout_rewards(
        reward_fn, [response.text for response in responses], valid_ground_truths
    )
    meta["avg_resp_len"] = sum(len(response.token_ids) for response in responses) / len(responses)
    meta["cutoff_rate"] = sum(response.finish_reason == "length" for response in responses) / len(responses)
    eval_meta = {f"eval/{key}": value for key, value in meta.items()}
    run.log(eval_meta, step=step)


try:
    server.start()
    server.init_weight_sync(args.training_device)

    for i in range(args.rollout_steps):
        # Sync weights
        server.sync_policy_weights(policy)

        # Eval
        if i % 10 == 0:
            evaluate(i)

        # Sample
        batch_examples = random.sample(train_examples, groups_per_batch)
        batch_prompts = [prompt.format(question=example[0]) for example in batch_examples]
        repeated_prompts = [p for p in batch_prompts for _ in range(args.group_size)]
        repeated_truths = [example[1] for example in batch_examples for _ in range(args.group_size)]

        # Rollout
        vllm_out: list[VLLMCompletion] = server.generate_completions(
            batch_prompts, 
            sample_param
        )
        rollout_responses = [response.text for response in vllm_out]

        # Calculate old log prob
        old_log_probs = None
        if args.importance_reweighting_method != "none":
            with torch.no_grad():
                tokenizer_out = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
                chunk_size = 32
                old_log_probs = torch.cat([
                    get_response_log_probs(
                        policy,
                        tokenizer_out["input_ids"][k:k+chunk_size].to(args.training_device),
                        tokenizer_out["labels"][k:k+chunk_size].to(args.training_device),
                    )["log_probs"].cpu()
                    for k in range(0, len(repeated_prompts), chunk_size)
                ], dim=0)

        # Train
        step_metrics: dict[str, list[float]] = {}
        for j in range(0, len(repeated_prompts), args.train_batch_size):
            loss, chunk_meta = grpo_train_step(
                policy, tokenizer, opitimizer, args.gradient_accumulation_steps, args.max_grad_norm, reward_fn, 
                repeated_prompts[j:j+args.train_batch_size], 
                rollout_responses[j:j+args.train_batch_size], 
                repeated_truths[j:j+args.train_batch_size], 
                args.group_size,
                baseline=args.baseline,
                advantage_normalizer=args.advantage_normalizer,
                importance_reweighting_method=args.importance_reweighting_method,
                old_log_probs=old_log_probs[j:j+args.train_batch_size] if old_log_probs is not None else None,
                cliprange=args.cliprange,
                loss_normalization=args.loss_normalization,
                normalization_constant=args.normalization_constant,
            )
            chunk_meta["loss"] = loss.item()
            for key, value in chunk_meta.items():
                step_metrics.setdefault(key, []).append(value.item() if isinstance(value, torch.Tensor) else float(value))
        meta: dict[str, object] = {k: sum(v) / len(v) for k, v in step_metrics.items()}
        meta["cutoff_rate"] = sum([response.finish_reason == "length" for response in vllm_out]) / len(vllm_out)
        if i % 40 == 0:
            meta["generations"] = generation_table(
                i, repeated_prompts[:16], vllm_out[:16], repeated_truths[:16]
            )
        train_meta = {f"train/{key}": value for key, value in meta.items()}
        run.log(train_meta, step=i)
    server.sync_policy_weights(policy)
    evaluate(args.rollout_steps)

finally:
    server.stop()
    run.finish()

