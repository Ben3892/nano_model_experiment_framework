"""Load an experiment torch_dist checkpoint and sample in a single-rank Patch worker."""

from dataclasses import dataclass, field
import inspect
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unicodedata

import torch

from ..experiment_data import EOS, sft_prompt_tokens
from ..megatron_patch_backend import (
    PADDED_VOCAB_SIZE, checkpoint_files, check_warmstart, launch_environment, launch_prefix,
    model_arguments, tokenizer_files, warmstart_arguments,
)
from ..train import write_json
from ..utils import file_sha256, run_managed_process
from .evaluate import sample


def command_options(argv):
    options = {}
    for index, option in enumerate(argv):
        if option.startswith("--"):
            following = argv[index + 1:index + 2]
            options[option] = following[0] if following and not following[0].startswith("--") else None
    return options


def _default_model_options():
    return {
        "num_layers": 2,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_heads": 4,
        "attention_backend": "unfused",
        "enable_fusion": False,
    }


@dataclass(frozen=True)
class PatchCheckpoint:
    root: Path
    iteration: int
    tokenizer: Path
    seq_len: int
    sha256: dict[str, str]
    model_options: dict = field(default_factory=_default_model_options)

    @classmethod
    def read(cls, root, seq_len, expected_iteration=None):
        root = root.resolve()
        iteration, files = checkpoint_files(root, expected_iteration)
        run = root.parent
        config_path = run / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("backend") != "megatron-patch" or config.get("seq_len") != seq_len:
            raise ValueError(f"expected a Patch run with --seq-len {seq_len}: {config_path}")
        model_opts = {
            "num_layers": config.get("num_layers", 2),
            "hidden_size": config.get("hidden_size", 128),
            "intermediate_size": config.get("intermediate_size", 256),
            "num_heads": config.get("num_heads", 4),
            "attention_backend": config.get("attention_backend", "unfused"),
            "enable_fusion": bool(config.get("enable_fusion", False)),
        }
        tokenizer = run / "tokenizer"
        for name, contents in tokenizer_files().items():
            path = tokenizer / name
            if path.read_text(encoding="utf-8") != contents:
                raise ValueError(f"incompatible RSI byte tokenizer: {path}")
            files.append(path)
        launch_path = run / "launch.json"
        launch = json.loads(launch_path.read_text(encoding="utf-8"))["argv"]
        expected = command_options(model_arguments(seq_len, tokenizer, **model_opts))
        del expected["--load"]
        actual = command_options(launch)
        if any(name not in actual or actual[name] != value for name, value in expected.items()):
            raise ValueError(f"incompatible Patch model arguments: {launch_path}")
        files.extend((config_path, launch_path))
        hashes = {path.relative_to(run).as_posix(): file_sha256(path) for path in files}
        return cls(root, iteration, tokenizer, seq_len, hashes, model_opts)

    def metadata(self):
        return {
            "backend": "megatron-patch", "path": str(self.root), "iteration": self.iteration,
            "tokenizer": str(self.tokenizer), "seq_len": self.seq_len,
            "model_options": dict(self.model_options),
            "file_sha256": self.sha256,
        }

    def check_tracker(self):
        checkpoint_files(self.root, self.iteration)


def _run_rollout_worker(checkpoint, request_payload, args, path, *, timeout=None):
    checkpoint.check_tracker()
    request_path = path.with_suffix(".request.json")
    response_path = path.with_suffix(".response.json")
    log_path = path.with_suffix(".megatron.log")
    write_json(request_path, request_payload)
    model_opts = getattr(checkpoint, "model_options", _default_model_options())
    argv = [
        *launch_prefix(1), "--module", "src.rsi.megatron_rollout",
        *model_arguments(checkpoint.seq_len, checkpoint.tokenizer, **model_opts),
        *warmstart_arguments(checkpoint.root, checkpoint.iteration),
        "--micro-batch-size", "1", "--global-batch-size", "1",
        "--seed", str(args.seed), "--exit-on-missing-checkpoint",
        "--rsi-request", str(request_path), "--rsi-response", str(response_path),
    ]
    env = launch_environment(
        args.patch_root,
        attention_backend=model_opts.get("attention_backend", "unfused"),
    )
    write_json(path.with_suffix(".launch.json"), {"argv": argv, "env": env})
    eff_timeout = timeout if timeout is not None else getattr(args, "timeout", None)
    try:
        returncode = run_managed_process(
            argv,
            env={**os.environ, **env},
            log_path=log_path,
            timeout=eff_timeout,
            popen_factory=subprocess.Popen,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Megatron rollout timed out after {eff_timeout}s; see {log_path}") from error
    if returncode or not response_path.is_file():
        raise RuntimeError(f"Megatron rollout failed; see {log_path}")
    check_warmstart(log_path, checkpoint.root, checkpoint.iteration)
    checkpoint.check_tracker()
    return json.loads(response_path.read_text(encoding="utf-8")), response_path


def _validate_rollout_rows(rows, questions, count, response_path):
    if [(row["id"], row["sample"]) for row in rows] != [
        (question["id"], index) for question in questions for index in range(count)
    ]:
        raise RuntimeError(f"incomplete or unordered Megatron rollout records: {response_path}")


def sample_patch(checkpoint, questions, count, args, seed, path, *, timeout=None):
    payload = {
        "questions": questions, "count": count, "seed": seed,
        "max_new_tokens": args.max_new_tokens, "top_k": args.top_k, "temperature": args.temperature,
        "verifier": getattr(args, "verifier", "integer"),
    }
    rows, response_path = _run_rollout_worker(checkpoint, payload, args, path, timeout=timeout)
    _validate_rollout_rows(rows, questions, count, response_path)
    return rows


def sample_patch_batch(checkpoint, requests, args, path, *, timeout=None):
    """Sample multiple named question batches in a single Patch worker launch."""
    payload = {
        "batches": [
            {
                "name": item["name"],
                "questions": item["questions"],
                "count": item["count"],
                "seed": item["seed"],
                "max_new_tokens": item.get("max_new_tokens", args.max_new_tokens),
                "top_k": item.get("top_k", args.top_k),
                "temperature": item.get("temperature", args.temperature),
                "verifier": item.get("verifier", getattr(args, "verifier", "integer")),
            }
            for item in requests
        ],
    }
    result, response_path = _run_rollout_worker(checkpoint, payload, args, path, timeout=timeout)
    if not isinstance(result, dict):
        raise RuntimeError(f"expected mapping response for batch rollout: {response_path}")
    for item in requests:
        name = item["name"]
        if name not in result:
            raise RuntimeError(f"missing batch {name!r} in rollout response: {response_path}")
        _validate_rollout_rows(result[name], item["questions"], item["count"], response_path)
    return result


@dataclass
class _LocalInferenceParams:
    """Attribute-compatible fallback matching megatron.core.InferenceParams."""

    max_batch_size: int
    max_sequence_length: int
    sequence_len_offset: int = 0
    batch_size_offset: int = 0
    key_value_memory_dict: dict = field(default_factory=dict)
    fused_ft_kernel_padding: bool = False

    def __getitem__(self, key):
        if key in ("seq_len_offset", "sequence_len_offset"):
            return self.sequence_len_offset
        return getattr(self, key)

    def get(self, key, default=None):
        try:
            return self[key]
        except AttributeError:
            return default


def _build_inference_params(max_batch_size, max_sequence_length):
    for module_name in ("megatron.core.inference_params", "megatron.core"):
        try:
            module = __import__(module_name, fromlist=["InferenceParams"])
            cls = getattr(module, "InferenceParams", None)
            if cls is not None:
                return cls(max_batch_size=max_batch_size, max_sequence_length=max_sequence_length)
        except ImportError:
            continue
    return _LocalInferenceParams(
        max_batch_size=max_batch_size,
        max_sequence_length=max_sequence_length,
    )


def _set_sequence_len_offset(cache_state, offset):
    if hasattr(cache_state, "sequence_len_offset"):
        cache_state.sequence_len_offset = offset
    elif isinstance(cache_state, dict):
        cache_state["seq_len_offset"] = offset
        cache_state["sequence_len_offset"] = offset


class MegatronGenerator:
    def __init__(self, model, device, seq_len):
        self.model = model
        self.device = device
        self.seq_len = seq_len
        self._supports_inference_params = self._detect_inference_params(model)

    @staticmethod
    def _detect_inference_params(model):
        target = model.forward if hasattr(model, "forward") else model
        try:
            sig = inspect.signature(target)
        except (TypeError, ValueError):
            return False
        return "inference_params" in sig.parameters

    def eval(self):
        if hasattr(self.model, "eval"):
            self.model.eval()

    @torch.inference_mode()
    def generate(
        self,
        input_ids,
        max_new_tokens,
        temperature,
        top_k,
        max_token_id=None,
        eos_token_id=None,
        use_cache=False,
    ):
        if input_ids.size(1) + max_new_tokens > self.seq_len:
            raise ValueError("rollout exceeds the Megatron context length")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        upper = EOS if max_token_id is None else max_token_id
        if not 0 <= upper <= EOS:
            raise ValueError(f"max_token_id must be in [0, {EOS}]")
        stop_id = EOS if eos_token_id is None else eos_token_id
        tokens = input_ids.to(self.device)
        ended = torch.zeros(tokens.size(0), 1, dtype=torch.bool, device=self.device)
        cache_state = (
            _build_inference_params(tokens.size(0), self.seq_len)
            if (use_cache and self._supports_inference_params)
            else None
        )
        for step in range(max_new_tokens):
            if cache_state is not None and step > 0:
                step_tokens = tokens[:, -1:]
                pos_offset = tokens.size(1) - 1
                positions = torch.full((tokens.size(0), 1), pos_offset, dtype=torch.long, device=self.device)
                mask = torch.zeros(1, 1, 1, pos_offset + 1, dtype=torch.bool, device=self.device)
                _set_sequence_len_offset(cache_state, pos_offset)
                logits = self.model(
                    step_tokens, positions, mask, runtime_gather_output=True, inference_params=cache_state,
                )[:, -1].float()
            else:
                length = tokens.size(1)
                positions = torch.arange(length, device=self.device)
                mask = positions[None, :] > positions[:, None]
                kwargs = {"runtime_gather_output": True}
                if cache_state is not None:
                    _set_sequence_len_offset(cache_state, 0)
                    kwargs["inference_params"] = cache_state
                logits = self.model(
                    tokens, positions.expand_as(tokens), mask[None, None], **kwargs,
                )[:, -1].float()
            if logits.size(-1) != PADDED_VOCAB_SIZE:
                raise RuntimeError(f"unexpected Patch logits vocabulary size: {logits.size(-1)}")
            # The usable alphabet is the byte IDs and EOS, in that order.
            logits = logits[:, :upper + 1]
            if temperature == 0:
                token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                values, ids = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                index = torch.multinomial(values.softmax(dim=-1), num_samples=1)
                token = ids.gather(1, index)
            token = token.masked_fill(ended, stop_id)
            tokens = torch.cat((tokens, token), dim=1)
            ended |= token.eq(stop_id)
            if ended.all():
                break
        return tokens


def main():
    from examples.qwen3.pretrain_qwen import model_provider
    from megatron.core.enums import ModelType
    from megatron.training import get_args
    from megatron.training.checkpointing import load_checkpoint
    from megatron.training.initialize import initialize_megatron
    from megatron.training.training import get_model
    from megatron_patch.arguments import get_patch_args
    from megatron_patch.tokenizer import get_tokenizer

    def add_worker_args(parser):
        get_patch_args(parser)
        parser.add_argument("--rsi-request", type=Path, required=True)
        parser.add_argument("--rsi-response", type=Path, required=True)
        return parser

    try:
        initialize_megatron(extra_args_provider=add_worker_args)
        args = get_args()
        if args.world_size != 1:
            raise ValueError("the RSI Patch rollout worker requires one rank")
        request = json.loads(args.rsi_request.read_text(encoding="utf-8"))
        tokenizer = get_tokenizer()

        def validate_questions(questions):
            for question in questions:
                prompt = question["prompt"]
                patch_ids = tokenizer.apply_chat_template([
                    {"role": "user", "content": unicodedata.normalize("NFC", prompt)},
                ])
                if patch_ids != sft_prompt_tokens(prompt):
                    raise ValueError(f"Patch tokenizer differs from RSI prompt encoding for {question['id']}")

        if "batches" in request:
            for item in request["batches"]:
                validate_questions(item["questions"])
        else:
            validate_questions(request["questions"])

        models = get_model(model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
        load_checkpoint(models, None, None)
        device = torch.device("cuda", torch.cuda.current_device())
        generator = MegatronGenerator(models[0], device, args.seq_length)
        if "batches" in request:
            outputs = {}
            for item in request["batches"]:
                options = SimpleNamespace(
                    seq_len=args.seq_length,
                    verifier=item.get("verifier", "integer"),
                    **{key: item[key] for key in ("max_new_tokens", "top_k", "temperature")},
                )
                outputs[item["name"]] = sample(generator, item["questions"], item["count"], options, item["seed"])
            write_json(args.rsi_response, outputs)
        else:
            options = SimpleNamespace(
                seq_len=args.seq_length,
                verifier=request.get("verifier", "integer"),
                **{key: request[key] for key in ("max_new_tokens", "top_k", "temperature")},
            )
            rows = sample(generator, request["questions"], request["count"], options, request["seed"])
            write_json(args.rsi_response, rows)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
