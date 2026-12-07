"""Small helpers that keep the training scripts working across TRL / transformers API drift (PLAN §13.12)."""
import dataclasses, json, os, platform


def build_config(cls, kw, required=()):
    """Instantiate a TRL config with only the kwargs the installed version knows. Dropped keys are printed;
    dropping a key in `required` is an error."""
    fields = {f.name for f in dataclasses.fields(cls)}
    dropped = sorted(k for k in kw if k not in fields)
    missing = [k for k in required if k in dropped]
    if missing:
        raise RuntimeError(f"{cls.__name__} lacks required fields {missing}; adapt the code and note it in DEVIATIONS.md")
    if dropped:
        print(f"[trlcompat] {cls.__name__}: ignoring fields unknown to this TRL version: {dropped}", flush=True)
    return cls(**{k: v for k, v in kw.items() if k in fields}), dropped


def load_causal_lm(path, dtype):
    """from_pretrained with `dtype=` (transformers >= 4.56) falling back to `torch_dtype=`."""
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)


def env_info():
    import torch, transformers, trl
    d = {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__,
         "python": platform.python_version(), "host": platform.node()}
    if torch.cuda.is_available():
        d["gpu"] = torch.cuda.get_device_name(0)
        d["gpu_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    try:
        import vllm
        d["vllm"] = vllm.__version__
    except Exception:
        pass
    return d


def save_train_args(out, args, **extra):
    os.makedirs(out, exist_ok=True)
    d = dict(vars(args))
    d.update(extra)
    d["env"] = env_info()
    json.dump(d, open(os.path.join(out, "train_args.json"), "w"), indent=1)
