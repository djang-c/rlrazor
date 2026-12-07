"""Generation backends (vLLM if available, else HF generate) used for data building, eval and KL sampling."""
import os
import torch


def has_vllm():
    try:
        import vllm  # noqa
        return torch.cuda.is_available()
    except Exception:
        return False


class Generator:
    def __init__(self, model_path, backend="auto", max_model_len=2048, gpu_mem=None, dtype="bfloat16", seed=0):
        self.backend = ("vllm" if has_vllm() else "hf") if backend == "auto" else backend
        self.model_path = model_path
        gpu_mem = gpu_mem or float(os.environ.get("GEN_GPU_MEM", 0.8))
        if self.backend == "vllm":
            from vllm import LLM
            self.llm = LLM(model=model_path, dtype=dtype, max_model_len=max_model_len, seed=seed,
                           gpu_memory_utilization=gpu_mem, enable_prefix_caching=True)
            self.tok = self.llm.get_tokenizer()
        else:
            from transformers import AutoTokenizer
            from trlcompat import load_causal_lm
            self.tok = AutoTokenizer.from_pretrained(model_path)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = load_causal_lm(model_path, torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()

    def render(self, messages_list):
        return [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_list]

    def generate(self, messages_list, n=1, temperature=1.0, top_p=1.0, max_tokens=512, seed=0, batch_size=32,
                 return_meta=False):
        """Returns list (per prompt) of list of n completion strings.
        With return_meta=True each completion is {"text", "n_tokens", "truncated"} instead."""
        prompts = self.render(messages_list)
        if self.backend == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
            outs = self.llm.generate(prompts, sp)
            if return_meta:
                return [[{"text": o.text, "n_tokens": len(o.token_ids), "truncated": o.finish_reason == "length"}
                         for o in out.outputs] for out in outs]
            return [[o.text for o in out.outputs] for out in outs]
        torch.manual_seed(seed)
        res = []
        eos = self.tok.eos_token_id
        for i in range(0, len(prompts), batch_size):
            chunk = prompts[i:i + batch_size]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(**enc, do_sample=temperature > 0, temperature=max(temperature, 1e-5),
                                          top_p=top_p, max_new_tokens=max_tokens, num_return_sequences=n,
                                          pad_token_id=self.tok.pad_token_id)
            out = out[:, enc["input_ids"].shape[1]:]
            texts = self.tok.batch_decode(out, skip_special_tokens=True)
            metas = []
            for row, t in zip(out.tolist(), texts):
                toks = [x for x in row if x != self.tok.pad_token_id]
                ended = eos in toks
                n_tok = toks.index(eos) + 1 if ended else len(toks)
                metas.append({"text": t, "n_tokens": n_tok, "truncated": not ended and n_tok >= max_tokens})
            for j in range(len(chunk)):
                res.append(metas[j * n:(j + 1) * n] if return_meta else texts[j * n:(j + 1) * n])
        return res
