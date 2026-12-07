"""Create a tiny random Qwen2-architecture model + a locally trained BPE tokenizer with a Qwen-style chat template.
Only used to smoke-test the pipeline end to end on CPU without downloading Qwen weights."""
import sys, json
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

out, raw = sys.argv[1], sys.argv[2]
texts = [json.loads(l)["question"] + "\n" + json.loads(l)["answer"] for l in open(raw)]
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tk = Tokenizer(models.BPE())
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
tk.train_from_iterator(texts + ["\\boxed{42} Please reason step by step"] * 50,
                       trainers.BpeTrainer(vocab_size=1500, special_tokens=specials,
                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                              additional_special_tokens=specials)
tok.chat_template = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
tok.save_pretrained(out)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, bos_token_id=None, tie_word_embeddings=True)
Qwen2ForCausalLM(cfg).save_pretrained(out)
print("tiny model saved to", out, "vocab", len(tok))
