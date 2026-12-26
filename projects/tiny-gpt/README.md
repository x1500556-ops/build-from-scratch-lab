# Tiny GPT in Python

Build a very small decoder-only language model from scratch-ish building blocks:

```text
text → character tokenizer → batches → masked Transformer → logits → sampling
```

This is intentionally educational. It uses PyTorch's tensor and Transformer primitives so the important data flow stays visible without pretending that a tiny script is a production LLM.

## Run it

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r projects/tiny-gpt/requirements.txt
python projects/tiny-gpt/train.py --steps 100
```

For a quick check:

```bash
python projects/tiny-gpt/train.py --steps 2 --batch-size 4 --block-size 32
```

Try a smaller model:

```bash
python projects/tiny-gpt/train.py --steps 300 --n-embd 96 --n-head 4 --n-layer 2 --temperature 0.8
```

## What to inspect

- `CharTokenizer`: vocabulary and encode/decode
- `get_batch`: next-token prediction pairs
- `TinyGPT`: token embeddings, position embeddings, masked self-attention blocks, and a language-model head
- `sample`: repeatedly choose the next token from logits

## Limitations

- Character-level vocabulary only
- Tiny sample corpus
- No checkpointing or distributed training
- No production tokenizer, evaluation suite, safety layer, or efficient attention kernel
- Quality depends on the toy corpus and training budget

The point is to make the shape of GPT understandable, not to produce a useful general-purpose model.
