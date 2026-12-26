# Build From Scratch Lab

A friendly collection of small, runnable projects that rebuild big-tech ideas from first principles.

The goal is not to compete with production systems. The goal is to understand the moving parts by building a tiny version, checking it quickly, and writing down what you learned.

## Learning loop

1. Pick one small idea.
2. Read the short guide.
3. Run the smallest working example.
4. Change one thing.
5. Run the quick check.
6. Write a build note.

## Project shelves

- [Tiny GPT](projects/tiny-gpt/) — tokenizer → Transformer → next-token sampling in Python
- Databases — storage, indexes, transactions, and query engines
- Shells — commands, pipes, processes, and a tiny filesystem shell
- Games — game loops, collision, rendering, and simple networking
- Web tools — HTTP servers, parsers, crawlers, and build tools

Each shelf should stay small, focused, and runnable without a large framework.

## Quick start

```bash
git clone https://github.com/x1500556-ops/build-from-scratch-lab.git
cd build-from-scratch-lab
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r projects/tiny-gpt/requirements.txt
python projects/tiny-gpt/train.py --steps 100
```

The first run downloads no model. It trains a tiny character-level language model on a small sample included in the script.

## How to contribute a tutorial

A good tutorial has:

- A one-sentence promise
- A runnable version under 300 lines when practical
- A `README.md` with concepts, commands, and limitations
- A quick check that fails clearly
- A short build-note template
- No hidden services or paid accounts

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Status

This is an educational lab. Examples favor clarity over speed, scale, and production safety.
