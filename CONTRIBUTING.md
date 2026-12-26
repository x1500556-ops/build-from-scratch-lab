# Contributing

Thanks for helping someone learn by building.

## Add a tutorial

1. Choose a shelf: `databases`, `shells`, `games`, or `web-tools`.
2. Create a directory with a focused name.
3. Add a README with the goal, mental model, setup, commands, and limitations.
4. Add a runnable example and one quick check.
5. Add a build-note template or link to `notes/TEMPLATE.md`.
6. Keep dependencies minimal and pin versions when practical.
7. Open a pull request with what you built and what you learned.

## Tutorial shape

```text
projects/<shelf>/<project>/
├── README.md
├── requirements.txt or pyproject.toml
├── source files
└── test or smoke-check
```

## Style

- Explain before optimizing.
- Prefer boring code and visible state.
- Make failures actionable.
- State what the project does not implement.
- Never commit secrets, large model files, or generated artifacts.

## Build notes

After each session, copy `notes/TEMPLATE.md`, fill it in, and commit it with your work. Notes are part of the tutorial: they capture decisions, surprises, and the next smallest step.
