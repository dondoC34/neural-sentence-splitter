"""Main entrypoint showcasing how to load the latest single-file binary checkpoint and split text."""

from __future__ import annotations

from pathlib import Path

from src import NeuralSentenceSplitter, find_latest_binary

SAMPLE_TEXT = (
    "Dr. Eleanor Vance arrived at the research facility in Boston at 8:30 a.m. yesterday. "
    "Today we tested the new neural sentence splitter in production: once the cased Transformer "
    "processed the token offsets, it separated every clause accurately! "
    "The system handles tricky abbreviations like U.S.A. and e.g. without false splits; "
    "furthermore, it extracts one sentence at a time from arbitrarily long documents. "
    "Did you check the generated Model Card in the models directory?"
)


def run_demo(models_dir: str | Path | None = None) -> list[str]:
    """Load the most recent binary model checkpoint from `models_dir` (defaults to `~/.nssp/models`) and split text.

    Args:
        models_dir: Optional directory containing exported checkpoints (defaults to `~/.nssp/models`).

    Returns:
        List of split sentences produced by `NeuralSentenceSplitter`.
    """
    latest_binary = find_latest_binary(models_dir)
    print(f"Loading latest binary checkpoint: {latest_binary}")

    splitter = NeuralSentenceSplitter.from_binary(latest_binary)
    print(
        f"Backbone: {splitter.backbone} | Device: {splitter.device} | "
        f"Threshold: {splitter.threshold} | MaxLen: {splitter.max_length}"
    )
    print("-" * 80)
    print(f"Input Text:\n{SAMPLE_TEXT}")
    print("-" * 80)

    sentences = splitter.split(SAMPLE_TEXT)
    print(f"Split into {len(sentences)} sentences/sub-sentences:")
    for idx, sentence in enumerate(sentences, start=1):
        print(f"  [{idx}] {sentence}")

    return sentences


if __name__ == "__main__":
    run_demo()
