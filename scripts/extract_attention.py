"""Stage 1 CLI script: tokenize a sentence with BERT and inspect attention shapes."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly via `python scripts/extract_attention.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.attention import DEFAULT_SENTENCE, extract_attention, load_bert


def main() -> None:
    sentence = " ".join(sys.argv[1:]).strip() or DEFAULT_SENTENCE
    print(f"Loading bert-base-uncased with output_attentions=True...")
    tokenizer, model = load_bert()

    result = extract_attention(sentence, tokenizer=tokenizer, model=model)
    tokens = result["tokens"]
    details = result["token_details"]
    stacked = result["stacked_attentions"]
    tensor_4d = result["attention_tensor"]

    print(f"\nSentence: {sentence!r}")
    print(f"Sequence length: {len(tokens)}")
    print("\nTokens:")
    for item in details:
        print(
            f"  [{item['index']:2d}] {item['token']:<12} "
            f"id={item['token_id']:<6} kind={item['kind']}"
        )

    print(f"\nRaw outputs.attentions: tuple of {len(result['raw_attentions'])} tensors")
    print(f"Single layer tensor shape: {tuple(result['raw_attentions'][0].shape)}")
    print(f"Stacked attention tensor shape (with batch): {tuple(stacked.shape)}")
    print(f"Attention tensor shape (single sentence):    {tuple(tensor_4d.shape)}")


if __name__ == "__main__":
    main()
