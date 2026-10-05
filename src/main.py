import sys
from pathlib import Path

from file_manip import FileManip

# src/tokenizer.py shadows the src/tokenizer/ package on import, so the
# BPETokenizer package is imported directly from its own directory.
sys.path.insert(0, str(Path(__file__).resolve().parent / "tokenizer"))
from BPETokenizer.Tokenizer import BPETokenizer

FILE_PATH = Path(__file__).resolve().parent.parent / "docs" / "the_verdict.txt"


def main() -> None:
    raw_text = FileManip.read_file(FILE_PATH)

    tokenizer = BPETokenizer()

    # Train: learn the merges from the document.
    tokenizer.initialize_tokenizer_infra_training(raw_text)
    print(f"Learned {len(tokenizer.bpe_pair_vocab)} merges")
    print(f"Sample merges: {list(tokenizer.bpe_pair_vocab.items())[:5]}")

    # Inference: encode a snippet of the document and decode it back.
    sample = raw_text[:100]
    encoded = tokenizer.encode(sample, is_training = False)
    decoded = tokenizer.decode(encoded)

    print(f"Original : {sample}")
    print(f"Encoded  : {encoded}")
    print(f"Decoded  : {decoded}")


if __name__ == "__main__":
    main()
