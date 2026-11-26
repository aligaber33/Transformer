

import os
from typing import List
import torch
from tokenizers import ByteLevelBPETokenizer
from Transformer import Transformer


class SimpleTransformerInference:

    def __init__(
        self,
        model_path: str,
        tokenizer_vocab: str,
        tokenizer_merges: str,
        vocab_size: int = 32000,
        d_model: int = 512,
        num_head: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        max_seq_len: int = 128,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = torch.device(device)
        self.max_seq_len = max_seq_len

        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = ByteLevelBPETokenizer.from_file(
            tokenizer_vocab, tokenizer_merges
        )

        self.PAD_ID = self.tokenizer.token_to_id("<PAD>")
        self.BOS_ID = self.tokenizer.token_to_id("<STS>")
        self.EOS_ID = self.tokenizer.token_to_id("<EOS>")
        self.UNK_ID = self.tokenizer.token_to_id("<UNK>")

        print(
            f"✓ Tokenizer loaded (PAD: {self.PAD_ID}, BOS: {self.BOS_ID}, EOS: {self.EOS_ID})\n"
        )

        # Load model architecture
        print("Loading model...")
        self.model = Transformer(
            src_vocabs=vocab_size,
            tgt_vocabs=vocab_size,
            d_model=d_model,
            num_head=num_head,
            num_layers=num_layers,
            max_seq_len=max_seq_len,
            d_ff=d_ff,
            dropout=0.0,
            pad_token_id=self.PAD_ID,
        )

        # Load weights
        if os.path.exists(model_path):
            checkpoint = torch.load(
                model_path, map_location=self.device, weights_only=False
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"✓ Model loaded from {model_path}")
            print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
            print(f"  Val Loss: {checkpoint.get('val_loss', 'N/A'):.4f}\n")
        else:
            raise FileNotFoundError(f"Checkpoint not found at: {model_path}")

        self.model = self.model.to(self.device)
        self.model.eval()

        for param in self.model.parameters():
            param.requires_grad = False

    def encode(self, text: str) -> torch.Tensor:
        """Tokenize, truncate, append EOS, and pad to max_seq_len."""
        tokens = self.tokenizer.encode(text).ids[: self.max_seq_len - 1]
        tokens = tokens + [self.EOS_ID]
        src_len = len(tokens)

        if src_len < self.max_seq_len:
            tokens = tokens + [self.PAD_ID] * (self.max_seq_len - src_len)

        return torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)


    def translate(self, text: str, min_len: int = 4) -> str:
        if not text.strip():
            return ""

        src = self.encode(text).to(self.device)
        tgt = torch.tensor([[self.BOS_ID]], dtype=torch.long, device=self.device)

        forbidden_tokens = [self.PAD_ID, self.BOS_ID, self.UNK_ID]

        with torch.no_grad():
            for step in range(self.max_seq_len - 1):
                outputs = self.model(src, tgt)
                next_token_logits = outputs[:, -1, :]

                for token_id in forbidden_tokens:
                    if token_id is not None:
                        next_token_logits[:, token_id] = -float("inf")

                if step < min_len:
                    next_token_logits[:, self.EOS_ID] = -float("inf")

                for prev_token in set(tgt[0].tolist()):
                    if next_token_logits[:, prev_token] > 0:
                        next_token_logits[:, prev_token] /= 1.3
                    else:
                        next_token_logits[:, prev_token] *= 1.3

                next_token = torch.argmax(next_token_logits, dim=-1).item()
                next_token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=self.device)
                tgt = torch.cat([tgt, next_token_tensor], dim=1)

                if next_token == self.EOS_ID:
                    break
        generated_ids = tgt[0].tolist()
        print("Raw Generated Token IDs:", generated_ids)
        print("Per-token text:", [self.tokenizer.decode([t]) for t in generated_ids])
        generated_ids = tgt[0].tolist()

        # Debugging view
        print(f"Debug IDs: {generated_ids}")

        special_tokens = {self.BOS_ID, self.EOS_ID, self.PAD_ID, self.UNK_ID}
        filtered_ids = [tok for tok in generated_ids if tok not in special_tokens]

        result = self.tokenizer.decode(filtered_ids).strip()
        return result


def main(model_path: str, tokenizer_vocab: str, tokenizer_merges: str):
    translator = SimpleTransformerInference(
        model_path, tokenizer_vocab, tokenizer_merges
    )

    print("Type an English sentence (empty line or 'q' to quit).")
    while True:
        text = input("EN> ").strip()
        if text == "" or text.lower() == "q":
            break
        print(f"DE> {translator.translate(text)}\n")


if __name__ == "__main__":
    model_checkpoint = r"D:\Weights\transformer_enhanced_best.pth"
    tokenizer_vocab = r"token_data\vocab.json"
    tokenizer_merges = r"token_data\merges.txt"

    if not os.path.exists(tokenizer_vocab) or not os.path.exists(tokenizer_merges):
        print("Tokenizer files not found!")
        exit(1)

    main(model_checkpoint, tokenizer_vocab, tokenizer_merges)