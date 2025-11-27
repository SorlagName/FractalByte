import os
import torch
import torch.nn.functional as F

from model import FractalByteNet


def load_model(ckpt_path: str, device: torch.device) -> FractalByteNet:
    print(f"[gen] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)

    cfg = ckpt.get("config", {})
    model = FractalByteNet(
        vocab_size=cfg.get("vocab_size", 256),
        embed_dim=cfg.get("embed_dim", 384),
        num_steps=cfg.get("num_steps", 10),
        alpha=cfg.get("alpha", 0.3),
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def generate_bytes(
    model: FractalByteNet,
    device: torch.device,
    prompt: str,
    seq_len: int,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    repetition_penalty: float = 1.0,
) -> bytes:
    """
    Генеруємо байти, працюючи повністю на byte-level.
    """
    # кодуємо промпт у байти
    context = list(prompt.encode("utf-8", errors="replace"))

    for _ in range(max_new_tokens):
        # беремо останні seq_len байтів (або менше)
        ctx = context[-seq_len:]
        x = torch.tensor([ctx], dtype=torch.long, device=device)  # [1, T]

        with torch.no_grad():
            logits = model(x)  # [1, T, vocab]
            last_logits = logits[0, -1, :] / max(temperature, 1e-6)

            if repetition_penalty != 1.0 and context:
                token_tensor = torch.tensor(context, dtype=torch.long, device=device)
                unique_tokens = torch.unique(token_tensor)
                token_logits = last_logits[unique_tokens]
                adjusted = torch.where(
                    token_logits > 0,
                    token_logits / repetition_penalty,
                    token_logits * repetition_penalty,
                )
                last_logits[unique_tokens] = adjusted

            probs = F.softmax(last_logits, dim=-1)
            # можна argmax, але для різноманітності беремо sample
            next_id = torch.multinomial(probs, num_samples=1).item()

        context.append(next_id)

    return bytes(context)


def main():
    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"[gen] Device: {device}")

    ckpt_path = os.path.join(os.path.dirname(__file__), "fractal_byte_net.pt")
    model, cfg = load_model(ckpt_path, device)
    seq_len = cfg.get("seq_len", 128)

    prompt = "First Citizen:"
    print("[gen] Prompt:", repr(prompt))

    out_bytes = generate_bytes(
        model,
        device=device,
        prompt=prompt,
        seq_len=seq_len,
        max_new_tokens=300,
        temperature=0.1,
        repetition_penalty=1.2,
    )

    text = out_bytes.decode("utf-8", errors="ignore")
    print("\n[gen] Output:")
    print(text)


if __name__ == "__main__":
    main()