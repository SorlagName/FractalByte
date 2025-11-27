import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.utils import clip_grad_norm_

from data_loader import build_dataloader
from model import FractalByteNet


class Config:
    # шлях до корпусу (plain-text)
    data_path = os.path.join(os.path.dirname(__file__), "input.txt")

    # модель
    vocab_size = 256
    embed_dim = 512
    num_steps = 10
    alpha = 0.3

    # тренування
    seq_len = 256
    batch_size = 16
    lr = 3e-4
    num_epochs = 3
    log_every = 50
    perfect_loss = 0.1  # ранняя остановка (можно опустить до 0.08 при необходимости)

    # пристрій
    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    # чекпойнт
    ckpt_path = os.path.join(os.path.dirname(__file__), "fractal_byte_net.pt")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    cfg = Config()

    print(f"[train] Device: {cfg.device}")
    print(f"[train] Loading data from: {cfg.data_path}")

    dataloader = build_dataloader(
        cfg.data_path, seq_len=cfg.seq_len, batch_size=cfg.batch_size
    )

    # Модель
    model = FractalByteNet(
        vocab_size=cfg.vocab_size,
        embed_dim=cfg.embed_dim,
        num_steps=cfg.num_steps,
        alpha=cfg.alpha,
    ).to(cfg.device)

    print(f"[train] Model parameters: {count_parameters(model) / 1e6:.2f}M")

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=cfg.lr)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        verbose=True,
    )

    global_step = 0
    best_loss = float("inf")  # глобальное, вне цикла эпох

    for epoch in range(1, cfg.num_epochs + 1):
        model.train()
        running_loss = 0.0

        for batch_idx, (x, y) in enumerate(dataloader):
            global_step += 1
            x = x.to(cfg.device)  # [B, T]
            y = y.to(cfg.device)  # [B, T]

            optimizer.zero_grad()

            logits = model(x)  # [B, T, vocab_size]

            # приводимо до [B*T, vocab_size] / [B*T]
            B, T, V = logits.shape
            loss = criterion(
                logits.view(B * T, V),
                y.view(B * T),
            )

            loss.backward()
            grad_norm = clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()

            loss_value = loss.item()
            running_loss += loss_value

            if loss_value <= cfg.perfect_loss + 1e-6:
                perfect_path = os.path.join(
                    "fractal_byte_level", "fractal_byte_perfect.pt"
                )
                print(
                    f"\n🚀 BINGO! Loss hit {loss_value:.4f} (<= {cfg.perfect_loss}). "
                    "Saving PERFECT model and STOPPING training."
                )
                torch.save(model.state_dict(), perfect_path)
                print("Training interrupted manually by success condition.")
                exit(0)

            if loss_value < best_loss:
                best_loss = loss_value
                state = {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "vocab_size": cfg.vocab_size,
                        "embed_dim": cfg.embed_dim,
                        "num_steps": cfg.num_steps,
                        "alpha": cfg.alpha,
                        "seq_len": cfg.seq_len,
                    },
                }
                torch.save(state, cfg.ckpt_path)
                print(
                    f"[train] New best checkpoint saved (batch): "
                    f"loss={best_loss:.4f} -> {cfg.ckpt_path}"
                )

            if global_step % cfg.log_every == 0:
                avg_loss = running_loss / cfg.log_every
                running_loss = 0.0
                current_lr = optimizer.param_groups[0]["lr"]
                print(
                    f"[epoch {epoch:03d} | step {global_step:05d}] "
                    f"loss = {avg_loss:.4f} grad_norm={grad_norm:.3f} "
                    f"lr={current_lr:.6f}"
                )
        avg_epoch_loss = running_loss / len(dataloader)
        scheduler.step(avg_epoch_loss)


if __name__ == "__main__":
    main()