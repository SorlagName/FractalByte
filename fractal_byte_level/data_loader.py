import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple


class ByteDataset(Dataset):
    """
    Датасет сирих UTF-8 байтів для задачі next-byte prediction.

    На вході маємо один довгий вектор байтів [T].
    На виході для кожного прикладу:
        x: [seq_len]      (байти 0..seq_len-1)
        y: [seq_len]      (байти 1..seq_len)
    """

    def __init__(self, data: torch.Tensor, seq_len: int):
        """
        data: 1D тензор довжини T з байтами (0..255), dtype=torch.long
        seq_len: довжина вікна (скільки байтів модель бачить одночасно)
        """
        super().__init__()
        if data.dim() != 1:
            raise ValueError("ByteDataset очікує 1D тензор з байтами.")

        if data.size(0) < seq_len + 1:
            raise ValueError(
                f"Текст занадто короткий ({data.size(0)} байтів) для seq_len={seq_len}"
            )

        self.data = data
        self.seq_len = seq_len
        # скільки вікон seq_len+1 ми можемо вирізати
        self.num_samples = data.size(0) - (seq_len + 1) + 1

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Повертаємо (input, target), обидва [seq_len].
        """
        chunk = self.data[idx : idx + self.seq_len + 1]  # [seq_len+1]
        x = chunk[:-1]  # 0..seq_len-1
        y = chunk[1:]   # 1..seq_len
        return x, y


def load_bytes_from_file(path: str) -> torch.Tensor:
    """
    Читаємо текстовий файл, кодуємо у UTF-8, повертаємо 1D тензор байтів [T].
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    byte_arr = list(text.encode("utf-8", errors="replace"))
    data = torch.tensor(byte_arr, dtype=torch.long)
    return data


def build_dataloader(path: str, seq_len: int, batch_size: int) -> DataLoader:
    """
    Створюємо DataLoader з файлу `path`.
    """
    data = load_bytes_from_file(path)
    dataset = ByteDataset(data, seq_len)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    return loader