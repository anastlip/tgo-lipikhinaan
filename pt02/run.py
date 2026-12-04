"""Работа 2 заочного отделения. Задание: part-time/assignments/02/README.md в репозитории курса.

Запуск: python pt02/run.py, для CI python pt02/run.py --fast.
Слияния BPE берутся из pt01/artifacts/bpe.json.
"""
import argparse
from pathlib import Path
import json
import re
from urllib.request import urlopen
import torch
from torch.utils.data import Dataset, DataLoader
import math
import torch.nn as nn
import torch.nn.functional as F
import time
import random
import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
CORPUS = HERE / "corpus.txt"


# Пункт 1: Данные

def download_corpus() -> None:
    """Скачивает корпус, если его ещё нет."""
    if CORPUS.exists():
        print(f"[data] corpus.txt уже есть ({CORPUS.stat().st_size} байт)")
        return
    print("[data] скачиваю корпус...")
    with urlopen(CORPUS_URL) as resp, open(CORPUS, "wb") as f:
        f.write(resp.read())
    print(f"[data] скачано {CORPUS.stat().st_size} байт")


def load_bpe_merges(bpe_path: Path) -> list[tuple[str, str]]:
    """Загружает список слияний BPE из pt01."""
    with open(bpe_path, "r", encoding="utf-8") as f:
        bpe_data = json.load(f)
    merges = [(a, b) for a, b in bpe_data["merges"]]
    print(f"[data] загружено {len(merges)} слияний BPE")
    return merges


def apply_bpe_to_word(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Применяет BPE-слияния к одному слову по рангам (жадно по наименьшему рангу)."""
    tokens = list(word) + ["</w>"]
    while len(tokens) > 1:
        best_rank = None
        best_i = None
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            if pair in ranks:
                r = ranks[pair]
                if best_rank is None or r < best_rank:
                    best_rank = r
                    best_i = i
        if best_i is None:
            break
        tokens[best_i] = tokens[best_i] + tokens[best_i + 1]
        tokens.pop(best_i + 1)
    return tokens


def tokenize_corpus(text: str, merges: list[tuple[str, str]]) -> tuple[list[int], dict[str, int]]:
    """Токенизирует корпус через BPE. Возвращает (список id токенов, словарь token->id)."""
    text = text.lower().replace("ё", "е")
    words = re.findall(r"[а-я]+(?:-[а-я]+)*", text)
    print(f"[data] выделено {len(words)} слов")

    ranks = {(a, b): i for i, (a, b) in enumerate(merges)}
    vocab: dict[str, int] = {}
    token_id = 0
    all_ids: list[int] = []

    for word in words:
        word_tokens = apply_bpe_to_word(word, ranks)
        for token in word_tokens:
            if token not in vocab:
                vocab[token] = token_id
                token_id += 1
            all_ids.append(vocab[token])

    print(f"[data] размер словаря: {len(vocab)}")
    print(f"[data] всего токенов в корпусе: {len(all_ids)}")
    return all_ids, vocab


def split_tokens(ids: list[int], val_ratio: float = 0.1) -> tuple[list[int], list[int]]:
    """Разделяет токены на train/val (хвостовое разделение)."""
    split_idx = int(len(ids) * (1 - val_ratio))
    train = ids[:split_idx]
    val = ids[split_idx:]
    print(f"[data] train: {len(train)} токенов, val: {len(val)} токенов")
    return train, val


class TokenWindowDataset(Dataset):
    """Dataset: каждое окно — context токенов, цель — следующий токен."""
    def __init__(self, tokens: list[int], context: int):
        self.tokens = tokens
        self.context = context

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.context - 1)

    def __getitem__(self, idx: int):
        x = self.tokens[idx:idx + self.context]
        y = self.tokens[idx + 1:idx + self.context + 1]  # сдвиг на 1 вперёд
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def prepare_data(args) -> tuple[DataLoader, DataLoader, dict[str, int], int, int, int]:
    """Подготавливает данные для обучения."""
    download_corpus()
    merges = load_bpe_merges(BPE)
    text = CORPUS.read_text(encoding="utf-8")
    all_ids, vocab = tokenize_corpus(text, merges)
    train_ids, val_ids = split_tokens(all_ids)

    context = 128
    train_dataset = TokenWindowDataset(train_ids, context)
    val_dataset = TokenWindowDataset(val_ids, context)

    batch_size = 16 if args.fast else 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"[data] train batches: {len(train_loader)}, val batches: {len(val_loader)}")
    return train_loader, val_loader, vocab, len(vocab), len(train_ids), len(val_ids)

# ============================================================
# Пункт 2: Модель
# ============================================================

class CausalSelfAttention(nn.Module):
    """Механизм внимания с causal-маской (токен i видит только токены <= i).
    
    Формула: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V
    """
    
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model должен делиться на n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # размерность одной головы
        
        # Три проекции: Q, K, V (формула из why-attention.md, раздел 2)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Проекция после склейки голов (раздел 7)
        self.W_o = nn.Linear(d_model, d_model)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        mask: (1, 1, seq_len, seq_len) — булева, 1 = можно смотреть, 0 = нельзя
        return: (batch, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape
        
        # Раздел 2: Q = X W_Q, K = X W_K, V = X W_V
        Q = self.W_q(x)  # (batch, seq_len, d_model)
        K = self.W_k(x)
        V = self.W_v(x)
        
        # Раздел 7: разбиваем на головы
        # (batch, seq_len, d_model) → (batch, n_heads, seq_len, d_k)
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        
        # Раздел 3: S = Q K^T / sqrt(d_k)
        # (batch, n_heads, seq_len, d_k) @ (batch, n_heads, d_k, seq_len) 
        # → (batch, n_heads, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Раздел 4: маска — запрещаем смотреть вправо (j > i)
        # mask == 0 означает "нельзя смотреть", заменяем на -inf
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Раздел 4: softmax по строкам (по последнему измерению)
        attn_weights = F.softmax(scores, dim=-1)
        
        # Раздел 5: O = A V — взвешенная сумма значений
        # (batch, n_heads, seq_len, seq_len) @ (batch, n_heads, seq_len, d_k)
        # → (batch, n_heads, seq_len, d_k)
        attn_output = torch.matmul(attn_weights, V)
        
        # Раздел 7: склейка голов обратно в (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        
        # Финальная проекция
        output = self.W_o(attn_output)
        return output

class FeedForward(nn.Module):
    """Полносвязная сеть: Linear → ReLU → Linear.
    
    d_ff в 4 раза больше d_model (как в оригинальном Transformer).
    """
    
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.relu(self.linear1(x)))

class DecoderLayer(nn.Module):
    """Один слой декодера.
    
    Схема (pre-norm, раздел 8 из why-attention.md):
    x' = x + Attention(LayerNorm(x))
    x'' = x' + FFN(LayerNorm(x'))
    """
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.attention = CausalSelfAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)  # pre-norm перед вниманием
        self.norm2 = nn.LayerNorm(d_model)  # pre-norm перед FFN
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Раздел 8: остаточная связь + pre-norm
        attn_out = self.attention(self.norm1(x), mask)
        x = x + attn_out  # остаточная связь
        
        ff_out = self.feed_forward(self.norm2(x))
        x = x + ff_out  # остаточная связь
        
        return x

class TransformerDecoder(nn.Module):
    """Полный декодер-трансформер.
    
    Архитектура:
    - Token Embedding + Position Embedding
    - N слоёв DecoderLayer
    - Final LayerNorm
    - Linear → логиты в словарь
    """
    
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, 
                 n_heads: int, d_ff: int, context: int):
        super().__init__()
        
        self.d_model = d_model
        self.context = context
        
        # Раздел 9: эмбеддинги токенов и позиций (обучаемая таблица)
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context, d_model)
        
        # Стек слоёв декодера
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff) for _ in range(n_layers)
        ])
        
        # Финальная нормализация и выходной слой
        self.final_norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, vocab_size)
        
        # Causal mask: нижний треугольник = 1 (можно смотреть), верхний = 0
        # Форма: (1, 1, context, context) — чтобы广播 до (batch, heads, T, T)
        mask = torch.tril(torch.ones(context, context))
        self.register_buffer('mask', mask.view(1, 1, context, context))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len) — номера токенов
        return: (batch, seq_len, vocab_size) — логиты
        """
        batch_size, seq_len = x.shape
        assert seq_len <= self.context, f"seq_len {seq_len} > context {self.context}"
        
        # Раздел 9: эмбеддинги
        token_emb = self.token_embedding(x)  # (batch, seq_len, d_model)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)  # (1, seq_len)
        pos_emb = self.position_embedding(positions)  # (1, seq_len, d_model)
        
        x = token_emb + pos_emb
        
        # Берём нужную часть маски (если seq_len < context)
        mask = self.mask[:, :, :seq_len, :seq_len]
        
        # Проходим через слои
        for layer in self.layers:
            x = layer(x, mask)
        
        # Финальная нормализация и проекция в словарь
        x = self.final_norm(x)
        logits = self.output_layer(x)  # (batch, seq_len, vocab_size)
        
        return logits
    
    def count_parameters(self) -> int:
        """Подсчитывает число обучаемых параметров."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_model(vocab_size: int) -> tuple[TransformerDecoder, int]:
    """Создаёт модель и возвращает (модель, число параметров)."""
    d_model = 128
    n_layers = 4
    n_heads = 4
    d_ff = 512
    context = 128
    
    model = TransformerDecoder(vocab_size, d_model, n_layers, n_heads, d_ff, context)
    n_params = model.count_parameters()
    
    print(f"[model] архитектура: d_model={d_model}, n_layers={n_layers}, "
          f"n_heads={n_heads}, d_ff={d_ff}, context={context}")
    print(f"[model] число параметров: {n_params:,}")
    return model, n_params

# ============================================================
# Пункт 3: Обучение
# ============================================================

def fixed_val_windows(val_dataset, n: int = 20):
    """Берёт n первых окон из валидации как фиксированный набор.
    
    Эти окна не меняются от запуска к запуску — так val_loss
    сравнивается корректно между логированиями.
    """
    xs = torch.stack([val_dataset[i][0] for i in range(n)])
    ys = torch.stack([val_dataset[i][1] for i in range(n)])
    return xs, ys


@torch.no_grad()
def evaluate(model, X: torch.Tensor, Y: torch.Tensor, device) -> float:
    """Средний loss (кросс-энтропия) на фиксированных окнах."""
    model.eval()
    logits = model(X.to(device))                     # (n, T, vocab)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           Y.reshape(-1).to(device))
    model.train()
    return loss.item()


def train_model(model, train_loader, val_loader, device, args, seed):
    """Основной цикл обучения. Возвращает список строк для train_curve.csv."""
    # --- параметры из задания ---
    max_steps = 200 if args.fast else 2000
    log_every = 25 if args.fast else 100
    lr = 1e-3
    batch = 16 if args.fast else 32

    # Фиксированные окна для валидации (первые 20 из val_dataset)
    val_X, val_Y = fixed_val_windows(val_loader.dataset, n=20)

    # AdamW — оптимизатор из задания
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Бесконечный итератор по train_loader (2000 шагов > 1 эпохи)
    def infinite(loader):
        while True:
            for batch_data in loader:
                yield batch_data
    data_iter = infinite(train_loader)

    model.train()
    rows = []

    # --- строка step=0 ДО первого обновления ---
    # train_loss на одном батче, val_loss на фиксированных окнах
    x0, y0 = next(data_iter)
    x0, y0 = x0.to(device), y0.to(device)
    logits0 = model(x0)
    first_train = F.cross_entropy(logits0.reshape(-1, logits0.size(-1)),
                                  y0.reshape(-1)).item()
    first_val = evaluate(model, val_X, val_Y, device)
    rows.append((0, first_train, first_val))
    print(f"[train] step 0: train_loss={first_train:.4f}, val_loss={first_val:.4f}")

    # --- основной цикл ---
    running_loss = 0.0
    t_start = time.time()
    # Сохраняем модель на шаге 0 (до обучения)
    save_model(model, ARTIFACTS / "model_step_0.pt")
    for step in range(1, max_steps + 1):
        x, y = next(data_iter)
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if step % log_every == 0:
            avg_train = running_loss / log_every
            val_loss = evaluate(model, val_X, val_Y, device)
            rows.append((step, avg_train, val_loss))
            print(f"[train] step {step}: train_loss={avg_train:.4f}, "
                  f"val_loss={val_loss:.4f}")
            running_loss = 0.0
        
        # Сохраняем модель на нужных шагах
        if step in [100, 500, max_steps]:
            save_model(model, ARTIFACTS / f"model_step_{step}.pt")

    minutes = (time.time() - t_start) / 60
    print(f"[train] обучение завершено за {minutes:.1f} мин")
    return rows, minutes, max_steps, batch, lr


def save_train_curve(rows, path: Path) -> None:
    """Пишет train_curve.csv: step,train_loss,val_loss."""
    lines = ["step,train_loss,val_loss"]
    for step, tr, va in rows:
        lines.append(f"{step},{tr:.4f},{va:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[train] сохранён train_curve.csv ({len(rows)} строк)")

# ============================================================
# Пункт 4: Образцы по шагам
# ============================================================

def generate_text(model, prompt_tokens: list[int], max_new_tokens: int, 
                  temperature: float = 1.0, device: str = "cpu") -> list[int]:
    """Генерирует текст, начиная с prompt_tokens.
    
    Возвращает список ID новых токенов (без prompt).
    """
    model.eval()
    tokens = list(prompt_tokens)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Берем последние context токенов
            input_ids = tokens[-model.context:] if len(tokens) > model.context else tokens
            x = torch.tensor([input_ids], dtype=torch.long, device=device)
            
            # Forward pass
            logits = model(x)  # (1, seq_len, vocab_size)
            next_logits = logits[0, -1, :]  # логиты последнего токена
            
            # Применяем температуру
            if temperature > 0:
                next_logits = next_logits / temperature
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
            else:
                # Жадный выбор
                next_token = next_logits.argmax().item()
            
            tokens.append(next_token)
    
    # Возвращаем только новые токены (без prompt)
    return tokens[len(prompt_tokens):]


def detokenize(tokens: list[int], id_to_token: dict[int, str]) -> str:
    """Превращает список ID токенов обратно в текст."""
    text = ""
    for token_id in tokens:
        token = id_to_token.get(token_id, "<unk>")
        if token.endswith("</w>"):
            # Маркер конца слова: убираем </w> и добавляем пробел
            text += token[:-4] + " "
        else:
            text += token
    return text.strip()


def save_model(model, path: Path) -> None:
    """Сохраняет веса модели."""
    torch.save(model.state_dict(), path)
    print(f"[samples] модель сохранена в {path}")


def load_model(model, path: Path, device: str) -> None:
    """Загружает веса модели."""
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    print(f"[samples] модель загружена из {path}")

def generate_samples(model, vocab: dict[str, int], device: str, 
                     steps: list[int] = [0, 100, 500, 2000]) -> list[dict]:
    """Генерирует образцы на разных шагах обучения."""
    # Токенизация затравки
    prompt = "князь андрей"
    prompt_words = re.findall(r"[а-я]+(?:-[а-я]+)*", prompt.lower())
    
    # Загружаем BPE для токенизации
    merges = load_bpe_merges(BPE)
    ranks = {(a, b): i for i, (a, b) in enumerate(merges)}
    
    prompt_tokens = []
    for word in prompt_words:
        word_tokens = apply_bpe_to_word(word, ranks)
        for token in word_tokens:
            if token in vocab:
                prompt_tokens.append(vocab[token])
    
    print(f"[samples] затравка '{prompt}' → {len(prompt_tokens)} токенов: {prompt_tokens}")
    
    # Обратный словарь
    id_to_token = {v: k for k, v in vocab.items()}
    
    samples = []
    for step in steps:
        model_path = ARTIFACTS / f"model_step_{step}.pt"
        if model_path.exists():
            load_model(model, model_path, device)
            new_tokens = generate_text(model, prompt_tokens, max_new_tokens=60, 
                                      temperature=0.8, device=device)
            all_tokens = prompt_tokens + new_tokens
            text = detokenize(all_tokens, id_to_token)
            samples.append({"step": step, "text": text})
            print(f"[samples] step {step}: {text[:80]}...")
        else:
            print(f"[samples] модель для шага {step} не найдена")
    
    return samples


def save_samples(samples: list[dict], path: Path) -> None:
    """Сохраняет samples.json."""
    data = {
        "prompt": "князь андрей",
        "temperature": 0.8,
        "samples": samples
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[samples] сохранён samples.json ({len(samples)} образцов)")

# ============================================================
# Пункт 5: Генерация руками
# ============================================================

def generate_with_modes(model, prompt_tokens: list[int], max_new_tokens: int,
                        temperature: float = 1.0, top_p: float = None,
                        device: str = "cpu") -> list[int]:
    """Генерирует текст с поддержкой temperature и top_p.
    
    Возвращает список ID новых токенов (без prompt).
    """
    model.eval()
    tokens = list(prompt_tokens)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Берем последние context токенов
            input_ids = tokens[-model.context:] if len(tokens) > model.context else tokens
            x = torch.tensor([input_ids], dtype=torch.long, device=device)
            
            # Forward pass
            logits = model(x)  # (1, seq_len, vocab_size)
            next_logits = logits[0, -1, :]  # логиты последнего токена
            
            if temperature == 0:
                # Жадный выбор
                next_token = next_logits.argmax().item()
            else:
                # Применяем температуру
                next_logits = next_logits / temperature
                
                if top_p is not None and top_p < 1.0:
                    # Top-p sampling (nucleus sampling)
                    probs = F.softmax(next_logits, dim=-1)
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    
                    # Находим наименьший набор токенов с суммой вероятностей >= p
                    remove_indices = cumulative_probs > top_p
                    # Сдвигаем на 1, чтобы оставить хотя бы один токен
                    remove_indices[..., 1:] = remove_indices[..., :-1].clone()
                    remove_indices[..., 0] = False
                    
                    # Обнуляем вероятности токенов вне top-p
                    sorted_probs[remove_indices] = 0.0
                    # Перенормируем
                    sorted_probs /= sorted_probs.sum()
                    
                    # Выбираем токен из отфильтрованного распределения
                    next_token = torch.multinomial(sorted_probs, num_samples=1).item()
                    # Преобразуем индекс обратно в исходный
                    next_token = sorted_indices[next_token].item()
                else:
                    # Обычный sampling с температурой
                    probs = F.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1).item()
            
            tokens.append(next_token)
    
    # Возвращаем только новые токены (без prompt)
    return tokens[len(prompt_tokens):]


def find_loop_start(ids):
    """Находит позицию первого зацикливания (четверка токенов, которая уже встречалась).
    
    Возвращает позицию начала цикла или None, если цикла нет.
    """
    if len(ids) < 8:  # Нужно минимум 2 четверки
        return None
    
    for i in range(4, len(ids) - 3):
        quad = tuple(ids[i:i+4])
        # Ищем эту четверку раньше
        for j in range(0, i):
            if tuple(ids[j:j+4]) == quad:
                return i
    
    return None


def generate_all_modes(model, vocab: dict[str, int], device: str, 
                       max_new_tokens: int = 80) -> list[dict]:
    """Генерирует текст в четырех режимах."""
    # Токенизация затравки
    prompt = "князь андрей"
    prompt_words = re.findall(r"[а-я]+(?:-[а-я]+)*", prompt.lower())
    
    merges = load_bpe_merges(BPE)
    ranks = {(a, b): i for i, (a, b) in enumerate(merges)}
    
    prompt_tokens = []
    for word in prompt_words:
        word_tokens = apply_bpe_to_word(word, ranks)
        for token in word_tokens:
            if token in vocab:
                prompt_tokens.append(vocab[token])
    
    print(f"[gen] затравка '{prompt}' → {len(prompt_tokens)} токенов: {prompt_tokens}")
    
    id_to_token = {v: k for k, v in vocab.items()}
    
    runs = []
    
    # Режимы из задания
    modes = [
        {"name": "greedy", "temperature": 0.0, "top_p": None},
        {"name": "t0.7", "temperature": 0.7, "top_p": None},
        {"name": "t1.5", "temperature": 1.5, "top_p": None},
        {"name": "top_p0.9", "temperature": 1.0, "top_p": 0.9},
    ]
    
    for mode in modes:
        new_tokens = generate_with_modes(model, prompt_tokens, max_new_tokens,
                                        mode["temperature"], mode["top_p"], device)
        all_tokens = prompt_tokens + new_tokens
        text = detokenize(all_tokens, id_to_token)
        
        run = {
            "name": mode["name"],
            "temperature": mode["temperature"],
            "top_p": mode["top_p"],
            "text": text,
            "ids": new_tokens,
            "n_tokens": len(new_tokens),
        }
        
        # Для жадного режима ищем зацикливание
        if mode["name"] == "greedy":
            loop_start = find_loop_start(new_tokens)
            run["loop_start"] = loop_start
            print(f"[gen] {mode['name']}: loop_start={loop_start}")
        
        runs.append(run)
        print(f"[gen] {mode['name']}: {text[:80]}...")
    
    return runs


def save_generation(runs: list[dict], path: Path) -> None:
    """Сохраняет generation.json."""
    data = {
        "model": "tiny",
        "prompt": "князь андрей",
        "max_new_tokens": runs[0]["n_tokens"],
        "runs": runs
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[gen] сохранён generation.json ({len(runs)} режимов)")

# ============================================================
# Пункт 6: Счетчики против трансформера
# ============================================================

class BigramModel:
    """Биграммная модель со сглаживанием Лапласа (из работы 1)."""
    
    def __init__(self):
        self.unigrams = {}
        self.bigrams = {}
        self.vocab_size = 0
    
    def fit(self, words: list[str]) -> None:
        """Обучает модель на списке слов."""
        for i in range(len(words) - 1):
            w1, w2 = words[i], words[i+1]
            self.unigrams[w1] = self.unigrams.get(w1, 0) + 1
            self.bigrams[(w1, w2)] = self.bigrams.get((w1, w2), 0) + 1
        
        # Собираем словарь
        vocab = set(self.unigrams.keys())
        self.vocab_size = len(vocab)
        print(f"[eval] биграммная модель: словарь {self.vocab_size} слов")
    
    def prob(self, w1: str, w2: str, alpha: float) -> float:
        """Вероятность слова w2 после w1 со сглаживанием."""
        c_w1w2 = self.bigrams.get((w1, w2), 0)
        c_w1 = self.unigrams.get(w1, 0)
        return (c_w1w2 + alpha) / (c_w1 + alpha * self.vocab_size)
    
    def logprob(self, words: list[str], alpha: float) -> float:
        """Сумма log P для последовательности слов."""
        total = 0.0
        for i in range(1, len(words)):
            p = self.prob(words[i-1], words[i], alpha)
            total += math.log(p)
        return total


def evaluate_bigram(train_words: list[str], val_words: list[str], 
                    alpha: float = 0.01) -> dict:
    """Оценивает биграммную модель на валидации."""
    model = BigramModel()
    model.fit(train_words)
    
    # Берем первые N слов из валидации
    n_words = len(val_words)
    logp = model.logprob(val_words, alpha)
    nats_total = -logp
    nats_per_word = nats_total / n_words
    ppl_per_word = math.exp(nats_per_word)
    
    print(f"[eval] биграммная модель: {n_words} слов, "
          f"nats/word={nats_per_word:.4f}, ppl/word={ppl_per_word:.1f}")
    
    return {
        "tokens": n_words - 1,  # первое слово не оценивается
        "nats_total": nats_total,
        "nats_per_word": nats_per_word,
        "ppl_per_word": ppl_per_word,
        "alpha": alpha,
    }


def evaluate_tiny(model, val_tokens: list[int], id_to_token: dict[int, str],
                  device: str) -> dict:
    """Оценивает трансформер на валидации."""
    model.eval()
    model.to(device)
    
    # Токенизируем валидацию
    n_tokens = len(val_tokens)
    
    # Считаем log P для каждого токена (кроме первого)
    total_logp = 0.0
    n_evaluated = 0
    
    with torch.no_grad():
        # Идем по окнам
        context = model.context
        for i in range(1, n_tokens):
            # Берем контекст до токена i
            start = max(0, i - context)
            input_ids = val_tokens[start:i]
            x = torch.tensor([input_ids], dtype=torch.long, device=device)
            
            logits = model(x)  # (1, seq_len, vocab_size)
            next_logits = logits[0, -1, :]  # логиты для позиции i
            
            # Вероятность истинного токена
            true_token = val_tokens[i]
            log_prob = F.log_softmax(next_logits, dim=-1)[true_token].item()
            total_logp += log_prob
            n_evaluated += 1
    
    nats_total = -total_logp
    # Делим на число слов (не токенов!), чтобы сравнивать с биграммной моделью
    # Но у нас нет границ слов в токенах, поэтому используем число токенов
    # и потом пересчитаем в слова через коэффициент
    nats_per_token = nats_total / n_evaluated
    
    print(f"[eval] трансформер: {n_evaluated} токенов, "
          f"nats/token={nats_per_token:.4f}")
    
    return {
        "tokens": n_evaluated,
        "nats_total": nats_total,
        "nats_per_word": nats_per_token,  # временно, потом пересчитаем
        "ppl_per_word": math.exp(nats_per_token),
    }


def compare_models(train_words: list[str], val_words: list[str],
                   val_tokens: list[int], vocab: dict[str, int],
                   model, device: str, args) -> dict:
    """Сравнивает биграммную модель и трансформер."""
    n_words = 300 if args.fast else 2000
    
    # Берем первые N слов из валидации
    val_words_n = val_words[:n_words]
    
    # Токенизируем эти слова через BPE
    merges = load_bpe_merges(BPE)
    ranks = {(a, b): i for i, (a, b) in enumerate(merges)}
    
    val_tokens_n = []
    for word in val_words_n:
        word_tokens = apply_bpe_to_word(word, ranks)
        for token in word_tokens:
            if token in vocab:
                val_tokens_n.append(vocab[token])
    
    print(f"[eval] оценка на {n_words} словах ({len(val_tokens_n)} токенах)")
    
    # Биграммная модель
    bigram_result = evaluate_bigram(train_words, val_words_n, alpha=0.01)
    
    # Трансформер
    tiny_result = evaluate_tiny(model, val_tokens_n, {}, device)
    
    # Пересчитываем nats_per_word для трансформера
    # nats_per_word = nats_total / n_words
    tiny_result["nats_per_word"] = tiny_result["nats_total"] / n_words
    tiny_result["ppl_per_word"] = math.exp(tiny_result["nats_per_word"])
    
    print(f"[eval] трансформер: nats/word={tiny_result['nats_per_word']:.4f}, "
          f"ppl/word={tiny_result['ppl_per_word']:.1f}")
    
    return {
        "words": n_words,
        "bigram": bigram_result,
        "tiny": tiny_result,
    }


def save_eval(result: dict, path: Path) -> None:
    """Сохраняет eval.json."""
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] сохранён eval.json")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
        # Пункт 1: Данные
    train_loader, val_loader, vocab, vocab_size, train_tokens, val_tokens = prepare_data(args)

    # Покажем первые 10 токенов словаря для проверки
    id_to_token = {v: k for k, v in vocab.items()}
    sample_ids = sorted(vocab.values())[:10]
    sample_tokens = [id_to_token[i] for i in sample_ids]
    print(f"[data] первые 10 токенов: {sample_tokens}")
    # Пункт 2: Модель
    model, n_params = create_model(vocab_size)
    
    # Сохраняем tiny_config.json (часть полей, остальные добавим после обучения)
    config = {
        "vocab_size": vocab_size,
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "d_ff": 512,
        "context": 128,
        "n_params": n_params,
        "bpe_merges": 1500,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
    }
    (ARTIFACTS / "tiny_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"[model] сохранён tiny_config.json")
    
        # Пункт 3: Обучение
    seed = 0
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] device: {device}")
    model = model.to(device)

    rows, minutes, max_steps, batch, lr = train_model(
        model, train_loader, val_loader, device, args, seed
    )
    save_train_curve(rows, ARTIFACTS / "train_curve.csv")

    # Дополняем tiny_config.json полями про обучение
    config.update({
        "steps": max_steps,
        "batch": batch,
        "lr": lr,
        "seed": seed,
        "train_minutes": round(minutes, 1),
        "device": device,
    })
    (ARTIFACTS / "tiny_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"[train] tiny_config.json обновлён")

    # Пункт 4: Образцы по шагам
    steps_to_save = [0, 100, 500, max_steps]
    samples = generate_samples(model, vocab, device, steps_to_save)
    save_samples(samples, ARTIFACTS / "samples.json")
    
      # Пункт 5: Генерация руками
    max_new_tokens = 40 if args.fast else 80
    runs = generate_all_modes(model, vocab, device, max_new_tokens)
    save_generation(runs, ARTIFACTS / "generation.json")
    
        # Пункт 6: Счетчики против трансформера
    # Нужно получить обучающие и валидационные слова (не токены!)
    # Для этого заново токенизируем корпус, но сохраняем слова
    
    text = CORPUS.read_text(encoding="utf-8")
    text_normalized = text.lower().replace("ё", "е")
    all_words = re.findall(r"[а-я]+(?:-[а-я]+)*", text_normalized)
    
    split_idx = int(len(all_words) * 0.9)
    train_words = all_words[:split_idx]
    val_words = all_words[split_idx:]
    
    print(f"[eval] train words: {len(train_words)}, val words: {len(val_words)}")
    
    eval_result = compare_models(train_words, val_words, [], vocab, model, device, args)
    save_eval(eval_result, ARTIFACTS / "eval.json")
    
    print("\n[ok] работа 2 завершена!")
    print(f"[ok] артефакты в {ARTIFACTS}")


if __name__ == "__main__":
    main()
