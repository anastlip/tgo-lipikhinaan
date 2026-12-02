"""Работа 1 заочного отделения. Задание: part-time/assignments/01/README.md в репозитории курса.

Запуск: python pt01/run.py, для CI python pt01/run.py --fast.
Артефакты bigram.json и bpe.json пишутся в pt01/artifacts/.
"""
import argparse
from pathlib import Path
import re
import json
import random
from collections import Counter
from urllib.request import urlopen
import math
import numpy as np

CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"

def download_corpus() -> None:
    if CORPUS.exists():
        print(f"[ok] corpus.txt уже есть ({CORPUS.stat().st_size} байт)")
        return
    print("[..] скачиваю корпус...")
    with urlopen(CORPUS_URL) as resp, open(CORPUS, "wb") as f:
        f.write(resp.read())
    print(f"[ok] скачано {CORPUS.stat().st_size} байт")


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("ё", "е")
    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)


def split_train_val(words: list[str], val_ratio: float = 0.1):
    split_idx = int(len(words) * (1 - val_ratio))
    return words[:split_idx], words[split_idx:]

class BigramModel:
    """Биграммная модель со сглаживанием Лапласа."""

    def __init__(self):
        self.unigrams = Counter()   # c(v) — сколько раз встретилось слово v
        self.bigrams = Counter()    # c(v,w) — сколько раз пара (v,w) встретилась подряд
        self.vocab = set()          # словарь V
        self.vocab_size = 0

    def fit(self, words: list[str]) -> None:
        """Подсчёт счётчиков по обучающей выборке."""
        self.vocab = set(words)
        self.vocab_size = len(self.vocab)
        self.unigrams = Counter(words)
        # Считаем пары соседних слов
        for i in range(len(words) - 1):
            self.bigrams[(words[i], words[i+1])] += 1
        print(f"[fit] unigrams={len(self.unigrams)}, bigrams={len(self.bigrams)}, vocab={self.vocab_size}")

    def prob(self, v: str, w: str, alpha: float = 0.01) -> float:
        """P(w|v) со сглаживанием Лапласа: (c(v,w)+α)/(c(v)+α*V)."""
        c_vw = self.bigrams.get((v, w), 0)
        c_v = self.unigrams.get(v, 0)
        return (c_vw + alpha) / (c_v + alpha * self.vocab_size)

    def logprob(self, words: list[str], alpha: float = 0.01) -> float:
        """log P(w1,...,wn) = Σ log P(wt|wt-1). Первое слово не оценивается."""
        total = 0.0
        for i in range(1, len(words)):
            p = self.prob(words[i-1], words[i], alpha)
            total += math.log(p)
        return total

    def generate(self, start: str, length: int, temperature: float = 1.0,
                 alpha: float = 0.01, rng: random.Random = None) -> list[str]:
        """Генерация length слов, начиная со start, с температурой T."""
        if rng is None:
            rng = random.Random()
        result = [start]
        current = start
        for _ in range(length - 1):
            # Собираем всех кандидатов: все слова словаря
            candidates = list(self.vocab)
            probs = np.array([self.prob(current, w, alpha) for w in candidates], dtype=np.float64)
            # Применяем температуру: возводим в степень 1/T и перенормируем
            if temperature != 1.0:
                probs = probs ** (1.0 / temperature)
            probs_sum = probs.sum()
            if probs_sum > 0:
                probs /= probs_sum
            else:
                probs = np.ones_like(probs) / len(probs)
            next_word = rng.choices(candidates, weights=probs, k=1)[0]
            result.append(next_word)
            current = next_word
        return result

def prepare_bpe_words(words: list[str], min_freq: int = 1) -> dict:
    """
    Разбивает слова на буквы + маркер конца </w>.
    Возвращает словарь {слово_как_кортеж_букв: частота}.
    min_freq — порог: слова с частотой ниже не берём (ускоряет работу).
    """
    word_freqs = Counter(words)
    # Разбиваем каждое слово на буквы и добавляем </w>
    split_words = {}
    for word, freq in word_freqs.items():
        if freq < min_freq:
            continue
        # Кортеж букв + маркер конца
        tokenized = tuple(list(word) + ['</w>'])
        split_words[tokenized] = freq
    print(f"[bpe] слов после фильтрации: {len(split_words)}")
    return split_words

def get_pair_freqs(word_freqs: dict) -> Counter:
    """Считает частоты всех пар соседних символов."""
    pairs = Counter()
    for word, freq in word_freqs.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i+1])] += freq
    return pairs


def merge_pair(word_freqs: dict, pair: tuple) -> dict:
    """Сливает пару символов во всех словах."""
    new_word_freqs = {}
    merged = ''.join(pair)  # например, ('с', 'т') -> 'ст'
    for word, freq in word_freqs.items():
        new_word = []
        i = 0
        while i < len(word):
            # Если текущая и следующая буква образуют пару — сливаем
            if i < len(word) - 1 and word[i] == pair[0] and word[i+1] == pair[1]:
                new_word.append(merged)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_word_freqs[tuple(new_word)] = freq
    return new_word_freqs


def train_bpe(word_freqs: dict, num_merges: int) -> list:
    """
    Обучает BPE: находит num_merges самых частых пар и сливает их.
    Возвращает список слияний [(a, b), ...] в порядке обучения.
    """
    merges = []
    for i in range(num_merges):
        pairs = get_pair_freqs(word_freqs)
        if not pairs:
            break
        # Самая частая пара
        best_pair = max(pairs, key=pairs.get)
        merges.append(best_pair)
        word_freqs = merge_pair(word_freqs, best_pair)
        if (i + 1) % 100 == 0:
            print(f"[bpe] слияние {i+1}/{num_merges}: {best_pair}")
    print(f"[bpe] обучено {len(merges)} слияний")
    return merges

def apply_merges(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Применяет список слияний к одному слову и возвращает список токенов."""
    # Разбиваем слово на буквы и добавляем маркер конца
    tokens = list(word) + ['</w>']
    for pair in merges:
        i = 0
        # Проходим по токенам и сливаем пару, если она встречается
        while i < len(tokens) - 1:
            if tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                tokens[i] = pair[0] + pair[1]
                tokens.pop(i + 1)
            else:
                i += 1
    return tokens
   
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    download_corpus()
    text = CORPUS.read_text(encoding="utf-8")

    words = tokenize(text)
    print(f"всего слов: {len(words)}")

    train_words, val_words = split_train_val(words)
    print(f"обучение: {len(train_words)}, валидация: {len(val_words)}")

    vocab = set(train_words)
    print(f"размер словаря (по обучению): {len(vocab)}")

    top20 = Counter(train_words).most_common(20)
    print("\nтоп-20 слов в обучающей части:")
    for w, c in top20:
        print(f"  {w:>15}  {c}")

    model = BigramModel()
    model.fit(train_words)

    rng = random.Random(42)  # фиксированный seed
    generations = []
    for temp in [0.5, 1.0, 2.0]:
        for start in ["князь", "она"]:
            text_gen = model.generate(start, length=30, temperature=temp, alpha=0.01, rng=rng)
            generations.append({"temperature": temp, "start": start, "text": " ".join(text_gen)})
            print(f"\n[T={temp}, start='{start}']: {' '.join(text_gen[:10])}...")
        
    # Правдоподобие 
    alpha_likelihood = 0.01
    sentence = val_words[:12]
    shuffled = sentence.copy()
    rng.shuffle(shuffled)
    
    logprob_sent = model.logprob(sentence, alpha_likelihood)
    logprob_shuf = model.logprob(shuffled, alpha_likelihood)
    
    unseen = sum(1 for i in range(1, len(sentence))
                 if (sentence[i-1], sentence[i]) not in model.bigrams)
    
    print(f"\n[likelihood] sentence='{sentence[0]}...{sentence[-1]}' logP={logprob_sent:.2f}")
    print(f"[likelihood] shuffled='{shuffled[0]}...{shuffled[-1]}' logP={logprob_shuf:.2f}")
    print(f"[likelihood] unseen pairs in sentence: {unseen}")

    # Перплексия ---
    perplexities = {}
    for alpha in [1.0, 0.1, 0.01]:
        lp = model.logprob(val_words, alpha)
        n = len(val_words) - 1  # первое слово не оценивается
        ppl = math.exp(-lp / n)
        perplexities[f"{alpha:g}"] = ppl
        print(f"[perplexity] α={alpha}: {ppl:.2f}")

    # Сохраняем bigram.json
    bigram_data = {
        "corpus": len(words),
        "words": len(words),
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": len(vocab),
        "top20": [[w, c] for w, c in top20],
        "perplexity": perplexities,
        "likelihood": {
            "sentence": " ".join(sentence),
            "shuffled": " ".join(shuffled),
            "alpha": alpha_likelihood,
            "logprob_sentence": logprob_sent,
            "logprob_shuffled": logprob_shuf,
            "unseen_pairs_in_sentence": unseen,
        },
        "generation": generations,
    }
    (ARTIFACTS / "bigram.json").write_text(
        json.dumps(bigram_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print("\n[ok] bigram.json сохранён")

    # BPE-токенизатор
    num_merges = 200 if args.fast else 1500
    print(f"\n--- BPE (режим {'fast' if args.fast else 'full'}, слияний={num_merges}) ---")
    
    # 1. Подготовка слов (min_freq=1 берем все слова, чтобы не потерять примеры)
    word_freqs = prepare_bpe_words(words, min_freq=1)
    
    # 2. Обучение слияний
    merges = train_bpe(word_freqs, num_merges)
    
    # 3. Применение слияний и подсчет статистики
    # Чтобы не считать одно и то же слово много раз, считаем для уникальных слов
    unique_words = set(words)
    word_to_tokens = {}
    for w in unique_words:
        word_to_tokens[w] = apply_merges(w, merges)
    
    # Считаем общее количество букв и токенов по всему корпусу
    total_chars = sum(len(w) for w in words)
    total_tokens_bpe = sum(len(word_to_tokens[w]) for w in words)
    total_words = len(words)
    
    tokens_per_word = total_tokens_bpe / total_words
    compression_vs_chars = total_chars / total_tokens_bpe if total_tokens_bpe > 0 else 0.0
    
    # Примеры разбиения для обязательных слов
    example_words = ["наполеон", "сказала", "неудовольствие"]
    examples = {}
    for ex in example_words:
        if ex in word_to_tokens:
            examples[ex] = word_to_tokens[ex]
        else:
            # Если слова не было в корпусе (маловероятно), считаем отдельно
            examples[ex] = apply_merges(ex, merges)
            
    print(f"[bpe] токенов на слово: {tokens_per_word:.2f}")
    print(f"[bpe] сжатие (букв/токенов): {compression_vs_chars:.2f}")
    print(f"[bpe] примеры: {examples}")

    # 4. Сохраняем bpe.json
    bpe_data = {
        "num_merges": len(merges),
        "vocab_size": len(merges) + 34,  # 33 буквы алфавита + </w> + слияния
        "merges": [[a, b] for a, b in merges],
        "stats": {
            "chars": total_chars,
            "words": total_words,
            "tokens_bpe": total_tokens_bpe,
            "tokens_per_word": tokens_per_word,
            "compression_vs_chars": compression_vs_chars,
        },
        "examples": examples,
    }
    (ARTIFACTS / "bpe.json").write_text(
        json.dumps(bpe_data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print("\n[ok] bpe.json сохранён")

if __name__ == "__main__":
    main()
