"""
Eksperimen Tokenisasi + Model Bahasa N-gram
=============================================
1. Memuat corpus
2. Tokenisasi dengan 4 pendekatan berbeda:
   a. Whitespace tokenization
   b. Regex word tokenization (kata + tanda baca dipisah, lowercase)
   c. Character-level tokenization
   d. Subword tokenization (BPE sederhana, dilatih sendiri)
3. Melatih model bahasa trigram (dengan Laplace smoothing) untuk tiap skema tokenisasi
4. Evaluasi: ukuran vocab, OOV rate, perplexity pada data uji, contoh generasi teks
"""

import re
import math
import random
from collections import defaultdict, Counter

random.seed(42)

# ----------------------------------------------------------------------
# 1. LOAD CORPUS
# ----------------------------------------------------------------------
with open("corpus.txt", encoding="utf-8") as f:
    RAW_TEXT = f.read()

print(f"Total karakter corpus : {len(RAW_TEXT)}")
print(f"Total kata (whitespace): {len(RAW_TEXT.split())}\n")


# ----------------------------------------------------------------------
# 2. TOKENIZERS
# ----------------------------------------------------------------------

def tokenize_whitespace(text):
    """Tokenisasi paling sederhana: split berdasarkan spasi saja."""
    return text.split()


def tokenize_regex_word(text):
    """Tokenisasi kata dengan regex: huruf dipisah dari tanda baca, di-lowercase."""
    text = text.lower()
    tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
    return tokens


def tokenize_char(text):
    """Tokenisasi level karakter."""
    return list(text)


class SimpleBPE:
    """Implementasi Byte Pair Encoding (BPE) yang disederhanakan untuk tujuan edukasi."""

    def __init__(self, num_merges=150):
        self.num_merges = num_merges
        self.merges = []  # daftar pasangan yang digabung, urut sesuai prioritas

    def _word_to_symbols(self, word):
        return list(word) + ["</w>"]

    def train(self, text):
        words = text.lower().split()
        vocab = Counter(words)
        # representasikan setiap kata unik sebagai list simbol (karakter + marker akhir kata)
        word_symbols = {w: self._word_to_symbols(w) for w in vocab}

        for _ in range(self.num_merges):
            pair_counts = Counter()
            for w, freq in vocab.items():
                symbols = word_symbols[w]
                for i in range(len(symbols) - 1):
                    pair_counts[(symbols[i], symbols[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break  # tidak ada lagi pasangan yang cukup sering muncul

            self.merges.append(best_pair)

            # terapkan merge ke seluruh representasi kata
            new_word_symbols = {}
            for w, symbols in word_symbols.items():
                merged = []
                i = 0
                while i < len(symbols):
                    if (
                        i < len(symbols) - 1
                        and symbols[i] == best_pair[0]
                        and symbols[i + 1] == best_pair[1]
                    ):
                        merged.append(symbols[i] + symbols[i + 1])
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                new_word_symbols[w] = merged
            word_symbols = new_word_symbols

        self._cache = {}  # cache hasil tokenisasi kata agar tidak diulang

    def tokenize(self, text):
        words = text.lower().split()
        tokens = []
        for w in words:
            if w in self._cache:
                tokens.extend(self._cache[w])
                continue
            symbols = self._word_to_symbols(w)
            for pair in self.merges:
                i = 0
                merged = []
                while i < len(symbols):
                    if (
                        i < len(symbols) - 1
                        and symbols[i] == pair[0]
                        and symbols[i + 1] == pair[1]
                    ):
                        merged.append(symbols[i] + symbols[i + 1])
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                symbols = merged
            self._cache[w] = symbols
            tokens.extend(symbols)
        return tokens


# ----------------------------------------------------------------------
# 3. N-GRAM LANGUAGE MODEL (TRIGRAM, LAPLACE SMOOTHING)
# ----------------------------------------------------------------------

class TrigramLM:
    def __init__(self):
        self.vocab = set()
        self.bigram_counts = defaultdict(Counter)   # (w1,w2) -> Counter(w3)
        self.context_totals = defaultdict(int)       # (w1,w2) -> total count

    def train(self, tokens):
        self.vocab = set(tokens)
        self.vocab.add("<UNK>")
        padded = ["<s>", "<s>"] + tokens + ["</s>"]
        for i in range(len(padded) - 2):
            w1, w2, w3 = padded[i], padded[i + 1], padded[i + 2]
            self.bigram_counts[(w1, w2)][w3] += 1
            self.context_totals[(w1, w2)] += 1
        self.V = len(self.vocab)

    def prob(self, w1, w2, w3):
        """Probabilitas P(w3 | w1, w2) dengan Laplace (add-one) smoothing."""
        count = self.bigram_counts[(w1, w2)][w3]
        total = self.context_totals[(w1, w2)]
        return (count + 1) / (total + self.V)

    def perplexity(self, tokens):
        padded = ["<s>", "<s>"] + tokens + ["</s>"]
        log_prob_sum = 0.0
        n = 0
        for i in range(len(padded) - 2):
            w1, w2, w3 = padded[i], padded[i + 1], padded[i + 2]
            w3_eval = w3 if w3 in self.vocab else "<UNK>"
            p = self.prob(w1, w2, w3_eval)
            log_prob_sum += math.log(p)
            n += 1
        avg_log_prob = log_prob_sum / n
        return math.exp(-avg_log_prob)

    def generate(self, max_len=30):
        w1, w2 = "<s>", "<s>"
        output = []
        for _ in range(max_len):
            counter = self.bigram_counts[(w1, w2)]
            if not counter:
                break
            candidates, weights = zip(*counter.items())
            next_word = random.choices(candidates, weights=weights, k=1)[0]
            if next_word == "</s>":
                break
            output.append(next_word)
            w1, w2 = w2, next_word
        return output


# ----------------------------------------------------------------------
# 4. EKSPERIMEN: jalankan untuk setiap skema tokenisasi
# ----------------------------------------------------------------------

def split_train_test(tokens, test_ratio=0.1):
    split_point = int(len(tokens) * (1 - test_ratio))
    return tokens[:split_point], tokens[split_point:]


def oov_rate(train_tokens, test_tokens):
    train_vocab = set(train_tokens)
    oov = sum(1 for t in test_tokens if t not in train_vocab)
    return oov / len(test_tokens) if test_tokens else 0.0


def run_experiment(name, tokens, join_fn):
    print("=" * 70)
    print(f"METODE TOKENISASI: {name}")
    print("=" * 70)

    train_tokens, test_tokens = split_train_test(tokens, test_ratio=0.1)
    print(f"Jumlah token total   : {len(tokens)}")
    print(f"Jumlah token train   : {len(train_tokens)}")
    print(f"Jumlah token test    : {len(test_tokens)}")
    print(f"Ukuran vocab (train) : {len(set(train_tokens))}")
    print(f"OOV rate (test)      : {oov_rate(train_tokens, test_tokens):.2%}")

    lm = TrigramLM()
    lm.train(train_tokens)

    ppl = lm.perplexity(test_tokens)
    print(f"Perplexity (test)    : {ppl:.2f}")

    generated = lm.generate(max_len=30)
    generated_str = join_fn(generated)
    print(f"Contoh generasi teks : {generated_str}")
    print()

    return {
        "name": name,
        "n_tokens": len(tokens),
        "vocab_size": len(set(train_tokens)),
        "oov_rate": oov_rate(train_tokens, test_tokens),
        "perplexity": ppl,
        "sample": generated_str,
    }

 
results = []

# (a) Whitespace
ws_tokens = tokenize_whitespace(RAW_TEXT)
results.append(run_experiment(
    "Whitespace", ws_tokens, join_fn=lambda toks: " ".join(toks)
))

# (b) Regex word-level
rw_tokens = tokenize_regex_word(RAW_TEXT)
results.append(run_experiment(
    "Regex Word-level", rw_tokens, join_fn=lambda toks: " ".join(toks)
))

# (c) Character-level
ch_tokens = tokenize_char(RAW_TEXT)
results.append(run_experiment(
    "Character-level", ch_tokens, join_fn=lambda toks: "".join(toks)
))

# (d) Subword (BPE)
bpe = SimpleBPE(num_merges=150)
bpe.train(RAW_TEXT)
bp_tokens = bpe.tokenize(RAW_TEXT)


def join_bpe(tokens):
    text = "".join(tokens)
    text = text.replace("</w>", " ")
    return text.strip()


results.append(run_experiment(
    "Subword (BPE, 150 merges)", bp_tokens, join_fn=join_bpe
))

# ----------------------------------------------------------------------
# 5. RINGKASAN PERBANDINGAN
# ----------------------------------------------------------------------
print("=" * 70)
print("RINGKASAN PERBANDINGAN ANTAR METODE TOKENISASI")
print("=" * 70)
header = f"{'Metode':<28}{'#Token':>8}{'Vocab':>8}{'OOV%':>8}{'Perplexity':>12}"
print(header)
print("-" * len(header))
for r in results:
    print(f"{r['name']:<28}{r['n_tokens']:>8}{r['vocab_size']:>8}{r['oov_rate']*100:>7.1f}%{r['perplexity']:>12.2f}")
