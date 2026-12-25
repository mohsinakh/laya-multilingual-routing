"""Small helpers of the training: the question, the letter features of the app's classifier, and typing the way people do in a hurry."""
import re, zlib
import numpy as np

ASK = "Which option should handle the user's message?"  # Laya was trained with exactly this sentence
CHAR_DIM = 2048
M64 = (1 << 64) - 1

def letters(texts):
    """Hashed letter groups and words. They catch slips and names that the encoder blurs together."""
    x = np.zeros((len(texts), CHAR_DIM), np.float32)
    for row, text in zip(x, texts):
        s = " " + re.sub(r"\d", "0", " ".join(re.findall(r"\w+", text.lower()))) + " "
        for g in [s[i:i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1)] + ["w:" + w for w in s.split()] * 2: row[zlib.crc32(g.encode()) % CHAR_DIM] += 1
    x = np.log1p(x); return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)

SUBJECT = {"names_it": ("Does the message say ", "?"), "item_fits": ("Is this title really about ", "?")}
def kind_text(r):
    """For two kinds of questions the subject belongs to the text."""
    if r["kind"] not in SUBJECT: return r["text"]
    before, after = SUBJECT[r["kind"]]; return f"{r['question'].removeprefix(before).rstrip(after)}: {r['text']}"

class Dice:
    def __init__(s, seed): s.x = seed
    def below(s, n):
        s.x = (s.x + 0x9E3779B97F4A7C15) & M64; z = s.x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return (z ^ (z >> 31)) % max(n, 1)
    def chance(s, p): return s.below(100) < p
SHORT = [("i would like", "wanna"), ("messages", "msgs"), ("tomorrow", "tmrw"), ("message", "msg"), ("give me", "gimme"), ("show me", "show"), ("can you", "can u"), ("what is", "whats"), ("what's", "whats"), ("i want", "wanna"), ("please", "pls"), ("today", "2day"), ("your", "ur"), ("with", "w"), ("you", "u"), ("are", "r"), ("for", "4"), ("and", "n"), ("the", ""), ("to", "2"), ("an", ""), ("a", "")]
def casual(text, d):
    w = re.sub(r"[.!?,]+$", "", text.lower()).split()
    for long, short in SHORT:
        if not d.chance(70): continue
        l = long.split(" ")
        while True:
            i = next((i for i in range(len(w) - len(l) + 1) if w[i:i + len(l)] == l), None)
            if i is None: break
            w[i:i + len(l)] = [short] if short else []
    return " ".join(w)
