"""Fine-tunes Laya's own weights on the training part of the dataset.

Two lessons in every step, both through the same encoder:
 1. "bot" (what the app does): take a bot, let a small classifier learn from some of its examples through layers 8,
    11 and 14 and the letters, as the app combines them, and let it decide on other messages of that bot. Laya is
    corrected so that such a classifier gets more of them right, on a bot it does not know.
 2. "own": Laya's own way, all 22 layers and its head, with the question and the options in the text.

Only small added matrices (LoRA) and Laya's head are trained; the original folder is never written.
Progress is saved every SAVE steps, and the same command goes on where it stopped.

  train.py <name> [--steps 600] [--own 1] [--bot 1] [--lr 2e-4] [--rank 16] [--valid] [--people 0.5] [--shots 0.8] [--start people/step800.pt] [--seed 0]
"""
import argparse, json, math, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from model import *
from helpers import ASK, Dice, casual, kind_text, letters

ROOT = Path(__file__).resolve().parent
VALID = ("shares_bot", "ticket_bot", "trip_bot", "baby_bot")  # with --valid: not trained on, to see when to stop
SAVE = 50
APART = ("todo_bot", "recipe_bot", "car_bot", "music_bot", "shift_bot")  # the same subjects as the bots with human-written test messages

class Added(nn.Module):
    def __init__(self, base, rank):
        super().__init__(); self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features)); self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.to(base.weight.device)
    def forward(self, x): return self.base(x) + F.linear(F.linear(x, self.a), self.b)

def add_lora(model, rank):
    for l in model.encoder.layers:
        for part, name in ((l.attn, "Wqkv"), (l.attn, "Wo"), (l.mlp, "Wi"), (l.mlp, "Wo")):
            setattr(part, name, Added(getattr(part, name), rank))

def merged(model):
    """The weights in Laya's own form, ready to be saved."""
    out = {}
    for k, v in model.state_dict().items():
        if k.endswith((".a", ".b")): continue
        out[k.replace(".base.", ".")] = v.detach().float().cpu()
    for n, m in model.named_modules():
        if isinstance(m, Added): out[n + ".weight"] = (m.base.weight + m.b @ m.a).detach().float().cpu()
    out["encoder.embeddings.tok_embeddings.weight"] = model.encoder.embeddings.tok_embeddings.table[0]
    return out

def unit(x): return x / (x.norm(dim=-1, keepdim=True) + 1e-6)

def decide(f_s, f_q, k_ss, k_qs, y, k, log_ridge):
    """The app's classifier in a form that can be differentiated: ridge regression on the same likeness between messages."""
    mean, std = f_s.mean(0), f_s.std(0, unbiased=False) + 1e-3
    s, q = unit((f_s - mean) / std), unit((f_q - mean) / std)
    n = s.shape[1] + 1
    gram = (torch.einsum("ild,jld->ij", s, s) + k_ss) / n; cross = (torch.einsum("ild,jld->ij", q, s) + k_qs) / n
    gram, cross = gram.cpu().double(), cross.cpu().double()
    target = F.one_hot(y, k).double(); target = target - target.mean(0)
    w = (len(y) / (k * torch.bincount(y, minlength=k).clamp(min=1).double()))[y]  # every option weighs the same
    alpha = torch.linalg.solve(gram + torch.diag(log_ridge.exp().cpu().double() / w), target)
    return (cross @ alpha).float()

def read_sorted(model, tok, texts, dev, size=24):
    """Texts of about the same length together: less padding, so less memory and time."""
    items = text_items(tok, texts); order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    empty = text_items(tok, [""])[0]; parts = [[items[i] for i in order[k:k + size]] for k in range(0, len(order), size)]
    x = torch.cat([layers(model, batch(tok, p + [empty] * (size - len(p)), dev, 8))[:len(p)] for p in parts])
    back = torch.empty(len(order), dtype=torch.long); back[torch.tensor(order)] = torch.arange(len(order))
    return x[back.to(dev)]

class Lessons:
    def __init__(self, rows, tok, rng):
        self.tok, self.rng = tok, rng
        self.own = rows
        self.bots = {}
        for r in rows:
            b = self.bots.setdefault(r["bot"] or r["kind"], {})
            b.setdefault(r["answer"], []).append((kind_text(r), r["author"]))
        self.bots = {n: b for n, b in self.bots.items() if len(b) > 1}
        self.names = [n for n in self.bots if n.endswith("_bot")]; self.kinds = [n for n in self.bots if not n.endswith("_bot")]
    def episode(self, per=8, ask=6):
        rng = self.rng
        name = rng.choice(self.names if rng.random() < .75 else self.kinds)
        b = {l: list(m) for l, m in self.bots[name].items()}
        if name in self.names and rng.random() < .5:  # another bot: some actions are missing, or come from elsewhere
            acts = [l for l in b if l != "llm_answer"]; gone = rng.sample(acts, rng.randint(0, max(0, len(acts) - 2)))
            for l in gone: b["llm_answer"] += rng.sample(b.pop(l), 5)
            if rng.random() < .5:
                other = self.bots[rng.choice([n for n in self.names if n != name])]
                for l in rng.sample([l for l in other if l != "llm_answer"], rng.randint(1, 2)): b.setdefault("other_" + l, list(other[l]))
        support, query = [], []
        for c, l in enumerate(b):
            m = b[l]; rng.shuffle(m)
            llm = [x for x in m if x[1] != "claude"]; hand = [x for x in m if x[1] == "claude"]
            n = rng.randint(max(4, per - 3), per + 4)
            if len(llm) >= n and rng.random() < .8: s, q = llm[:n], hand or llm[n:]   # as in the app: learns from the LLM's, decides on a person's
            else: s, q = m[:min(n, len(m) - 2)], m[min(n, len(m) - 2):]
            support += [(t, c) for t, _ in s]; query += [(t, c) for t, _ in q[:ask + 2 * (l == "llm_answer")]]
        return support, query, len(b)
    def questions(self, size, shots=False):
        rng = self.rng; out = []
        for r in [rng.choice([x for x in self.own if x["kind"] != "route"]) if rng.random() < .35 else rng.choice(self.own) for _ in range(size)]:
            r = dict(r); o = dict(r["options"])
            if r["kind"] == "route":
                others = [l for l in o if l not in ("llm_answer", r["answer"])]
                for l in rng.sample(others, rng.randint(0, max(0, len(others) - 1))) if rng.random() < .3 else []: o.pop(l)
                if r["answer"] != "llm_answer" and rng.random() < .08 and len(o) > 2: o.pop(r["answer"]); r["answer"] = "llm_answer"
            r["options"] = o
            if shots and r["kind"] == "route":
                pool = self.bots[r["bot"]]; r["shown"] = {}
                for l in o:
                    ms = [t for t, by in pool.get(l, []) if by != "claude" or rng.random() < .3] or [t for t, _ in pool.get(l, [])]
                    r["shown"][l] = closest(r["text"], [t for t in rng.sample(ms, min(len(ms), rng.choice([8, 16, 24]))) if t.lower() != r["text"].lower()], rng.choice([2, 3]))
            order = list(range(len(o))); rng.shuffle(order)
            out.append(question_item(self.tok, r, order))
        return out

CLINC = """freeze_account routing pin_change bill_due pay_bill account_blocked interest_rate min_payment bill_balance transfer order_checks balance spending_history transactions report_fraud
replacement_card_duration expiration_date damaged_card improve_credit_score report_lost_card card_declined credit_limit_change apr redeem_rewards credit_limit rewards_balance application_status credit_score new_card international_fees
translate travel_suggestion vaccines book_flight flight_status lost_luggage international_visa timezone exchange_rate travel_alert plug_type carry_on book_hotel car_rental travel_notification
traffic directions current_location distance uber
weather time date alarm text spelling make_call timer definition find_phone share_location measurement_conversion flip_coin roll_dice calculator reminder reminder_update calendar calendar_update next_holiday order order_status
change_ai_name change_user_name user_name reset_settings whisper_mode change_accent change_language change_speed change_volume repeat sync_device cancel yes no maybe
what_is_your_name who_made_you who_do_you_work_for where_are_you_from how_old_are_you are_you_a_bot what_are_your_hobbies do_you_have_pets what_can_i_ask_you meaning_of_life greeting goodbye thank_you tell_joke fun_fact"""
CHAT = [f"clinc.{k}" for k in CLINC.splitlines()[-1].split()] + ["massive.general_quirky", "massive.general_greet", "massive.qa_factoid"]
REST = ["Greetings, small talk and what the bot cannot do", "Anything else: chat, general questions, things the bot has no action for", "None of the other options fits", "General questions, thanks, feelings, and requests that need another program"]
class Public:
    """Practice bots from messages that real people wrote (public.py): some kinds of requests are the bot's actions, others are what it cannot do."""
    def __init__(self, rng):
        self.rng, self.by, self.about = rng, {}, {}
        for r in map(json.loads, open(ROOT / "data/public.jsonl")): self.by.setdefault(r["kind"], {}).setdefault(r["lang"], []).append(r["text"])
        for line in (ROOT / "data/public_options.txt").read_text().splitlines():
            if " | " in line: k, d = line.split(" | "); self.about[k] = d
        self.by = {k: v for k, v in self.by.items() if sum(map(len, v.values())) >= 25 and (k in self.about or k == "clinc.oos")}
        self.rest = self.by.pop("clinc.oos"); kinds = sorted(self.by); self.sets = {s: [k for k in kinds if k.startswith(s + ".")] for s in ("clinc", "massive", "banking", "top")}
        groups = [[f"clinc.{k}" for k in l.split()] for l in CLINC.splitlines()]
        for k in self.sets["massive"]: groups.append([o for o in kinds if o.startswith(k.split("_")[0] + "_")])
        for w in ("ALARM", "REMINDER", "TIMER", "MESSAGE", "EVENT WEATHER SUNSET SUNRISE", "ESTIMATED DISTANCE DIRECTIONS TRAFFIC ROAD"): groups.append([k for k in self.sets["top"] if any(x in k for x in w.split())])
        self.groups = {}
        for g in {tuple(k for k in g if k in self.by) for g in groups}:
            if len(g) >= 3: self.groups.setdefault(g[0].split(".")[0], []).append(list(g))
        for g in self.groups.values(): g.sort()
        self.groups["banking"] = [self.sets["banking"]]
    def one(self, kind, asked):
        """A message of this kind. asked: as the user types it (many languages), else as an example (mostly English)."""
        rng, m = self.rng, self.by.get(kind, self.rest); langs = list(m); other = [l for l in langs if l != "en"]
        if other and rng.random() < (.55 if asked else .15): l = rng.choice([l for l in other if l in ("hi", "hinglish")] or other) if rng.random() < .4 else rng.choice(other)
        else: l = "en" if "en" in m else rng.choice(langs)
        t = rng.choice(m[l])
        if l in ("en", "hinglish") and rng.random() < (.35 if asked else .1): t = casual(t, Dice(rng.getrandbits(40)))
        return t
    def bot(self, most=6):
        rng = self.rng; s = rng.choices(("clinc", "massive", "top", "banking"), (.33, .35, .22, .10))[0]
        pool = rng.choice(self.groups[s]) if rng.random() < .6 else self.sets[s]
        acts = rng.sample(pool, min(len(pool) - 1, rng.randint(2, most)))
        near = [k for k in pool if k not in acts]; far = [k for k in self.sets[s] if k not in acts] + CHAT
        return acts, [k for k in near + far if k in self.by], near
    def episode(self):
        rng = self.rng; acts, others, near = self.bot(); support, query = [], []
        known = rng.sample(others, min(len(others), rng.randint(3, 6)))  # the examples show only some of what the bot cannot do
        def add(to, c, kinds, n, asked):
            for _ in range(n): to.append((self.one(rng.choice(kinds), asked)[:130], c))
        for c, k in enumerate(acts): add(support, c, [k], rng.randint(5, 12), False); add(query, c, [k], 5, True)
        c = len(acts); add(support, c, known, rng.randint(5, 9), False); add(support, c, ["clinc.oos"] + [k for k in CHAT if k in self.by], rng.randint(3, 6), False)
        add(query, c, near or others, 3, True); add(query, c, others, 3, True); add(query, c, ["clinc.oos"], 3, True)
        have = {t.lower() for t, _ in support}; return support, [q for q in query if q[0].lower() not in have], c + 1
    def question(self, shots=False):
        rng = self.rng; acts, others, near = self.bot(7); opts = {k.split(".")[1].lower(): self.about[k] for k in acts}; opts["llm_answer"] = rng.choice(REST)
        if rng.random() < .75: k = rng.choice(acts); a = k.split(".")[1].lower()
        else: k = rng.choice(["clinc.oos", rng.choice(near or others), rng.choice(others)]); a = "llm_answer"
        r = {"question": ASK, "options": opts, "text": self.one(k, True), "answer": a}
        if shots:
            known = rng.sample(others, min(len(others), 5)) + ["clinc.oos"]
            r["shown"] = {o: closest(r["text"], [t for t in {self.one(x or rng.choice(known), False) for _ in range(rng.choice([6, 10, 16]))} if t.lower() != r["text"].lower()], rng.choice([2, 3])) for o, x in [*((k.split(".")[1].lower(), k) for k in acts), ("llm_answer", None)]}
        return r

def main():
    p = argparse.ArgumentParser(); p.add_argument("name"); p.add_argument("--steps", type=int, default=600); p.add_argument("--own", type=float, default=1); p.add_argument("--bot", type=float, default=1)
    p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--rank", type=int, default=16); p.add_argument("--valid", action="store_true"); p.add_argument("--seed", type=int, default=0); p.add_argument("--stop", type=int, default=0); p.add_argument("--shots", type=float, default=0, help="share of steps whose questions show examples of each option"); p.add_argument("--start", default="", help="a step file of another run to start from"); p.add_argument("--people", type=float, default=0, help="share of lessons from messages that real people wrote")
    a = p.parse_args(); run = ROOT / "runs" / a.name; run.mkdir(parents=True, exist_ok=True)
    (run / "settings.json").write_text(json.dumps(vars(a)))
    torch.manual_seed(a.seed); rng = random.Random(a.seed); dev = "mps"
    rows = [r for r in map(json.loads, open(ROOT / "data/own_train.jsonl")) if not (a.valid and r["bot"] in VALID) and not (a.people and r["bot"] in APART)]
    model, tok = load(); add_lora(model, a.rank); lessons = Lessons(rows, tok, rng); people = Public(rng) if a.people else None
    log_ridge = nn.Parameter(torch.tensor(-3.0)); log_scale = nn.Parameter(torch.tensor(1.5))
    lora = [q for n, q in model.named_parameters() if n.endswith((".a", ".b"))]
    head = [q for m in (model.head, model.scorer, model.type_emb) for q in m.parameters()] if a.own else []
    for q in head: q.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr}, {"params": head, "lr": a.lr / 4}, {"params": [log_ridge, log_scale], "lr": 1e-2, "weight_decay": 0}], weight_decay=0.01)
    for g in opt.param_groups: g["top"] = g["lr"]
    names = {n: q for n, q in model.named_parameters() if q.requires_grad}; step, file = 0, run / "progress.pt"
    if a.start and not file.exists():
        with torch.no_grad(): [names[n].copy_(v.float().to(dev)) for n, v in torch.load(ROOT / "runs" / a.start, weights_only=False).items() if n in names]
    if file.exists():
        s = torch.load(file, weights_only=False); step = s["step"]
        with torch.no_grad(): [names[n].copy_(v.to(dev)) for n, v in s["weights"].items()]
        opt.load_state_dict(s["opt"]); rng.setstate(s["rng"]); log_ridge.data, log_scale.data = s["ridge"], s["scale"]
        for g, top in zip(opt.param_groups, (a.lr, a.lr / 4, 1e-2)): g["top"] = top
        print("goes on from step", step, flush=True)
    print(f"{len(rows)} rows, {len(lessons.names)} bots, {sum(q.numel() for q in lora) / 1e6:.1f} M added numbers, head {sum(q.numel() for q in head) / 1e6:.1f} M", flush=True)
    model.train(); [setattr(m, "p", 0.0) for m in model.modules() if isinstance(m, nn.Dropout)]
    seen, start = {"bot": [], "own": [], "bot_ok": [], "own_ok": []}, time.time()
    end = a.stop or a.steps
    while step < end:
        f = min(1, (step + 1) / 40) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups: g["lr"] = g["top"] * f
        if a.bot:
            s, q, k = people.episode() if a.people and rng.random() < a.people else lessons.episode(); texts = [t for t, _ in s + q]; m = len(s)
            x = read_sorted(model, tok, texts, dev)
            l = torch.tensor(letters(texts)); y = torch.tensor([c for _, c in s]); want = torch.tensor([c for _, c in q])
            z = decide(x[:m], x[m:], (l[:m] @ l[:m].T).to(dev), (l[m:] @ l[:m].T).to(dev), y, k, log_ridge) * log_scale.exp()
            loss = F.cross_entropy(z, want, label_smoothing=0.02); (loss * a.bot).backward()
            seen["bot"].append(loss.item()); seen["bot_ok"].append((z.argmax(1) == want).float().mean().item())
        if a.own:
            shots = a.shots and rng.random() < a.shots; count, longest = (4, 256) if shots else (6, 128) if step % 4 else (4, 192); items = []  # two fixed shapes: the Mac's GPU is slow with new ones
            while len(items) < count:
                r = people.question(shots) if rng.random() < a.people else None
                x = question_item(tok, r, rng.sample(range(len(r["options"])), len(r["options"]))) if r else lessons.questions(1, shots)[0]
                if len(x["ids"]) <= longest: items.append(x)
            b = batch(tok, items, dev, longest); z = answer(model, b); loss = F.cross_entropy(z, b["label"]); (loss * a.own * 0.5).backward()
            total, ok = loss.item(), (z.argmax(1) == b["label"]).sum().item()
            seen["own"].append(total); seen["own_ok"].append(ok / len(items))
        nn.utils.clip_grad_norm_(lora + head, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 25 == 0:
            print(f"step {step} {(time.time() - start) / 25:.2f} s/step " + " ".join(f"{k} {np.mean(v):.3f}" for k, v in seen.items() if v) + f" ridge {log_ridge.item():.2f} scale {log_scale.item():.2f}", flush=True)
            seen, start = {k: [] for k in seen}, time.time()
        if step % SAVE == 0 or step == end:
            tmp = file.with_suffix(".tmp"); torch.save({"step": step, "weights": {n: q.detach().cpu() for n, q in names.items()}, "opt": opt.state_dict(), "rng": rng.getstate(), "ridge": log_ridge.data, "scale": log_scale.data}, tmp); os.replace(tmp, file)
            if step % 200 == 0 or step == end: torch.save({n: q.detach().half().cpu() for n, q in names.items()}, run / f"step{step}.pt")
        if step % 20 == 0: torch.mps.empty_cache()
    print("done", flush=True)

if __name__ == "__main__": main()
