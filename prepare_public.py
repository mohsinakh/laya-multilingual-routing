"""The public message sets in one form, and the test bots whose messages were written by real people.   prepare_public.py writes
data/test_bots.json (options and messages) and data/public.jsonl (what training may use)."""
import csv, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
D = Path(__file__).resolve().parent / "data"; P = D / "public"
LANG = {"en-US": 1.0, "hi-IN": .5, "de-DE": .25, "es-ES": .25, "fr-FR": .25, "pt-PT": .15, "ur-PK": .25, "bn-BD": .15, "ta-IN": .15, "id-ID": .15, "ar-SA": .15, "ru-RU": .15}
# Kinds that mean the same as a kind of a test bot, or belong to its subject: not used for training either. The last line belongs to subjects of the fresh bots.
SAME = """massive.cooking_query clinc.smart_home massive.play_music clinc.play_music clinc.next_song clinc.update_playlist massive.music_likeness massive.music_settings massive.play_radio
massive.recommendation_locations clinc.shopping_list clinc.shopping_list_update clinc.todo_list clinc.todo_list_update clinc.schedule_meeting clinc.meeting_schedule
top.DELETE_TIMER top.UPDATE_TIMER top.STOP_MUSIC top.LOOP_MUSIC top.START_SHUFFLE_MUSIC top.ADD_TO_PLAYLIST_MUSIC top.REMOVE_FROM_PLAYLIST_MUSIC top.UNSUPPORTED_MUSIC top.SET_DEFAULT_PROVIDER_MUSIC
banking.transfer_into_account clinc.transfer clinc.oil_change_when
massive.qa_currency clinc.exchange_rate banking.exchange_rate massive.transport_query""".split()
def plain(t): return " ".join(re.findall(r"\w+", t.lower()))
def rows():
    """(set, kind, language, id, text): id is the same for translations of one message."""
    c = json.loads((P / "clinc150/data_full.json").read_text())
    for part, ms in c.items():
        for i, (t, l) in enumerate(ms): yield "clinc", "clinc." + l, "en", f"c{part}{i}", t
    for lang in LANG:
        for line in open(P / f"massive/1.1/data/{lang}.jsonl", encoding="utf-8"):
            r = json.loads(line); yield "massive", "massive." + r["intent"], lang[:2], "m" + r["id"], r["utt"]
    for r in csv.DictReader(open(P / "banking77/train.csv", encoding="utf-8")): yield "banking", "banking." + r["category"].rstrip("?"), "en", "b", " ".join(r["text"].split())
    for part in ("train", "validation", "test"):
        for i, line in enumerate(open(P / f"hinglish_top/{part}.tsv", encoding="utf-8").read().split("\n")[1:]):
            x = line.split("\t"); k = re.match(r"\[IN:(\w+)", x[2]) if len(x) > 4 else None
            if k:
                for lang, t in (("en", x[0]), ("hinglish", x[1])): yield "top", "top." + k.group(1), lang, f"t{part}{i}", re.sub(r" ([.,?!:'])", r"\1", t).strip()
def bots():
    out = []
    for line in (D / "test_bots.txt").read_text().splitlines():
        if line.startswith("## "): i, n, use, ask = [x.strip() for x in line[3:].split("|")]; out.append({"id": i, "name": n, "use": use, "ask": [ask.removeprefix("ask: ")], "options": {}, "kinds": {}})
        elif line.startswith("@"): o, d, k = [x.strip() for x in line[1:].split("|")]; out[-1]["options"][o] = d; out[-1]["kinds"][o] = [x.strip() for x in k.split(",")]
    return out
if __name__ == "__main__":
    rng = random.Random(5); by = defaultdict(list); everything = list(rows())
    for s, k, lang, i, t in everything: by[k].append((lang, i, t))
    test = bots(); used = {k for b in test for ks in b["kinds"].values() for k in ks} - {"clinc.oos"} | set(SAME)
    taken_ids, taken = set(), set(); print("unknown kinds:", [k for k in used if k not in by])
    for b in test:
        b["messages"] = []
        for o, ks in b["kinds"].items():
            want = 9 if o != "llm_answer" else 22; got = 0
            groups = [[m for m in by[k] if m[0] in ("en", "hi", "hinglish") and (m[0] != "hi" or k.startswith("massive"))] for k in ks]
            for g in groups: rng.shuffle(g)
            n = 0
            while got < want:
                ki = n % len(ks) if o != "llm_answer" or n < 14 else len(ks) - 1; n += 1  # llm_answer: about half are near misses, the rest fits nothing
                lang = rng.choices(["en", "hinglish" if ks[ki].startswith("top") else "hi"], [.6, .4] if ks[ki].startswith("top") else [.85, .15])[0]
                m = next((m for m in groups[ki] if m[0] == lang and m[1] not in taken_ids and plain(m[2]) not in taken), None) or next((m for m in groups[ki] if m[1] not in taken_ids and plain(m[2]) not in taken), None)
                if not m: 
                    if n > 200: break
                    continue
                taken.add(plain(m[2])); got += 1
                if m[1] != "b": taken_ids.add(m[1])
                b["messages"].append({"text": m[2], "label": o, "lang": m[0], "kind": ks[ki]})
    (D / "test_bots.json").write_text(json.dumps(test, ensure_ascii=False, indent=1))
    oos = {plain(t) for s, k, l, i, t in everything if k == "clinc.oos"}
    keep, seen, n = [], set(), Counter()
    for s, k, lang, i, t in everything:
        q = plain(t)
        if k in used or i in taken_ids or q in taken or not q or (k, q) in seen or len(t) > 160: continue
        full = {"en": "en-US", "hi": "hi-IN", "de": "de-DE", "es": "es-ES", "fr": "fr-FR", "pt": "pt-PT", "ur": "ur-PK", "bn": "bn-BD", "ta": "ta-IN", "id": "id-ID", "ar": "ar-SA", "ru": "ru-RU"}.get(lang)
        if s == "massive" and rng.random() > LANG[full]: continue
        seen.add((k, q)); keep.append({"set": s, "kind": k, "lang": lang, "text": t}); n[(s, lang)] += 1
    # "hey there" and the like: messages of our test bots that people also say in these sets
    held = set((D / "held_out.txt").read_text().splitlines())
    keep = [r for r in keep if " ".join(r["text"].lower().strip(" .!?").split()) not in held]
    with open(D / "public.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
    print(len(keep), "rows for training,", len({r["kind"] for r in keep}), "kinds;", dict(n))
    for b in test: print(b["id"], b["use"], len(b["messages"]), dict(Counter(m["lang"] for m in b["messages"])))
