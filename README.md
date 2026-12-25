# Laya Multilingual, fine-tuned for routing chat messages

Training code and our own training rows for
**[mohsinakh/laya-multilingual-routing](https://huggingface.co/mohsinakh/laya-multilingual-routing)**, a fine-tuned version of
[laya-multilingual](https://huggingface.co/convaiinnovations/laya-multilingual) by Convai Innovations / Embedding Space.

It is made for one question: **which action of a small bot does this message need, or should an LLM answer it?** This is not an official Laya release.

## Download the model

```bash
pip install huggingface_hub
hf download mohsinakh/laya-multilingual-routing --local-dir laya-multilingual-routing
```

Take the whole folder, about 680 MB, not just `model.safetensors`. How to ask it a question is on the
[model page](https://huggingface.co/mohsinakh/laya-multilingual-routing#use-it).

## Results

Share of right choices on bots that were not in the training, measured once at the end, on 25 December 2026. The table adds one change per
line. The lines marked "app" are changes in our desktop app, not in the weights.

| | Six bots, 1,347 messages by real people | Eight bots, 448 messages written by an LLM | Three older bots, 177 messages |
|---|---|---|---|
| Original weights, the app as it was | 71.4% | 65.4% | 89.3% |
| + a second set of examples per bot (app) | 75.6% | 71.7% | 91.5% |
| + **the fine-tuned weights** | 78.0% | 82.1% | 91.5% |
| + Laya's own answer and a formula for certainty (app) | **80.0%** | **83.7%** | **91.5%** |

The same messages asked directly, without the app and without example messages:

| | Six bots, messages by real people | Eight bots, messages written by an LLM |
|---|---|---|
| Original | 61.2% | 43.8% |
| **Fine-tuned** | **75.9%** | **71.4%** |

The messages by real people come from the same public sets as the training messages, but from other kinds of requests. Expect a smaller gain
with your own messages. More limits are on the [model page](https://huggingface.co/mohsinakh/laya-multilingual-routing#limits).

These tests ran in our app, which is not public, so this repository does not repeat them. It has everything that the training needs.

## Train it yourself

You need a Mac with an Apple chip (the code uses its GPU through `mps`), Python 3.12 and about 5 GB of free disk. We used an M1 with 8 GB.

```bash
python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
hf download convaiinnovations/laya-multilingual --local-dir laya-multilingual   # the original weights
./get_data.sh && python prepare_public.py                                       # the four public sets

python train.py people --steps 800 --valid --people 0.5
python train.py shots  --steps 450 --valid --people 0.5 --shots 0.8 --lr 1.5e-4 --seed 1 --start people/step800.pt
python train.py longer --steps 800 --valid --people 0.5 --shots 0.8 --seed 2 --start shots/step450.pt

python export.py shots 450 out/shots && python export.py longer 800 out/longer
python mix.py out/shots out/longer out/final                                    # the mean of the two
```

The three runs took about 3 hours. Progress is saved every 50 steps, and the same command goes on where it stopped. You will not get the same
numbers to the last digit: our first run still had 38 more public rows, which were taken out after we found ten test phrases among them.

| File | What it does |
|---|---|
| `train.py` | The two lessons, LoRA, and saving the progress |
| `model.py` | Loads Laya, and writes a question with its options and examples the way Laya reads them |
| `helpers.py` | Letter features of the app's classifier, and typing the way people do in a hurry |
| `prepare_public.py` | Brings the four public sets into one form and leaves out everything that belongs to the tests |
| `export.py`, `mix.py` | Merge the trained part into the weights, and take the mean of two versions |

## Data

- `data/own_train.jsonl`: 6,437 made-up rows of our own, written by language models (Claude, gpt-oss and Qwen). The runs above use 5,298 of them.
- The four public sets are **not** copied here. `get_data.sh` downloads them from their owners: MASSIVE 1.1, CLINC150, Hinglish-TOP and BANKING77.

Links, licences and what we took from each: [data/README.md](data/README.md).

## Licence and credits

Code, our rows and the weights: [Apache-2.0](LICENSE), like the original Laya. The public sets keep their own licences. If you use this in a paper,
please cite the [Laya paper](https://doi.org/10.20944/preprints202611.0781.v1) and the four sets.
