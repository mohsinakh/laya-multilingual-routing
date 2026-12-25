# The training data

## Public sets, messages by real people

They are not copied here. `../get_data.sh` downloads them, and `../prepare_public.py` writes `public.jsonl` with 77,463 messages.

| Set | Messages used | By | Licence |
|---|---|---|---|
| [MASSIVE 1.1](https://github.com/alexa/massive), 12 languages | about 37,800 | Amazon (FitzGerald et al., 2022), made from [SLURP](https://github.com/pswietojanski/slurp) (Bastianelli et al., 2020) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [CLINC150](https://github.com/clinc/oos-eval) | about 15,900 | Larson et al., 2019 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| [Hinglish-TOP](https://github.com/google-research-datasets/Hinglish-TOP-Dataset) | about 15,600 | Google Research (Agarwal et al., 2022) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) | about 8,200 | PolyAI (Casanueva et al., 2020) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

What we changed: only some kinds of requests and languages were taken, a part of the MASSIVE messages was drawn at random, messages over 160
letters and doubles were left out, and each kind got a short description (`public_options.txt`).

## Our own rows

`own_train.jsonl` has 6,437 rows, one JSON object per line. They are made up and contain no messages of users.

| Field | Meaning |
|---|---|
| `kind` | `route` = which action of a bot; the other kinds are decisions that our app takes while it builds or runs a bot |
| `bot` | The bot, for `route` |
| `question`, `options` | What Laya is asked, and the answers with their descriptions |
| `text`, `answer` | The message and the right option |
| `author` | The language model that wrote the row |

With `--valid --people`, `train.py` leaves out nine bots: four that show when to stop, and five with the same subjects as test bots.

## What was kept for testing

- `test_bots.txt`: the nine bots that were tested with messages by real people, and the kinds of requests that belong to them. `dev` was used to choose
  between versions, `final` only at the end. No kind named there is trained on.
- `held_out.txt`: everyday phrases ("hey there") that are in our tests and in the public sets. `prepare_public.py` leaves them out.
