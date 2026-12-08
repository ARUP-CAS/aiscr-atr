# Fine-tuning PP-DocLayoutV3 with the `handwriting` class

Goal: a layout model with the PP-DocLayoutV3 label set (25 classes) plus a new
`handwriting` class for handwritten additions and notes. The resulting model will be
published and plugged into the `models/layout-ppdoclayoutv3` service as a new revision.

## Data

| Source | Pages | Licence | Use |
|---|---|---|---|
| [LADaS](https://huggingface.co/datasets/almanach/LADaS) (Inria, ALMANaCH), revision `2c1f39f` | 6,059 | CC-BY-4.0 | train/val/test as in LADaS |
| AMČR annotations from eScriptorium (SegmOnto) | 100 | internal | train/val/test 60/20/20 by document |

SegmOnto zones are mapped to V3 classes according to [`mapping.yaml`](mapping.yaml)
(decisions open for review are marked "REVIEW"). Handwritten additions
(`MarginTextZone-ManuscriptAddendum`) → `handwriting`.

Object counts after mapping (17 Nov 2026):

| class | train | val | test |
|---|---|---|---|
| text | 31,675 | 5,175 | 2,587 |
| paragraph_title | 4,570 | 830 | 472 |
| number | 3,884 | 601 | 258 |
| image | 3,404 | 541 | 326 |
| figure_title | 2,515 | 361 | 199 |
| header | 2,116 | 284 | 151 |
| **handwriting** | **1,147** | **260** | **114** |
| footnote | 685 | 80 | 40 |
| table | 511 | 95 | 63 |
| aside_text | 497 | 45 | 25 |
| seal | 445 | 76 | 40 |
| footer | 333 | 45 | 24 |
| display_formula | 226 | 46 | 15 |
| doc_title | 156 | 27 | 14 |
| other V3 classes | 0 | 0 | 0 |

Classes missing from the data (abstract, algorithm, chart, content, reference, …)
get pseudo-labels from the original model via `to_paddlex.py`, so the model does not forget them.

## Procedure

```bash
# 1. COCO dataset (~2 GB, outside git)
python training/layout/build_dataset.py --ladas ~/.cache/aiscr-atr/datasets/ladas \
    --escriptorium EXPORT_ZK EXPORT_DS --out ~/.cache/aiscr-atr/datasets/ppdoclayoutv3-hw

# 2. PaddleX format: polygons, reading order and pseudo-labels from the original model
#    (needs a running layout service; ~1 h on CPU)
python training/layout/to_paddlex.py ~/.cache/aiscr-atr/datasets/ppdoclayoutv3-hw \
    --out ~/.cache/aiscr-atr/datasets/ppdoclayoutv3-hw-paddlex --layout-url http://127.0.0.1:18002

# 3. training in PyTorch (AMD ROCm, NVIDIA CUDA and DGX Spark)
pip install -r training/layout/requirements.txt   # + torch for your GPU, see requirements.txt
python training/layout/train_torch.py --data ~/.cache/aiscr-atr/datasets/ppdoclayoutv3-hw-paddlex \
    --out runs/baseline --eval-only                 # base model for comparison
python training/layout/train_torch.py --data ~/.cache/aiscr-atr/datasets/ppdoclayoutv3-hw-paddlex \
    --out runs/hw-v1 --epochs 30 --batch-size 8

# 4. the result runs/hw-v1/best is in transformers format; the layout service loads it with:
#    MODEL_ID=/path/runs/hw-v1/best MODEL_REVISION=main
```

## Where to train

Official PP-DocLayoutV3 training exists only in PaddleX, and PaddlePaddle has no GPU build
for AMD (ROCm) or ARM (DGX Spark). That is why `train_torch.py` trains the transformers
implementation directly in PyTorch:

- RT-DETR loss from transformers (same model family): block classes and boxes,
  auxiliary decoder losses, denoising;
- the class head is extended from 25 to 26; the original classes keep their weights,
  `handwriting` starts from the weights of the `text` class;
- the reading-order head and the mask head are frozen (the data has neither);
- runs on AMD RX 7900 XTX (ROCm), NVIDIA and DGX Spark; verified on CPU for a few steps.

Reading order is therefore not trained, but not directly degraded either; changes to the
shared layers can affect it, so check it after training.

## Results

### Run `hw-v1` (17 Nov 2026, RX 7900 XTX, ROCm 6.4)

Learning rate 5e-5 (backbone 5e-6), batch 8, bf16, about 5 minutes per epoch. Stopped after
15 epochs; the best is epoch 4. Overall mAP then declined only because of rare pseudo-labelled
classes (`algorithm`, `chart`); the main classes did not change. The best model is therefore
now selected by AP50 of the manually annotated classes.

Coverage of annotated regions on AMČR pages outside the training split
(`scripts/eval_layout_segmonto.py --only`, 38 pages, 833 regions):

| region | original PP-DocLayoutV3 | `hw-v1` |
|---|---|---|
| handwritten addition (16) | 38 % | 81 % |
| header and footer (17) | 24 % | 100 % |
| form (97) | 79 % | 99 % |
| signature, date, address (39) | 82 % | 97 % |
| heading (18) | 89 % | 100 % |
| paragraph (60) | 93 % | 100 % |
| total | 88 % | 99 % |

Of the 13 handwritten additions found, 11 have the class `handwriting`. The sample is small,
and 20 of the 38 pages were in the validation split used to select the epoch (they did not
contribute to the weights).

### Run `hw-v2` (17 Nov 2026)

Learning rate 2e-5 (backbone 2e-6), 12 epochs, best model by AP50 of the annotated classes.
Validation rises smoothly and holds from epoch 5 on (AP50 of annotated classes 0.744–0.751,
`handwriting` AP50 0.62–0.69); the best is epoch 7.

Comparison of both runs:

| | `hw-v1` | `hw-v2` |
|---|---|---|
| validation: mAP of annotated classes | 0.506 | 0.505 |
| validation: mAP of all classes | 0.431 | 0.434 |
| AMČR outside training: covered | 99 % (5 missing) | 99 % (6 missing) |
| AMČR: handwritten addition covered | 81 % (11× `handwriting`) | 81 % (11× `handwriting`) |
| AMČR: exact block–region match | 324 | 259 |
| AMČR: `text` / `table` blocks | 396 / 58 | 199 / 62 |

Both models are equivalent on validation and coverage. `hw-v1` additionally returns individual
form fields as text blocks inside the table block; the overlap refinement (`layout_refiner`)
drops them as nested. After that step, forms come out as a single table block as follows
(47 forms on 38 AMČR pages outside training):

| | `hw-v1` | `hw-v2` |
|---|---|---|
| form as a single `table` block | 43/47 (91 %) | 40/47 (85 %) |
| blocks inside a form (mean) | 1.4 | 1.7 |

For the requirement "form = one table", `hw-v1` therefore does slightly better in the pipeline;
the difference is 3 forms on a small sample. `hw-v2` has a more stable training curve.

## Open points

- Zone mapping confirmed on 17 Nov 2026 (forms as `table`).
- AMČR annotations may be used for training (17 Nov 2026); the model is published, not the data.
- The reading-order head is not trained yet; our own reading-order annotations would allow fine-tuning it.
- Publication: run `hw-v1` is on Hugging Face as `aiscr/ArchaeoDocLayout`, tag `v0.1`
  (Apache-2.0, still a private repository); `hw-v2` stays only on the training machine.
