# Recognizing instruments in overlapping music

As a musician, I wanted to mute one instrument in a recording so I could practice its part. This project tackles the first question behind that idea. **Which instruments can a model hear when several are playing together?**

[Open the classification notebook](AudioProjectClassification_v2.ipynb) · [OpenMIC-2018 dataset](https://github.com/cosmir/openmic-2018)

The model predicts instrument presence across 20 categories, including voice. Isolating individual audio tracks remains a future goal.

## Held-out results

The classifier made **8,705 correct decisions across 10,522 reviewed clip–instrument pairs**. For example, a clip reviewed for both guitar and voice contributes two decisions. The score does not measure how often every instrument in a song was identified.

| Metric | Test result |
| --- | ---: |
| Pair accuracy | **82.7%** |
| Majority baseline | 66.3% |
| Improvement | +16.4 percentage points |
| Macro F1 | 0.697 |
| Micro F1 | 0.786 |
| Mean ROC AUC | 0.879 |

The baseline always predicts each instrument’s most common training label. Macro F1 gives each instrument equal weight. Micro F1 pools all reviewed decisions.

### Why accuracy alone was misleading

| Instrument | Reviewed test clips | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Guitar | 436 | 0.972 | 0.986 | 0.979 |
| Cymbals | 436 | 0.936 | 0.983 | 0.959 |
| Cello | 485 | 0.781 | 0.743 | 0.762 |
| Accordion | 538 | 0.745 | 0.304 | 0.432 |
| Clarinet | 640 | 0.615 | 0.058 | 0.107 |

Clarinet accuracy reached 79.1%, yet the detector found only 8 of 137 positive clips. Always predicting absence would have scored 78.6%. A useful next experiment would compare class weighting and instrument-specific thresholds on a validation split drawn from the training set.

## Method

1. Match clip IDs to the official split of 14,915 training clips and 5,085 test clips. Check for unmatched IDs and overlap.
2. Summarize the 128 precomputed VGGish channels with their means and standard deviations over time, giving 256 features per clip.
3. Use the annotation mask to exclude unreviewed pairs. Treat reviewed scores of at least 0.5 as positive. There are 30,746 reviewed training pairs and 10,522 reviewed test pairs.
4. Fit one random forest per instrument with 100 trees, maximum depth 10 and seed 42. Predict presence at probability 0.5. The reported baseline uses no PCA.

## Reproduce the experiment

Use Python 3 in a virtual environment. From the repository root, install the notebook dependencies and launch JupyterLab.

```bash
python -m pip install numpy pandas scikit-learn matplotlib jupyterlab
python -m jupyterlab
```

1. Download and extract [OpenMIC-2018](https://zenodo.org/records/1432913). Keep the dataset local. The notebook reads `openmic-2018.npz`, `class-map.json` and the official split files inside `partitions/`. Raw audio is unnecessary for this baseline.
2. Place the extracted `openmic-2018` folder beside the notebook or edit `ROOT` in the first code cell.
3. Open the v2 notebook and run all cells. If the clip IDs use NumPy object arrays, verify the archive came from the trusted original dataset before setting `TRUST_OPENMIC = True`. Loading pickled data can execute code.
4. Check the split counts above, the per-instrument table and the F1 plot. To export the scores and individual predictions, set `SAVE_RESULTS = True` and rerun the last cell.

## Earlier experiments

- [Spectrogram exploration](InspiritAudioProject.ipynb) uses Librosa to explore Mel spectrograms and PCA.
- [Original classifier](AudioProjectClassification.ipynb) records early experiments. Its training cell used an unverified target array instead of the instrument label matrix. The historical 100% score is invalid. Use v2 for evaluation.

Dataset credit goes to Humphrey, Durand and McFee, *OpenMIC-2018: An Open Data-set for Multiple Instrument Recognition* (ISMIR 2018).
