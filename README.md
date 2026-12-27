# Heart murmur detection from sound

A small neural network that listens to heart recordings and flags murmurs, with a check that it really uses the murmur and not something else in the recording.

**[Try the demo](https://lamprininik.github.io/heart-murmur-cnn/)**: listen to eight real recordings, make your call, then see what the network heard.

## What a murmur looks like

| Murmur | No murmur |
|---|---|
| ![Recording with a murmur: sound fills every systole](figures/first_look.png) | ![Recording without a murmur: systole is almost silent](figures/no_murmur.png) |

Orange marks systole, the moment the heart contracts. With a murmur it is full of sound. Without one it is nearly quiet between two clear beats. The three bright clouds on the right are noise, probably breathing: they do not follow the heartbeat, and the network has to learn to ignore them.

## Results

Test set of 134 patients, 28 of them with a murmur. It was opened once, after the model and its threshold were fixed on validation.

| Per patient | Result | 95% interval |
|---|---|---|
| AUROC | 0.932 | 0.874 to 0.978 |
| AUPRC (chance: 0.21) | 0.870 | 0.767 to 0.952 |
| Sensitivity | 0.857 (24 of 28) | 0.714 to 0.971 |
| Specificity | 0.783 (83 of 106) | 0.701 to 0.857 |

The threshold aims for 90% sensitivity on validation, so the network prefers a false alarm to a missed murmur. About half of its alarms are false.

## Does it hear the murmur?

A network can score well for the wrong reason, such as background noise. To test this, I replaced parts of each validation recording with other sound from the same recording and scored it again:

| Version | AUPRC | AUROC |
|---|---|---|
| Original | 0.920 | 0.971 |
| **Systole replaced with diastole** | **0.306** | **0.541** |
| Control: same edit during diastole | 0.923 | 0.971 |
| Control: systole frames shuffled | 0.854 | 0.916 |

Most murmurs happen in systole. Without that sound the network falls close to guessing, while the same amount of editing elsewhere changes nothing. This check used one of the five networks, on 428 recordings.

## How it works

```mermaid
flowchart LR
    A["Log-mel spectrogram<br/>1 × 64 × 200"] --> B["Block 1<br/>16 × 32 × 100"]
    B --> C["Block 2<br/>32 × 16 × 50"]
    C --> D["Block 3<br/>64 × 8 × 25"]
    D --> E["Block 4<br/>128 × 4 × 12"]
    E --> F["Global average pooling<br/>128"]
    F --> G["Dropout + linear<br/>murmur score"]
```

Sizes are channels × mel bands × time frames. Each block is two rounds of 3 × 3 convolution, batch norm and ReLU, then one max pooling that halves the picture.

1. **Split by person.** 70% train, 15% validation, 15% test. Some people were recorded twice under different IDs, and those stay together.
2. **Label by recording.** A murmur is often audible at only some of the positions on the chest, so a recording counts as positive only where it was heard.
3. **Spectrograms.** Log-mel, 64 bands from 25 to 800 Hz, scaled per recording so that a single loud click does not matter.
4. **Network.** Four convolutional blocks and global average pooling, about 294,000 parameters. It trains on random 5-second crops, in about 10 minutes on a laptop CPU.
5. **Decision.** Five networks with different random seeds are averaged. A patient's score is that of their most suspicious recording.

Averaging did not raise the test AUPRC (0.870, against a mean of 0.869 for the single networks). It gave fewer false alarms than they did on average, 23 against 28, at a similar sensitivity.

## Limits

- The test set has only 28 patients with a murmur, so the intervals are wide.
- Nearly all recordings come from children in one region of Brazil. Adults and other stethoscopes are untested.
- 68 patients whose murmur status was marked unknown were left out. They are probably the hardest cases, so real use would be harder than this test.
- Infants may get more false alarms: 8 of 24, against 21 of 145 for the child age group, over validation and test together. The groups are too small to be sure.

This is a student project, not a medical device.

## Run it

Python 3.12. The dataset is about 450 MB.

```bash
pip install -r requirements.txt
mkdir -p data
wget -O data/circor.zip https://physionet.org/content/circor-heart-sound/get-zip/1.0.3/
unzip -q data/circor.zip -d data

python src/split.py              # patient-level split
python src/dataset.py            # spectrograms

python src/train.py              # first network, in runs/baseline
for s in 1 2 3 4; do python src/train.py --seed $s --out runs/seed$s; done

python src/ensemble.py           # validation, picks the threshold
python src/ensemble.py --split test
python src/evaluate.py           # one network alone
python src/sanity_check.py       # does it hear the murmur?
python src/export_demo.py        # data for the demo page
```

## Data

[The CirCor DigiScope Phonocardiogram Dataset 1.0.3](https://doi.org/10.13026/tshs-mw03) by Oliveira et al., PhysioNet, under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). The demo contains short excerpts, filtered and level-adjusted. The code is under the MIT license.

- J. Oliveira et al., "The CirCor DigiScope Dataset: From Murmur Detection to Murmur Classification", IEEE Journal of Biomedical and Health Informatics, 2022. [doi:10.1109/JBHI.2021.3137048](https://doi.org/10.1109/JBHI.2021.3137048)
- A. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet", Circulation 101 (23), e215 to e220, 2000.
