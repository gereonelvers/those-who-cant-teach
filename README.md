# Those Who Can't, Teach. Those Who Can, Teach Worse.

**Online test-time adaptation of cross-subject EEG decoders with a frozen teacher**

Gereon Elvers, Tasha Kim, Oiwi Parker Jones (team PNPL)

Joint third place in Track 2 (BCI decoding) of the [EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io),
presented at the NeurIPS 2026 workshop [Foundation Models for the Brain and Body](https://brainbodyfm-workshop.github.io/).
Sealed score 0.860 (balanced accuracy, three classes), confirmed by the organisers' reproducibility audit.

**[Poster (PDF)](poster/poster-a1.pdf)**

![EEG arrives one window at a time; a frozen teacher guesses; the student refits; everything is reset after the session](assets/comic-strip.png)

## The idea

The task: tell three mental commands apart from the EEG of a person the model may never have seen, one 4-second window
at a time, with no labels, in an unknown window order, and with all memory wiped after each session.

- A **base decoder** trained on other people answers every window. On a stranger it is right about 70% of the time and
  stays there.
- A **teacher**, a small network trained once on 402 other people, gives a soft guess for every window. It is never
  adapted. On its own it is no better than the base decoder.
- A **student** starts blank in every session. After each new window, ten small kernel-ridge models are refitted on all
  of this session's windows so far, with the teacher's guesses as stand-in labels. Their output multiplies the base
  decoder's.

The student learns this person's own EEG from the teacher's noisy guesses, and by the end of a session the system is
right 89% of the time.

## Results

![Three charts: accuracy over a session, sixty teacher swaps, and the points lost when a part is removed](assets/results-strip-with-teacher-line.png)

- **Sealed test set:** 0.860, joint third place after the audit.
- **Ten held-out people** (leave-one-person-out, random window order): 70.6% for the static base decoder, 84.1% for
  the full system. All ten people improve.
- **Within a session:** from 71% on the first 12 windows to 89% after window 130.
- **Sixty teacher swaps:** 13 ensemble teachers were more accurate than ours, by up to 3 points, and none of them
  helped the student. Teachers that adapt to the stream made it worse by 1.4 to 1.9 points.

Our reading is that the teacher has to make mistakes the student cannot copy, and that this matters more than its
accuracy. Ten people are too few to prove the cause; the separate teacher itself is worth 2.8 points with a standard
error of 1.8.

## How it works

![The parts of the model and how a window flows through them](assets/model-diagram-with-second-pipeline.png)

The answer for a window is a product of class probabilities: base decoder, student, a small term for the teacher, and a
second, independently built pipeline at weight 0.04. The method in four pages is
[`METHOD_DESCRIPTION.md`](METHOD_DESCRIPTION.md) ([PDF](METHOD_DESCRIPTION.pdf)); the full record with the evidence for
every part is [`docs/track2/METHOD.md`](docs/track2/METHOD.md).

## Run the submitted model

The submitted package (557 MB) and the extracted training windows (210 MB) are in this repository's
[releases](https://github.com/gereonelvers/those-who-cant-teach/releases).

```bash
git clone https://github.com/gereonelvers/those-who-cant-teach.git && cd those-who-cant-teach
mkdir -p artifacts/track2/release && curl -L -o artifacts/track2/release/pnpl-proteus-gated-v34b.zip \
    https://github.com/gereonelvers/those-who-cant-teach/releases/download/track2-v34b/pnpl-proteus-gated-v34b.zip
bash scripts/bootstrap.sh
.venv/bin/python -m track2.reproduce data --data-from-release
.venv/bin/python tools/run_inference.py artifacts/track2/release/pnpl-proteus-gated-v34b.zip --streams 3 --per-stream 20
```

The networks are sized for a GPU: about 150 ms per window on an A100, about 7 s on a 4-thread CPU. The accuracy this
prints is on training data; it shows that the package runs, not how good it is.

## Retrain it

One command retrains every fitted part from public sources and rebuilds the submission:

```bash
docker build -f docker/Dockerfile.track2-audit -t pnpl-track2-audit .
docker run --rm --gpus all --ipc=host -v "$PWD":/work -w /work pnpl-track2-audit \
    bash scripts/reproduce_local.sh --prefix my-run- --stress
```

This takes 12 to 12.5 hours on one 24 GB NVIDIA GPU and needs no cloud account. The original pipeline on
[Modal](https://modal.com) takes about 2 h 45 min and about USD 18. [`AUDIT.md`](AUDIT.md) has both routes in full, what
reproduces bit for bit, and our estimate of the rebuild noise.

## Where things are

| File | What it is |
|---|---|
| [`AUDIT.md`](AUDIT.md) | the guide written for the audit committee: the submission, its exact configuration, how to retrain and evaluate it, rule compliance with code pointers |
| [`METHOD_DESCRIPTION.md`](METHOD_DESCRIPTION.md) | the method in four pages: model, external datasets, pretrained models, compute |
| [`docs/track2/METHOD.md`](docs/track2/METHOD.md) | the full method record |
| [`REHEARSAL_RESULTS.md`](REHEARSAL_RESULTS.md) | our own rehearsals of both retraining routes |
| [`AUDIT_README.md`](AUDIT_README.md) | the file-by-file guide to the repository, and how it was exported from our development repository |
| `track2/proteus_submission.py` | all inference code |
| `track2/reproduce.py` | the training pipeline |

The repository is the export that went to the reproducibility audit, and the documents are written for that reader. It
was named `eeg-challenge-2026-track2-audit` then. The archive the committee received is the release
[`audit-bundle`](https://github.com/gereonelvers/those-who-cant-teach/releases/tag/audit-bundle).

## Data and pretrained models

- **PROTEUS**, the challenge's data (NEMAR nm000290 v1.0.0, CC-BY-4.0): ten people, 14 sessions, 2,655 labelled
  windows. The release `track2-data-windows` is an extraction of it.
- **Eight other public datasets** train the teacher only: PhysioNet MI, Dreyer 2023, Wang 2022, Lee 2019, Shin 2017 A
  and B, Shin 2018 and Scherer 2015 (402 people). They are not in this repository; the pipeline downloads them from
  their publishers.
- **REVE** ([`brain-bzh/reve-base`](https://huggingface.co/brain-bzh/reve-base)) is the frozen encoder of one branch.
  The package contains LoRA adapters and heads trained by us, which are a modified, derivative model of REVE under the
  REVE Responsible Use License v1.0 ([`track2/licenses/`](track2/licenses/)).

Sources, licences and required citations are in [`NOTICE.md`](NOTICE.md).

## Related work

This is a competition entry, not a paper, so it does not cite a source for every design choice. The work we build on
most directly is listed below; the list is not complete.

**Test-time adaptation**

- Liang et al. (2025). [A Comprehensive Survey on Test-Time Adaptation Under Distribution Shifts](https://doi.org/10.1007/s11263-024-02181-w). International Journal of Computer Vision.
- Wang et al. (2021). [Tent: Fully Test-Time Adaptation by Entropy Minimization](https://openreview.net/forum?id=uXl3bZLkr3c). International Conference on Learning Representations.
- Liang et al. (2020). [Do We Really Need to Access the Source Data? Source Hypothesis Transfer for Unsupervised Domain Adaptation](https://proceedings.mlr.press/v119/liang20a.html). 37th International Conference on Machine Learning.
- Iwasawa and Matsuo (2021). [Test-Time Classifier Adjustment Module for Model-Agnostic Domain Generalization](https://proceedings.neurips.cc/paper_files/paper/2021/hash/1415fe9fea0fa1e45dddcff5682239a0-Abstract.html). Advances in Neural Information Processing Systems.
- Wang et al. (2022). [Continual Test-Time Domain Adaptation](https://doi.org/10.1109/CVPR52688.2022.00706). IEEE/CVF Conference on Computer Vision and Pattern Recognition.

**Adaptation and alignment for EEG decoders**

- Shenoy et al. (2006). [Towards adaptive classification for BCI](https://doi.org/10.1088/1741-2560/3/1/r02). Journal of Neural Engineering.
- Vidaurre et al. (2011). [Toward Unsupervised Adaptation of LDA for Brain-Computer Interfaces](https://doi.org/10.1109/tbme.2010.2093133). IEEE Transactions on Biomedical Engineering.
- He and Wu (2020). [Transfer Learning for Brain-Computer Interfaces: A Euclidean Space Data Alignment Approach](https://doi.org/10.1109/tbme.2019.2913914). IEEE Transactions on Biomedical Engineering.
- Zanini et al. (2018). [Transfer Learning: A Riemannian Geometry Framework With Applications to Brain-Computer Interfaces](https://doi.org/10.1109/tbme.2017.2742541). IEEE Transactions on Biomedical Engineering.
- Wimpff et al. (2024). [Calibration-free online test-time adaptation for electroencephalography motor imagery decoding](https://doi.org/10.1109/bci60775.2024.10480468). International Winter Conference on Brain-Computer Interface.
- Li et al. (2024). [T-TIME: Test-Time Information Maximization Ensemble for Plug-and-Play BCIs](https://doi.org/10.1109/tbme.2023.3303289). IEEE Transactions on Biomedical Engineering.

**Pseudo-labels, teachers and students**

- Lee (2013). Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks. ICML 2013 Workshop: Challenges in Representation Learning.
- Arazo et al. (2020). [Pseudo-Labeling and Confirmation Bias in Deep Semi-Supervised Learning](https://doi.org/10.1109/IJCNN48605.2020.9207304). International Joint Conference on Neural Networks.
- Blum and Mitchell (1998). [Combining Labeled and Unlabeled Data with Co-Training](https://doi.org/10.1145/279943.279962). Eleventh Annual Conference on Computational Learning Theory.
- Han et al. (2018). [Co-teaching: Robust Training of Deep Neural Networks with Extremely Noisy Labels](https://proceedings.neurips.cc/paper_files/paper/2018/hash/a19744e268754fb0148b017647355b7b-Abstract.html). Advances in Neural Information Processing Systems.
- Hinton et al. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). arXiv.
- Tarvainen and Valpola (2017). [Mean Teachers Are Better Role Models: Weight-Averaged Consistency Targets Improve Semi-Supervised Deep Learning Results](https://proceedings.neurips.cc/paper_files/paper/2017/hash/68053af2923e00204c3ca7c6a3150cf7-Abstract.html). Advances in Neural Information Processing Systems.
- Xie et al. (2020). [Self-Training With Noisy Student Improves ImageNet Classification](https://doi.org/10.1109/CVPR42600.2020.01070). IEEE/CVF Conference on Computer Vision and Pattern Recognition.
- Cho and Hariharan (2019). [On the Efficacy of Knowledge Distillation](https://doi.org/10.1109/ICCV.2019.00489). IEEE/CVF International Conference on Computer Vision.
- Mirzadeh et al. (2020). [Improved Knowledge Distillation via Teacher Assistant](https://doi.org/10.1609/aaai.v34i04.5963). AAAI Conference on Artificial Intelligence.

**Models, features and software we build on**

- Schirrmeister et al. (2017). [Deep learning with convolutional neural networks for EEG decoding and visualization](https://doi.org/10.1002/hbm.23730). Human Brain Mapping.
- Mane et al. (2021). [FBCNet: A Multi-view Convolutional Neural Network for Brain-Computer Interface](https://arxiv.org/abs/2104.01233). arXiv.
- Zhang et al. (2021). [EEG-inception: an accurate and robust end-to-end neural network for EEG-based motor imagery classification](https://doi.org/10.1088/1741-2552/abed81). Journal of Neural Engineering.
- El Ouahidi et al. (2025). [REVE: A Foundation Model for EEG - Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects](https://doi.org/10.52202/085713-0760). Advances in Neural Information Processing Systems.
- Hu et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://openreview.net/forum?id=nZeVKeeFYf9). International Conference on Learning Representations.
- Barachant et al. (2012). [Multiclass Brain-Computer Interface Classification by Riemannian Geometry](https://doi.org/10.1109/tbme.2011.2172210). IEEE Transactions on Biomedical Engineering.
- Congedo et al. (2017). [Riemannian geometry for EEG-based brain-computer interfaces; a primer and a review](https://doi.org/10.1080/2326263x.2017.1297192). Brain-Computer Interfaces.
- Krell and Kim (2017). [Rotational data augmentation for electroencephalographic data](https://doi.org/10.1109/embc.2017.8036864). Annual International Conference of the IEEE Engineering in Medicine and Biology Society.
- Aristimunha et al. (2025). [Braindecode: toolbox for decoding raw electrophysiological brain data with deep learning models](https://doi.org/10.5281/zenodo.17699192). Zenodo.
- Jayaram and Barachant (2018). [MOABB: trustworthy algorithm benchmarking for BCIs](https://doi.org/10.1088/1741-2552/aadea0). Journal of Neural Engineering.

**Data**

- Dreyer et al. (2026). [PROTEUS BCI Bordeaux - EEG/EMG Foundation Challenge 2026, Track 02](https://doi.org/10.82901/nemar.nm000290). NEMAR, data set.
- Schalk et al. (2004). [BCI2000: A General-Purpose Brain-Computer Interface (BCI) System](https://doi.org/10.1109/tbme.2004.827072). IEEE Transactions on Biomedical Engineering.
- Dreyer et al. (2023). [A large EEG database with users' profile information for motor imagery brain-computer interface research](https://doi.org/10.1038/s41597-023-02445-z). Scientific Data.
- Wang et al. (2022). [A test-retest resting, and cognitive state EEG dataset during multiple subject-driven states](https://doi.org/10.1038/s41597-022-01607-9). Scientific Data.
- Lee et al. (2019). [EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy](https://doi.org/10.1093/gigascience/giz002). GigaScience.
- Shin et al. (2017). [Open Access Dataset for EEG+NIRS Single-Trial Classification](https://doi.org/10.1109/tnsre.2016.2628057). IEEE Transactions on Neural Systems and Rehabilitation Engineering.
- Shin et al. (2018). [Simultaneous acquisition of EEG and NIRS during cognitive tasks for an open access dataset](https://doi.org/10.1038/sdata.2018.3). Scientific Data.
- Scherer et al. (2015). [Individually Adapted Imagery Improves Brain-Computer Interface Performance in End-Users with Disability](https://doi.org/10.1371/journal.pone.0123727). PLOS ONE.

## Licence

- **Code and documents:** MIT ([`LICENSE`](LICENSE)).
- **Our trained weights:** CC BY-NC 4.0. The REVE-derived parts are under the REVE Responsible Use License v1.0
  ([`LICENSE-WEIGHTS.md`](LICENSE-WEIGHTS.md)).
- **PROTEUS windows:** CC-BY-4.0, by the PROTEUS authors ([`NOTICE.md`](NOTICE.md)).

## Citation

```bibtex
@misc{elvers2026teach,
  title  = {Those Who Can't, Teach. Those Who Can, Teach Worse: Online Test-Time Adaptation of Cross-Subject EEG Decoders with a Frozen Teacher},
  author = {Elvers, Gereon and Kim, Tasha and Parker Jones, Oiwi},
  year   = {2026},
  note   = {Poster, EEG/EMG Foundation Challenge 2026, NeurIPS workshop Foundation Models for the Brain and Body},
  url    = {https://github.com/gereonelvers/those-who-cant-teach}
}
```

## Acknowledgements

We thank the organisers of the EEG/EMG Foundation Challenge 2026 and the authors of PROTEUS, REVE and the public
datasets listed above. Gereon Elvers is supported by the Encode: AI for Science Fellowship.
