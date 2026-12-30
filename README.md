# Automated Characterization of Voltage Sags and Swells for Intelligent Power Quality Monitoring Using LSTM

A deep learning system that classifies power quality disturbances (voltage sags, swells, harmonics, transients, and normal operation) directly from raw voltage waveforms, paired with a desktop GUI for interactive classification and simulated real-time monitoring.

## Background and Motivation

Voltage sags, swells, harmonic distortion, and transients are the disturbances most responsible for sensitive equipment tripping, industrial process interruptions, and general power quality complaints on a distribution network. Classifying a disturbance correctly, and quickly, is the first step toward diagnosing its cause and deciding what to do about it, but manually inspecting waveforms does not scale to the volume of data a modern monitoring system collects.

This project trains a recurrent neural network to classify a disturbance directly from its raw waveform shape, without hand-engineered features, and wraps the trained model in a desktop application so the classifier can be used interactively: upload a waveform, type one in numerically, draw one by hand, or watch a simulated live feed get classified in real time.

## System Overview

The project has three parts:

1. **A labeled waveform dataset.** 15,000 synthetic single-cycle waveforms (128 samples each) spanning five balanced classes: Normal, Sag, Swell, Transient, and Harmonic.
2. **Model training and benchmarking.** A two-layer LSTM (the primary model) is trained to classify a waveform directly from its 128 raw sample values, and is benchmarked against a Random Forest and a feedforward neural network trained on the same data.
3. **An interactive desktop application.** A Tkinter GUI loads the trained models and offers four ways to get a waveform classified: CSV upload, manual numerical entry, freehand drawing, and a simulated real-time monitor.

## Dataset

The training dataset (`PowerQualityDataset_Synthetic_5Class_IEEE.csv`) contains 15,000 waveforms, 3,000 per class, each represented as 128 amplitude samples spanning roughly one AC cycle. The five classes are balanced exactly 20% each.

![Class distribution](figures/Figure_4.1_Class_Distribution.png)

![Representative waveforms for each class](figures/Figure_4.2_Sample_Waveforms.png)

![Mean waveform shape per class with standard deviation bands](figures/Figure_4.3_Mean_Waveforms_Std_Bands.png)

Waveform amplitudes are normalized to [0, 1] before training. RMS value and inter-sample correlation both differ meaningfully across classes, which is consistent with sags and swells being visible mainly as an amplitude-level shift, and harmonics and transients being visible mainly as a shape distortion.

![RMS value distribution by class](figures/Figure_4.4_RMS_Analysis.png)

![Correlation heatmap of waveform samples](figures/Figure_4.5_Correlation_Heatmap.png)

## Model and Training

The primary classifier is a two-layer LSTM:

- Bidirectional LSTM, 64 units, returning sequences, with L2 regularization
- Batch normalization and 30% dropout
- LSTM, 32 units
- Batch normalization and 30% dropout
- Dense layer, 32 units, ReLU, L2 regularization, with 20% dropout
- Dense layer, 16 units, ReLU
- Output layer, 5 units, softmax

The waveform is treated as a 128-step sequence with a single feature per step. Training used the Adam optimizer (learning rate 0.001), categorical cross-entropy loss, class-balanced sample weighting, and a 70/15/15 stratified train/validation/test split. Early stopping (patience 15 epochs on validation loss) and a learning rate reduction on plateau were used; training stopped after 44 epochs once validation performance stopped improving.

For comparison, a Random Forest (100 trees) and a feedforward neural network (two hidden layers, 64 and 32 units) were trained on the same normalized waveforms, without treating them as a sequence.

![Training and validation loss and accuracy curves](figures/Figure_4.6_Training_Curves.png)

![Learning rate schedule during training](figures/Figure_4.6_Learning_Rate.png)

## Results

On the held-out test set (2,250 waveforms, 450 per class):

| Model | Accuracy | F1 score (weighted) |
|---|---|---|
| LSTM | 88.0% | 0.724 |
| Random Forest | 96.0% | 0.960 |
| Feedforward neural network | 90.8% | 0.904 |

The result worth being direct about: despite being the project's primary model, the LSTM is outperformed by both simpler baselines on this dataset, and its weighted F1 score (0.724) lags well behind its accuracy (88.0%), which is a sign of uneven performance across classes rather than a healthy model.

![Model comparison: LSTM vs Random Forest vs feedforward neural network](figures/Figure_4.12_Model_Comparison.png)

### Per-Class Performance

| Class | Precision | Recall | F1 score |
|---|---|---|---|
| Sag | 1.00 | 1.00 | 1.00 |
| Swell | 1.00 | 0.97 | 0.98 |
| Harmonic | 0.96 | 0.88 | 0.92 |
| Normal | 0.65 | 0.97 | 0.78 |
| Transient | high | 0.58 | 0.72 |

![Per-class precision, recall, and F1 score, with test set support](figures/Figure_4.8_PerClass_Metrics.png)

![ROC curves for each class, one-vs-rest](figures/Figure_4.9_ROC_Curves.png)

The LSTM classifies sags and swells essentially perfectly, since both show up as a sustained, easily separable amplitude shift. Its weak point is the Transient class: only 58% of true transients are correctly recognized as transients, and the error analysis shows why. Of all the LSTM's misclassifications on the test set, 69.3% are transients being labeled Normal, and a further 20.4% are harmonics being labeled Normal. A genuine transient is a brief, localized spike riding on an otherwise normal-looking cycle, so a model can achieve a low training loss by learning to default to "Normal" whenever a waveform looks mostly unremarkable, at the cost of missing the short-duration event that actually defines the transient class. This also explains the Normal class's unusual precision/recall split (65% precision despite 97% recall): the model over-predicts Normal, so many non-Normal waveforms (mostly transients and some harmonics) get swept into it.

![Confusion matrix, absolute counts and normalized](figures/Figure_4.7_Confusion_Matrix.png)

![Most frequent misclassifications and error distribution by true class](figures/Figure_4.11_Error_Analysis.png)

The Random Forest's considerably stronger F1 score suggests the five classes are, in fact, well separated by simpler statistical descriptors of the waveform (the Random Forest operates on the raw sample vector, not a learned temporal representation), and that the LSTM's weaker result reflects an optimization or architecture limitation on this dataset rather than a harder underlying problem. This is a genuinely useful finding for anyone building on this work: it points at loss weighting, sequence representation, or training length as the next things to investigate, rather than treating the LSTM's number as a ceiling.

## Interactive Application

The included desktop application (`app.py`, built with Tkinter) loads both the LSTM and Random Forest models and offers four ways to classify a waveform:

- **CSV upload:** load a file of waveforms, step through them, and classify one at a time or in a batch
- **Numerical entry:** type or paste 128 sample values directly, with quick-load templates for common waveform shapes
- **Freehand drawing:** draw a waveform shape on a canvas with the mouse and classify it immediately
- **Simulated real-time monitor:** a continuously updating simulated feed that classifies each new waveform as it arrives, intended to demonstrate how the model would behave wired into a live monitoring stream

Each classification shows the predicted class, a confidence score, and the full probability distribution across all five classes, and a results tab keeps a running history with summary statistics and CSV export.

![Sample classifications with prediction confidence for each class](figures/Figure_4.10_Sample_Predictions.png)

## Impact

A waveform-level classifier like this is a building block for automated power quality monitoring: instead of an engineer reviewing disturbance recordings by hand, a system like this can triage incoming events and flag which ones need attention. The honest benchmarking result here, that a Random Forest trained on the same data comfortably outperforms the LSTM, is itself a useful piece of engineering evidence: it argues against assuming a more complex sequence model is automatically the right choice for single-cycle, fixed-length power quality waveforms, and in favor of benchmarking simpler models before committing to a deep learning pipeline for this kind of classification task.

## Limitations and Future Work

- All training data is synthetic. Real-world voltage disturbances carry noise, varying magnitudes and durations, and overlapping disturbance types that this dataset does not capture, so performance on field-recorded waveforms is untested.
- The LSTM's weak recall on the Transient class is the clear priority for improvement: options worth trying include a higher sampling resolution for short events, a loss function that weights rare short-duration patterns more heavily, or a hybrid architecture that gives a convolutional feature extractor a chance to catch sharp, localized spikes before the sequence model smooths over them.
- The benchmark only compares three model families on one dataset split; a more rigorous comparison would include cross-validation and testing on an independently sourced disturbance dataset.
- The real-time monitor in the desktop app simulates a live feed rather than ingesting measurements from an actual meter or data acquisition device; connecting it to a real streaming source is a natural next step.

## Tech Stack

- **Machine learning:** TensorFlow/Keras (LSTM), scikit-learn (Random Forest, MLPClassifier, preprocessing and metrics)
- **Desktop application:** Tkinter, Matplotlib (embedded plotting via `FigureCanvasTkAgg`)
- **Data handling:** pandas, NumPy, joblib

## Getting Started

```
pip install tensorflow scikit-learn pandas numpy matplotlib joblib
python app.py
```

The app loads `best_lstm_model.keras`, `random_forest_model.pkl`, `label_encoder_pq.pkl`, and `normalization_params_pq.pkl` from the same directory at startup.

To retrain or re-run the analysis, open `MODEL_TRAINING.ipynb`; it reads `PowerQualityDataset_Synthetic_5Class_IEEE.csv` and regenerates the trained models, metrics, and all result figures.

## Repository Contents

- `app.py`: the Tkinter desktop classification application
- `MODEL_TRAINING.ipynb`: dataset exploration, LSTM training, evaluation, and benchmarking against Random Forest and a feedforward network
- `best_lstm_model.keras`, `random_forest_model.pkl`, `label_encoder_pq.pkl`, `normalization_params_pq.pkl`: trained models and preprocessing artifacts loaded by the app
- `PowerQualityDataset_Synthetic_5Class_IEEE.csv`: the 15,000-waveform training dataset
- `lstm_metrics.csv`, `benchmark_results.csv`, `training_history.csv`: saved evaluation and training metrics
- `figures/`: all result figures referenced in this README
