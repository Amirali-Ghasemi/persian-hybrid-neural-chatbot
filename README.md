# Persian Hybrid Neural Chatbot

A small Persian question-answering chatbot built as a hands-on Deep Learning project. The goal of this repository is to implement and study a sequence-to-sequence architecture that combines a **Bidirectional LSTM encoder**, **Bahdanau additive attention**, and a **GRU decoder**.

> **Project status:** Educational prototype — not a production-ready conversational system.
>
> This repository documents a learning and experimentation process. The model can generate text, but its evaluation results show a substantial generalization gap and limited response quality. These limitations are reported intentionally rather than hidden.

## Project Overview

The chatbot accepts a Persian question and generates an answer token by token. It was implemented with TensorFlow/Keras and uses Hazm for Persian text normalization and tokenization.

The term **Hybrid** in this project refers to combining different recurrent components inside one neural sequence-to-sequence model:

- Bidirectional LSTM for encoding the input question.
- Bahdanau attention for computing a context vector at each decoding step.
- GRUCell for autoregressive answer generation.

This project does **not** combine retrieval-based search with neural generation, and it is not an LLM. It is a compact, from-scratch educational Seq2Seq implementation trained on a small custom corpus.

## Architecture

```text
                    Persian Question
                           |
                    Hazm Normalization
                           |
                       Tokenization
                           |
                    Integer Encoding
                           |
                    Shared Embedding
                           |
              Bidirectional LSTM Encoder
                 /                 \
        Forward hidden state   Backward hidden state
                 \                 /
                    Concatenation
                           |
                      State Bridge
                           |
                  Initial GRU hidden state
                           |
        +--------------------------------------+
        |          Bahdanau Attention          |
        |                                      |
        | Previous GRU state + Encoder outputs |
        |                  |                   |
        |          Attention weights           |
        |                  |                   |
        |             Context vector           |
        +------------------+-------------------+
                           |
             Previous token embedding + context
                           |
                        GRUCell
                           |
                   Dense vocabulary layer
                           |
                    Next-token logits
                           |
                  Autoregressive decoding
                           |
                    Generated answer
```

### Main components

| Component | Role |
|---|---|
| Shared Embedding | Maps question and answer token IDs into trainable dense vectors. |
| Bidirectional LSTM Encoder | Reads the question in forward and backward directions and returns sequence outputs and final states. |
| State Bridge | Concatenates the two final encoder hidden states and projects them to the GRU decoder hidden size. |
| Bahdanau Attention | Computes additive attention scores over encoder outputs and forms a context vector at each decoder step. Encoder padding positions are masked. |
| GRUCell Decoder | Generates one token at a time using the previous token, previous decoder state, and attention context. |
| Dense Output Layer | Produces vocabulary logits for the next-token prediction. |

Training uses **teacher forcing**: the decoder receives the ground-truth previous token. In inference, the decoder receives its own previous prediction and uses greedy decoding until EOS or the maximum decoding length.

## Dataset

The corpus is a small custom Persian educational dataset covering Artificial Intelligence, Machine Learning, Deep Learning, neural networks, NLP, RNN, LSTM, GRU, Encoder–Decoder, attention, and related training concepts.

| Property | Value |
|---|---:|
| Question-answer pairs | 145 |
| Intent groups | 48 |
| Unique questions | 145 |
| Unique answers | 96 |
| Vocabulary size (including special tokens) | 847 |
| Maximum encoder sequence length | 16 tokens |
| Maximum decoder sequence length | 48 steps |

Each record is represented by an intent label, a user question, and a chatbot answer. Intent labels are used for dataset organization and analysis; they are **not** fed to the neural model.

### Dataset split

The data is split by holding out one question from selected intent groups for validation and one question from a different set of selected groups for testing. Every intent remains represented in the training set. This evaluates whether the model can respond to held-out phrasings of concepts that are represented during training; it does not test generalization to completely unseen intents.

| Split | Samples |
|---|---:|
| Train | 113 |
| Validation | 16 |
| Test | 16 |
| **Total** | **145** |

The vocabulary is built from training questions and answers only. The measured OOV rates were 7.62% on validation and 7.57% on test.

### Preprocessing

The text pipeline uses **Hazm**:

1. Persian text normalization.
2. Word tokenization.
3. Building a shared vocabulary from training questions and answers.
4. Converting tokens to integer IDs.
5. Adding special tokens and padding sequences.

Special tokens:

| Token | Purpose |
|---|---|
| `<pad>` | Padding; ID 0 |
| `<unk>` | Out-of-vocabulary token; ID 1 |
| `<sos>` | Start of decoder sequence; ID 2 |
| `<eos>` | End of sequence; ID 3 |

Padding positions are excluded from the sequence loss and from encoder attention scores.

## Baseline Model Configuration

The baseline model is the original, non-regularized architecture used for the final demo.

| Hyperparameter | Value |
|---|---:|
| Embedding dimension | 128 |
| LSTM units per direction | 128 |
| BiLSTM output dimension | 256 |
| GRU decoder units | 128 |
| Vocabulary size | 847 |
| Trainable parameters | 977,231 |
| Batch size | 16 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Training objective | Masked sparse categorical cross-entropy from logits |
| Decoding | Greedy autoregressive decoding |

Training also uses validation-based early stopping and learning-rate reduction on plateau. The best checkpoint according to validation loss is restored for evaluation and inference.

## Evaluation Results

The following are the observed results from the final baseline evaluation run:

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| Mean token loss | 2.4001 | 5.1071 | 5.6056 |
| Perplexity | 11.0237 | 165.1883 | 271.9397 |
| Token accuracy | 53.22% | 22.63% | 18.67% |

On the 16 held-out test questions:

- Average token-overlap F1: **0.1713**.
- Exact-match answers: **0**.
- Empty generated answers: **0**.
- Repeated generated answers: **0** in the reported run.

The results show a substantial gap between training and held-out performance. The baseline overfits the small training set and does not yet generate consistently coherent or reliable answers. The test set is also small, so these metrics should be interpreted as an educational diagnostic rather than a robust benchmark.

### Experiments and model selection

Two smaller regularized variants were also tested. They reduced the model size, but in these runs they did not improve generation: their predictions collapsed into highly repetitive output and test token-overlap F1 fell to 0.0000 (Improved v1) and 0.0165 (Improved v2). For that reason, the original non-regularized baseline was retained for the final demo. This is an experiment-specific result, not a claim that dropout or L2 regularization are generally ineffective.

| Experiment | Parameters | Regularization | Observed test result | Decision |
|---|---:|---|---|---|
| Baseline | 977,231 | None | Token-overlap F1: 0.1713; test token accuracy: 18.67% | Kept for demo |
| Improved v1 | 353,871 | Dropout 0.25, L2 1e-5 | Token-overlap F1: 0.0000; repeated-output collapse | Rejected |
| Improved v2 | 353,871 | Dropout 0.05, L2 1e-6 | Token-overlap F1: 0.0165; highly repetitive output | Rejected |

The model-selection decision is based on the observed results on this small experiment. The baseline is still weak; it was selected because it performed better than the two regularized variants, not because it reached production-quality generation.

### Training history

![Baseline training and validation curves](assets/baseline-training-history.png)

The training loss continues to decrease while validation loss plateaus, and training token accuracy rises much faster than validation token accuracy. This is consistent with overfitting.

### Attention visualization

![Example Bahdanau attention heatmap](assets/attention-weights.png)

This heatmap is a debugging and inspection visualization for one generated example. Attention weights are not, by themselves, proof that the model has learned a faithful semantic alignment.

### Streamlit demo

![Local Streamlit application screenshot](assets/streamlit-demo.png)

The screenshot demonstrates the local interface. The generated text shown in the example also illustrates the model's current quality limitations; it should not be interpreted as a successful quality benchmark.

## Run Locally

The project was developed on Windows with Python 3.13.7, TensorFlow 2.21.0, and Hazm 0.12.1.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd persian-hybrid-neural-chatbot
```

### 2. Create and activate a virtual environment

On Windows Command Prompt:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

On PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Make sure `requirements.txt` includes the project's runtime dependencies, including TensorFlow, Hazm, NumPy, and Streamlit.

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The app loads the baseline model artifacts from the `artifacts/` directory. It does not train the model when the app starts.

## Repository Structure

```text
persian-hybrid-neural-chatbot/
│
├── data/
│   └── corpus.py
│
├── notebooks/
│   └── 01_hybrid_neural_chatbot.ipynb
│
├── artifacts/
│   ├── best_model.weights.h5
│   ├── config.json
│   └── vocabulary.json
│
├── outputs/
│   ├── training_history.png
│   ├── attention_weights.png
│   ├── baseline_evaluation.csv
│   └── baseline_test_generations.csv
│
├── assets/
│   ├── baseline-training-history.png
│   ├── attention-weights.png
│   └── streamlit-demo.png
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Limitations

- The corpus contains only 145 question-answer pairs, which is far too small for robust open-ended conversational generation.
- The model is trained from scratch and does not use pretrained language-model weights or pretrained embeddings.
- The vocabulary is limited to the training corpus; unseen words are mapped to `<unk>`.
- Greedy decoding can produce repetitive, generic, or grammatically incorrect text.
- The app displays conversation history, but each new question is encoded independently; previous turns are not passed as context to the model.
- Evaluation uses only 16 test examples. Token accuracy and token-overlap F1 do not fully measure semantic correctness or answer usefulness.
- This is an educational prototype and should not be used as a factual, medical, financial, or production assistant.

## What I Learned

This project was an opportunity to move from studying individual Deep Learning concepts to implementing and connecting them in one complete NLP pipeline. The work included:

- Building a Persian text preprocessing pipeline with Hazm.
- Preparing encoder inputs, decoder inputs, targets, padding masks, and teacher-forcing sequences.
- Implementing a Bidirectional LSTM encoder and a GRUCell decoder.
- Connecting LSTM encoder states to a GRU decoder through a state bridge.
- Implementing Bahdanau additive attention from scratch.
- Writing masked loss and token-level evaluation code.
- Debugging tensor-shape and recurrent-cell batch issues.
- Comparing regularization experiments and analyzing overfitting.
- Building a small Streamlit interface for inference.

The main lesson was that a working architecture does not automatically produce a useful model: dataset size, diversity, split design, optimization, and evaluation all matter.

## Next Step

The next planned project is a Transformer-based chatbot. Using a related task and evaluation setup will make it possible to study the differences between recurrent sequence-to-sequence models with additive attention and Transformer architectures based on self-attention.

## License

See the [`LICENSE`](LICENSE) file.
