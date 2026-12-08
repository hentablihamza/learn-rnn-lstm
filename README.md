# RNNs and LSTMs, explained with code

Six notebooks that I wrote to teach recurrent networks to students who already know what a dense layer is. The first four build everything by hand in NumPy, so you can print every number and check every gradient. The last two move to Keras and finish with a small text generator.

Everything uses small data and runs on a laptop CPU. The notebooks are saved with their outputs, so you can read them on GitHub without running anything.

## Notebooks

| # | Notebook | What it covers |
|---|----------|----------------|
| 00 | `00_why_sequences_need_memory.ipynb` | Why order matters, why weights are shared across time, and a hidden state as memory (leaky accumulator, one-unit latch) |
| 01 | `01_vanilla_rnn_from_scratch.ipynb` | The recurrence in NumPy, backpropagation through time by hand, a numerical gradient check, a small training run |
| 02 | `02_vanishing_exploding_gradients.ipynb` | Measuring how the gradient shrinks or grows with distance, gradient clipping, a task the plain RNN fails to learn |
| 03 | `03_lstm_from_scratch.ipynb` | The LSTM cell and its backward pass in NumPy, why the cell state helps, GRU as the lighter variant |
| 04 | `04_rnn_lstm_gru_in_keras.ipynb` | `SimpleRNN`, `LSTM` and `GRU` in Keras on a memory task and on IMDB, and a check that Keras matches the NumPy version |
| 05 | `05_capstone_char_text_generator.ipynb` | A character-level LSTM that writes text, trained on an excerpt of *Alice's Adventures in Wonderland* |

Best read in order, since each notebook leans on the one before it.

## Running

Locally:

```
pip install -r requirements.txt
jupyter notebook
```

On Colab, upload the notebooks (and the `data` folder for notebook 05) and uncomment the `%pip install` line at the top of a notebook if something is missing. Colab already has TensorFlow, NumPy and Matplotlib.

Notebooks 00 to 03 only need NumPy and Matplotlib. Notebook 04 downloads the IMDB data through Keras the first time (about 17 MB). Notebook 05 reads `data/alice_excerpt.txt`, which is in the repo.

Rough run times on an 8-core CPU without a GPU: notebooks 00 to 03 take a few seconds each, notebook 04 about 1 minute and notebook 05 about 3 minutes.

I last ran them with Python 3.12, TensorFlow 2.22 and Keras 3.

## Data

* IMDB reviews, through `keras.datasets.imdb`.
* *Alice's Adventures in Wonderland* by Lewis Carroll, first part of the Project Gutenberg edition (ebook 11). It is in the public domain.
* The toy sequences in notebooks 00 to 04 are generated on the fly.

## Layout

```
.
├── 00_why_sequences_need_memory.ipynb
├── 01_vanilla_rnn_from_scratch.ipynb
├── 02_vanishing_exploding_gradients.ipynb
├── 03_lstm_from_scratch.ipynb
├── 04_rnn_lstm_gru_in_keras.ipynb
├── 05_capstone_char_text_generator.ipynb
├── data/
│   └── alice_excerpt.txt
├── requirements.txt
└── README.md
```
