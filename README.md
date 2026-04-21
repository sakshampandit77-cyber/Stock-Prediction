# 📈 Deep Evolution Strategy Stock Trader

An AI-powered stock market trading agent that uses a **Deep Evolution Strategy** algorithm to optimize a neural network for automated buying and selling.

Unlike traditional Reinforcement Learning techniques (like Deep Q-Learning), Evolution Strategies do not require backpropagation. Instead, they simulate a population of neural networks, evaluating their trading performance, and "breeding" the most profitable networks to incrementally optimize trading strategies.

## ✨ Features
* **Custom Neural Network architecture** built entirely from scratch with `numpy` (No PyTorch/TensorFlow).
* **Deep Evolution Strategy Optimizer** handling weight mutation and reward-based learning.
* **Train / Test Split evaluation** demonstrating the agent's generalizability on unseen data.
* **Data Visualization** plotting buy and sell zones using `matplotlib`.
* **CLI Interface** leveraging `argparse` for dynamic ticker selection, date ranges, and hyperparameters.
* Real-time automated data fetching using Yahoo Finance (`yfinance`).

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sakshampandit77-cyber/Stock-Prediction.git
   cd Stock-Prediction
   ```

2. **Install dependencies:**
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

You can launch the training agent from the command line. By default, it will train on 2 years of Apple (`AAPL`) stock data.

```bash
python main-Swifter.py
```

After the bot finishes training, it will output an evaluation chart showing every trade made!

**Advanced Usage:**
You can override default parameters to train on your favorite stock:
```bash
python main-Swifter.py --symbol MSFT --period 1y --epochs 100 --initial 50000
```

### Command Line Arguments:
* `--symbol`: Stock ticker symbol (Default: AAPL).
* `--period`: Historical data period (e.g., 1y, 6mo, 5y) (Default: 2y).
* `--epochs`: Number of training iterations (Default: 50).
* `--initial`: Initial starting cash in USD (Default: 10000).
* `--skip`: Number of days to skip between steps to speed up window evaluation (Default: 1).
* `--weights`: File path to save/load weights (Default: saved_weights.npy).

## 🧠 How It Works
1. **State Observation:** The agent receives a state defined by a sliding window of localized price differences.
2. **Action Selection:** The neural network outputs one of three decisions: `[Buy, Sell, Hold]`.
3. **Reward:** The reward function evaluates the percentage growth of the portfolio based on the initial starting money.
4. **Population Evolution:** The Evolution Strategy slightly perturbs the neural network's weights across $N$ population variants. The shift vector leans towards the variants that produced the highest portfolio rewards.

## 📊 Trading Performance Results
Here is an evaluation of the bot trading stock on unseen data. The Green triangles indicate where the AI bought, and Red indicates where the AI sold based on its learned strategy:

![Trading Results](MSFT_trading_results.png)
