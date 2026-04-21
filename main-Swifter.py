import os
import argparse
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple

sns.set_theme(style="darkgrid")

class Deep_Evolution_Strategy:
    """
    Deep Evolution Strategy optimizer.
    Mutates weights and applies rewards to train the neural network model.
    """
    def __init__(self, weights: List[np.ndarray], reward_function, population_size: int, sigma: float, learning_rate: float):
        self.weights = weights
        self.reward_function = reward_function
        self.population_size = population_size
        self.sigma = sigma
        self.learning_rate = learning_rate

    def _get_weight_from_population(self, weights: List[np.ndarray], population: List[np.ndarray]) -> List[np.ndarray]:
        return [w + self.sigma * p for w, p in zip(weights, population)]

    def train(self, epoch: int = 100, print_every: int = 10):
        """Trains the model for a given number of epochs."""
        for i in range(epoch):
            population = [[np.random.randn(*w.shape) for w in self.weights] for _ in range(self.population_size)]
            rewards = np.array([self.reward_function(self._get_weight_from_population(self.weights, p)) for p in population])
            rewards = (rewards - np.mean(rewards)) / (np.std(rewards) + 1e-7)
            for index, w in enumerate(self.weights):
                A = np.array([p[index] for p in population])
                self.weights[index] += self.learning_rate / (self.population_size * self.sigma) * np.dot(A.T, rewards).T
            if (i + 1) % print_every == 0:
                print(f'Epoch {i+1}/{epoch} - Expected Return: {self.reward_function(self.weights):.2f}%')

class Model:
    """
    A simple Multilayer Perceptron Neural Network built with NumPy.
    """
    def __init__(self, input_size: int, layer_size: int, output_size: int):
        self.weights = [
            np.random.randn(input_size, layer_size),
            np.random.randn(layer_size, output_size),
            np.random.randn(1, layer_size),
        ]

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Returns the predictions given the inputs."""
        feed = np.dot(inputs, self.weights[0]) + self.weights[-1]
        return np.dot(feed, self.weights[1])

class Agent:
    """
    The Trading Agent that interacts with the market.
    """
    POPULATION_SIZE = 15
    SIGMA = 0.1
    LEARNING_RATE = 0.03

    def __init__(self, model: Model, window_size: int, trend: List[float], skip: int, initial_money: float):
        self.model = model
        self.window_size = window_size
        self.trend = trend
        self.skip = skip
        self.initial_money = initial_money
        self.es = Deep_Evolution_Strategy(
            self.model.weights, self.get_reward, self.POPULATION_SIZE, self.SIGMA, self.LEARNING_RATE
        )

    def act(self, sequence: np.ndarray) -> int:
        """Returns the best action based on the state sequence (0: Hold, 1: Buy, 2: Sell)."""
        return int(np.argmax(self.model.predict(np.array(sequence))[0]))

    def get_state(self, t: int) -> np.ndarray:
        """Returns the price differences for the given window size."""
        d = t - self.window_size
        block = self.trend[d:t + 1] if d >= 0 else [self.trend[0]] * (-d) + self.trend[0:t + 1]
        block = np.array(block, dtype=np.float64).flatten()
        return np.array([block[i + 1] - block[i] for i in range(len(block) - 1)])

    def get_reward(self, weights: List[np.ndarray]) -> float:
        """Runs a simulation over the data to determine the portfolio ROI."""
        starting_money = self.initial_money
        self.model.weights = weights
        state = self.get_state(0)
        inventory = []

        for t in range(0, len(self.trend) - 1, self.skip):
            action = self.act(state)
            next_state = self.get_state(t + 1)

            if action == 1 and starting_money >= self.trend[t]:  # Buy
                inventory.append(self.trend[t])
                starting_money -= self.trend[t]
            elif action == 2 and len(inventory) > 0:  # Sell
                bought_price = inventory.pop(0)
                starting_money += self.trend[t]

            state = next_state

        return ((starting_money - self.initial_money) / self.initial_money) * 100

    def fit(self, iterations: int, checkpoint: int):
        """Initiates the training loop."""
        self.es.train(iterations, print_every=checkpoint)

    def evaluate(self, evaluate_trend: List[float] = None) -> Tuple[List[int], List[int], float]:
        """Evaluates the model on data, acts out the trades, and returns the buy/sell points."""
        trend = evaluate_trend if evaluate_trend else self.trend
        starting_money = self.initial_money
        
        # Reset state logic locally for evaluation
        def local_get_state(t):
            d = t - self.window_size
            block = trend[d:t + 1] if d >= 0 else [trend[0]] * (-d) + trend[0:t + 1]
            block = np.array(block, dtype=np.float64).flatten()
            return np.array([block[i + 1] - block[i] for i in range(len(block) - 1)])

        state = local_get_state(0)
        inventory = []
        states_buy = []
        states_sell = []
        
        print("\n📈 Starting Trading Simulation...")
        for t in range(0, len(trend) - 1, self.skip):
            action = self.act(state)
            next_state = local_get_state(t + 1)
            
            if action == 1 and starting_money >= trend[t]:
                inventory.append(trend[t])
                starting_money -= trend[t]
                states_buy.append(t)
                print(f"Day {t:03d} | BUY:  ${trend[t]:.2f} | Cash left: ${starting_money:.2f}")
                
            elif action == 2 and len(inventory) > 0:
                bought_price = inventory.pop(0)
                starting_money += trend[t]
                states_sell.append(t)
                profit = trend[t] - bought_price
                print(f"Day {t:03d} | SELL: ${trend[t]:.2f} | Profit: ${profit:.2f} | Cash: ${starting_money:.2f}")
                
            state = next_state

        # Calculate final portfolio value (Cash + Current Value of held stocks)
        portfolio_value = starting_money + (len(inventory) * trend[-1])
        roi = ((portfolio_value - self.initial_money) / self.initial_money) * 100
        print(f"💵 Simulation complete. Remaining Stocks: {len(inventory)}")
        print(f"🏆 Final Portfolio Value: ${portfolio_value:.2f} (ROI: {roi:.2f}%)")
        
        return states_buy, states_sell, roi

def plot_behavior(trend: List[float], states_buy: List[int], states_sell: List[int], symbol: str, split_index: int):
    """Visualizes the agent's buys and sells over the stock trend."""
    plt.figure(figsize=(14, 6))
    plt.plot(trend, label=f'{symbol} Daily Close', color='#333333', linewidth=1.5, alpha=0.7)
    
    # Indicate where the testing data starts
    plt.axvline(x=split_index, color='blue', linestyle='--', label='Train/Test Split boundary')
    
    # Buys in Green, Sells in Red
    plt.plot(states_buy, [trend[i] for i in states_buy], '^', markersize=8, color='#00CC00', label='Buy Signal')
    plt.plot(states_sell, [trend[i] for i in states_sell], 'v', markersize=8, color='#CC0000', label='Sell Signal')
    
    plt.title(f'{symbol} Trading Bot Performance via Deep Evolution Strategy', fontsize=14, fontweight='bold')
    plt.xlabel('Trading Days (Since Period Start)', fontsize=12)
    plt.ylabel('Asset Price (USD)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    
    # Save the graph
    output_filename = f"{symbol}_trading_results.png"
    plt.savefig(output_filename, dpi=300)
    plt.close()
    print(f"\n🖼️ Saved trading scatterplot to '{output_filename}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='AI Stock Market Trading Agent')
    parser.add_argument('--symbol', type=str, default="AAPL", help='Stock Symbol (Default: AAPL)')
    parser.add_argument('--period', type=str, default="2y", help='Data period (e.g., 1y, 2y, 5y)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of ES training epochs')
    parser.add_argument('--initial', type=float, default=10000, help='Initial Available Cash (USD)')
    parser.add_argument('--skip', type=int, default=1, help='Skip days for state evaluation')
    parser.add_argument('--weights', type=str, default="saved_weights.npy", help='Filename to save/load weights')
    
    args = parser.parse_args()
    print(f"📥 Fetching Stock Data for '{args.symbol}' ({args.period})...")
    
    # Download Historical Data
    df = yf.download(args.symbol, period=args.period, auto_adjust=False)
    
    # Basic Error Handling
    if df.empty:
        print(f"❌ Error: Cannot fetch data for symbol {args.symbol}. Please check the ticker.")
        exit(1)
        
    # Standardize 'Close' data format (handles multi-index output in some pandas versions)
    close_prices = []
    if isinstance(df.columns, pd.MultiIndex):
        close_prices = df['Close'][args.symbol].values.tolist()
    else:
        close_prices = df['Close'].values.tolist()

    print(f"✅ Data Downloaded. Total Days: {len(close_prices)}")

    # -----------------------------
    # 1. Setup Train / Test Split
    # -----------------------------
    # We train the AI on the first 80% of days, and test its ability on the last 20%.
    train_split = int(len(close_prices) * 0.8)
    train_data = close_prices[:train_split]
    
    # -----------------------------
    # 2. Initialize Model
    # -----------------------------
    window_size = 30
    model = Model(input_size=window_size, layer_size=500, output_size=3)
    agent = Agent(model=model, window_size=window_size, trend=train_data, skip=args.skip, initial_money=args.initial)
    
    # -----------------------------
    # 3. Train Model
    # -----------------------------
    print(f"\n🧠 Training AI for {args.epochs} Epochs on the first {train_split} days...")
    agent.fit(iterations=args.epochs, checkpoint=10)
    
    # -----------------------------
    # 4. Save Weights (Persistence)
    # -----------------------------
    np.save(args.weights, np.array(model.weights, dtype=object), allow_pickle=True)
    print(f"💾 Model weights saved to '{args.weights}'")

    # -----------------------------
    # 5. Evaluate Full Timeline
    # -----------------------------
    # We run the evaluation over ALL data to see how it acts pre- and post-split
    print(f"\n🔮 Testing AI Trading Strategy...")
    buys, sells, total_roi = agent.evaluate(evaluate_trend=close_prices)

    # -----------------------------
    # 6. Visualize
    # -----------------------------
    plot_behavior(trend=close_prices, states_buy=buys, states_sell=sells, symbol=args.symbol, split_index=train_split)
    
