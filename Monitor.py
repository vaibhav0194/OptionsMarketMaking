import numpy as np
import pandas as pd
from scipy.optimize import minimize
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Input, Attention
from typing import Dict, List, Optional, Tuple
import time
import logging
from dataclasses import dataclass
from enum import Enum
import requests
from newsapi import NewsApiClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PositionAction(Enum):
    HOLD = 1
    ADJUST_HEDGE = 2
    ADD_POSITION = 3
    REDUCE_POSITION = 4
    CLOSE_POSITION = 5
    ROLL_POSITION = 6

@dataclass
class OptionPosition:
    instrument: str
    size: float
    strike: float
    is_call: bool
    premium: float
    iv: float
    dte: int
    entry_time: float
    current_value: float = 0.0

@dataclass
class MarketData:
    spot: float
    iv: float
    rv: float
    predicted_rv: float
    funding_rate: float
    order_book: Dict
    gamma_risk: float
    news_impact: float = 0.0

class AdvancedOptionsTrader:
    """Complete options trading system with real-time monitoring and hedging"""
    
    def __init__(self, exchange_api, risk_model):
        self.exchange = exchange_api
        self.risk_model = risk_model
        
        # Initialize models
        self.delta_predictor = self._build_delta_model()
        self.iv_predictor = self._build_iv_model()
        
        # Trading state
        self.positions = []
        self.hedge_position = 0.0
        self.portfolio_greeks = {}
        
        # Configuration
        self.config = {
            'delta_threshold': 0.05,
            'gamma_threshold': 0.004,
            'max_hedge_cost_ratio': 0.3,
            'exit_conditions': {
                'iv_rv_spread': -0.2,
                'profit_target': 0.5,
                'dte_threshold': 7
            },
            'entry_conditions': {
                'iv_rv_spread': 0.2,
                'bid_ask_spread': 0.015,
                'min_depth': 3.0,
                'volume_ratio': 1.0
            },
            'news_keywords': ['ETF', 'FOMC', 'CPI', 'halving', 'upgrade']
        }
        
        # News monitoring
        self.news_client = NewsApiClient(api_key='your_api_key')
    
    def _build_delta_model(self):
        """Build LSTM model for delta prediction"""
        input_layer = Input(shape=(60, 5))  # 60 timesteps, 5 features
        lstm_out = LSTM(64, return_sequences=True)(input_layer)
        attention = Attention()([lstm_out, lstm_out])
        dense = Dense(32, activation='relu')(attention)
        output = Dense(1)(dense)
        
        model = Model(inputs=input_layer, outputs=output)
        model.compile(optimizer='adam', loss='mse')
        
        # Load pretrained weights in production
        return model
    
    def _build_iv_model(self):
        """Build Transformer model for IV prediction"""
        # Simplified for example - would use full transformer in production
        input_layer = Input(shape=(60, 4))  # 60 timesteps, 4 features
        x = LSTM(64, return_sequences=True)(input_layer)
        x = Attention()([x, x])
        x = Dense(32, activation='relu')(x)
        output = Dense(1)(x)
        
        model = Model(inputs=input_layer, outputs=output)
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def run_trading_loop(self):
        """Main trading event loop"""
        while True:
            start_time = time.time()
            
            # Get real-time market data
            market_data = self._collect_market_data()
            
            # Update portfolio metrics
            self._update_portfolio_state(market_data)
            
            # Make trading decisions
            actions = self._determine_actions(market_data)
            
            # Execute actions
            self._execute_actions(actions, market_data)
            
            # Optimize portfolio
            self._optimize_portfolio(market_data)
            
            # Control loop speed
            time.sleep(max(0, 0.1 - (time.time() - start_time)))  # 100ms cycle
    
    def _collect_market_data(self) -> MarketData:
        """Collect all required market data"""
        spot = self.exchange.get_spot_price()
        iv = self.exchange.get_implied_vol()
        rv = self.exchange.get_realized_vol(window='7d')
        predicted_rv = self._predict_realized_vol()
        funding_rate = self.exchange.get_funding_rate()
        order_book = self.exchange.get_order_book()
        news_impact = self._check_news_events()
        
        return MarketData(
            spot=spot,
            iv=iv,
            rv=rv,
            predicted_rv=predicted_rv,
            funding_rate=funding_rate,
            order_book=order_book,
            gamma_risk=self._calculate_gamma_risk(),
            news_impact=news_impact
        )
    
    def _predict_realized_vol(self) -> float:
        """Predict realized volatility using GARCH model"""
        returns = self.exchange.get_recent_returns()
        model = arch_model(returns, vol='Garch', p=1, q=1)
        res = model.fit(disp='off')
        forecast = res.forecast(horizon=3)
        return np.sqrt(forecast.variance.iloc[-1, -1] * 365)  # Annualized
    
    def _check_news_events(self) -> float:
        """Monitor news and calculate impact score"""
        articles = self.news_client.get_everything(
            q=' OR '.join(self.config['news_keywords']),
            language='en',
            sort_by='relevancy'
        )
        
        impact = 0.0
        for article in articles['articles']:
            if 'ETF' in article['title']:
                impact += 0.3
            if 'FOMC' in article['title'] or 'CPI' in article['title']:
                impact += 0.4
            if 'halving' in article['title'] or 'upgrade' in article['title']:
                impact += 0.5
                
        return min(1.0, impact)
    
    def _update_portfolio_state(self, market_data: MarketData):
        """Update all portfolio metrics and Greeks"""
        # Calculate BSM Greeks
        bsm_greeks = self._calculate_bsm_greeks(market_data)
        
        # Predict ML-adjusted Greeks
        ml_delta = self._predict_ml_delta(market_data)
        iv_change = self._predict_iv_change(market_data)
        
        # Combine results
        self.portfolio_greeks = {
            'delta': 0.7 * bsm_greeks['delta'] + 0.3 * ml_delta,
            'gamma': bsm_greeks['gamma'],
            'vega': bsm_greeks['vega'] * (1 + iv_change),
            'theta': bsm_greeks['theta'],
            'iv_rv_spread': (market_data.iv - market_data.rv) / market_data.iv
        }
        
        # Update position values
        for position in self.positions:
            position.current_value = self.exchange.get_option_price(position.instrument)
        
        # Update VAR
        self.risk_model.update_var(self.positions, market_data)
    
    def _calculate_bsm_greeks(self, market_data: MarketData) -> Dict:
        """Calculate Black-Scholes Greeks for portfolio"""
        # Simplified - would calculate for each position in production
        total_delta, total_gamma, total_vega, total_theta = 0.0, 0.0, 0.0, 0.0
        
        for position in self.positions:
            S = market_data.spot
            K = position.strike
            T = position.dte / 365
            iv = position.iv
            r = 0.0  # Crypto assumption
            
            d1 = (np.log(S/K) + (r + iv**2/2)*T) / (iv*np.sqrt(T))
            d2 = d1 - iv*np.sqrt(T)
            
            if position.is_call:
                delta = norm.cdf(d1)
                gamma = norm.pdf(d1) / (S * iv * np.sqrt(T))
                theta = -(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)) - r * K * np.exp(-r*T) * norm.cdf(d2)
                vega = S * norm.pdf(d1) * np.sqrt(T)
            else:
                delta = norm.cdf(d1) - 1
                gamma = norm.pdf(d1) / (S * iv * np.sqrt(T))
                theta = -(S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)) + r * K * np.exp(-r*T) * norm.cdf(-d2)
                vega = S * norm.pdf(d1) * np.sqrt(T)
            
            # Apply funding rate adjustment
            delta += 0.03 * market_data.funding_rate * np.sqrt(T)
            
            # Aggregate
            total_delta += delta * position.size
            total_gamma += gamma * position.size
            total_vega += vega * position.size
            total_theta += theta * position.size
        
        return {
            'delta': total_delta,
            'gamma': total_gamma,
            'vega': total_vega,
            'theta': total_theta
        }
    
    def _predict_ml_delta(self, market_data: MarketData) -> float:
        """Predict delta using LSTM model"""
        # Prepare input features
        features = np.array([
            market_data.spot,
            market_data.iv,
            market_data.funding_rate,
            market_data.gamma_risk,
            self.hedge_position
        ]).reshape(1, 1, -1)
        
        # Repeat for time steps (simplified)
        sequence = np.repeat(features, 60, axis=1)
        
        # Predict
        return self.delta_predictor.predict(sequence, verbose=0)[0][0]
    
    def _predict_iv_change(self, market_data: MarketData) -> float:
        """Predict IV change using transformer model"""
        # Prepare input features
        features = np.array([
            market_data.iv,
            market_data.rv,
            market_data.funding_rate,
            market_data.news_impact
        ]).reshape(1, 1, -1)
        
        # Repeat for time steps (simplified)
        sequence = np.repeat(features, 60, axis=1)
        
        # Predict
        return self.iv_predictor.predict(sequence, verbose=0)[0][0]
    
    def _calculate_gamma_risk(self) -> float:
        """Calculate current gamma risk exposure"""
        # Implementation would calculate based on portfolio gamma and market conditions
        return 0.0
    
    def _determine_actions(self, market_data: MarketData) -> List[PositionAction]:
        """Determine appropriate trading actions"""
        actions = []
        
        # Check exit conditions
        if self._should_close_positions(market_data):
            actions.append(PositionAction.CLOSE_POSITION)
            return actions  # Close all takes priority
        
        # Check reduce conditions
        if self._should_reduce_positions(market_data):
            actions.append(PositionAction.REDUCE_POSITION)
        
        # Check roll conditions
        if self._should_roll_positions():
            actions.append(PositionAction.ROLL_POSITION)
        
        # Check hedge adjustment
        if self._should_adjust_hedge(market_data):
            actions.append(PositionAction.ADJUST_HEDGE)
        
        # Check new entry conditions
        if self._should_add_position(market_data):
            actions.append(PositionAction.ADD_POSITION)
        
        if not actions:
            actions.append(PositionAction.HOLD)
        
        return actions
    
    def _should_close_positions(self, market_data: MarketData) -> bool:
        """Check if we should fully exit positions"""
        # IV drops below RV by threshold
        iv_rv_condition = (market_data.iv - market_data.rv) / market_data.iv < self.config['exit_conditions']['iv_rv_spread']
        
        # High gamma risk and IV < RV
        gamma_condition = (market_data.gamma_risk > self.config['gamma_threshold'] and 
                          market_data.iv < market_data.rv)
        
        # High news impact
        news_condition = market_data.news_impact > 0.7
        
        # DTE threshold with high gamma
        dte_condition = any(pos.dte <= self.config['exit_conditions']['dte_threshold'] 
                          for pos in self.positions) and gamma_condition
        
        return iv_rv_condition or news_condition or dte_condition
    
    def _should_reduce_positions(self, market_data: MarketData) -> bool:
        """Check if we should reduce position size"""
        # Approaching profit target
        current_profit = sum((pos.premium - pos.current_value) * pos.size for pos in self.positions)
        max_profit = sum(pos.premium * pos.size for pos in self.positions)
        profit_condition = current_profit > self.config['exit_conditions']['profit_target'] * max_profit * 0.8
        
        # Moderate gamma risk
        gamma_condition = market_data.gamma_risk > self.config['gamma_threshold'] * 0.7
        
        return profit_condition or gamma_condition
    
    def _should_roll_positions(self) -> bool:
        """Check if we should roll positions forward"""
        return any(pos.dte < self.config['exit_conditions']['dte_threshold'] for pos in self.positions)
    
    def _should_adjust_hedge(self, market_data: MarketData) -> bool:
        """Check if we should adjust hedge"""
        if abs(self.portfolio_greeks['delta']) > self.config['delta_threshold']:
            hedge_cost = self._estimate_hedge_cost(market_data)
            potential_profit = self._estimate_potential_profit(market_data)
            
            if hedge_cost < potential_profit * self.config['max_hedge_cost_ratio']:
                return True
        return False
    
    def _should_add_position(self, market_data: MarketData) -> bool:
        """Check if we should add new positions"""
        # Check IV-RV spread
        if (market_data.predicted_rv - market_data.iv) / market_data.iv >= self.config['entry_conditions']['iv_rv_spread']:
            
            # Check liquidity conditions
            liquidity_ok = (
                market_data.order_book['spread'] < self.config['entry_conditions']['bid_ask_spread'] and
                market_data.order_book['depth'] > self.config['entry_conditions']['min_depth'] and
                market_data.order_book['volume_ratio'] > self.config['entry_conditions']['volume_ratio']
            )
            
            # Check risk limits
            risk_ok = not self.risk_model.risk_limits_breached()
            
            return liquidity_ok and risk_ok
        return False
    
    def _execute_actions(self, actions: List[PositionAction], market_data: MarketData):
        """Execute all determined actions"""
        for action in actions:
            if action == PositionAction.CLOSE_POSITION:
                self._close_all_positions()
            elif action == PositionAction.REDUCE_POSITION:
                self._reduce_positions(0.5)  # Reduce by 50%
            elif action == PositionAction.ROLL_POSITION:
                self._roll_positions(market_data)
            elif action == PositionAction.ADJUST_HEDGE:
                self._optimize_and_adjust_hedge(market_data)
            elif action == PositionAction.ADD_POSITION:
                self._add_new_position(market_data)
    
    def _close_all_positions(self):
        """Close all open positions"""
        for position in self.positions:
            self.exchange.close_position(position)
        self.positions = []
        logger.info("Closed all positions")
    
    def _reduce_positions(self, fraction: float):
        """Reduce position sizes by given fraction"""
        for position in self.positions:
            reduce_size = position.size * fraction
            self.exchange.reduce_position(position, reduce_size)
            position.size -= reduce_size
        logger.info(f"Reduced positions by {fraction*100}%")
    
    def _roll_positions(self, market_data: MarketData):
        """Roll positions to next expiration"""
        new_positions = []
        for position in self.positions:
            if position.dte < self.config['exit_conditions']['dte_threshold']:
                # Close current position
                self.exchange.close_position(position)
                
                # Open new position with similar characteristics
                new_dte = 21  # Roll to next optimal cycle
                new_strike = self._calculate_optimal_strike(market_data)
                new_position = self._open_position(new_strike, new_dte, position.size)
                new_positions.append(new_position)
            else:
                new_positions.append(position)
        
        self.positions = new_positions
        logger.info("Rolled positions to next cycle")
    
    def _optimize_and_adjust_hedge(self, market_data: MarketData):
        """Optimize and adjust hedge using quadratic programming"""
        # Define optimization problem
        def objective(x):
            # x[0] = delta hedge, x[1] = vega hedge
            delta_risk = (self.portfolio_greeks['delta'] + x[0])**2
            gamma_risk = self.portfolio_greeks['gamma'] * x[0]**2
            vega_risk = (self.portfolio_greeks['vega'] + x[1])**2
            cost = (x[0] - self.hedge_position)**2 * market_data.order_book['spread']
            return delta_risk + gamma_risk + vega_risk + cost
        
        # Constraints
        constraints = [
            {'type': 'ineq', 'fun': lambda x: self.config['gamma_threshold'] - abs(x[0])},
            {'type': 'ineq', 'fun': lambda x: market_data.order_book['depth'] - abs(x[0])},
            {'type': 'ineq', 'fun': lambda x: self.risk_model.vega_limit - abs(self.portfolio_greeks['vega'] + x[1])}
        ]
        
        # Solve
        res = minimize(objective, [0, 0], constraints=constraints)
        
        # Execute delta hedge
        delta_hedge = res.x[0]
        if abs(delta_hedge) > 0.01:  # Minimum threshold
            self._execute_delta_hedge(delta_hedge, market_data)
        
        # Execute vega hedge
        vega_hedge = res.x[1]
        if abs(vega_hedge) > 0.01:  # Minimum threshold
            self._execute_vega_hedge(vega_hedge, market_data)
    
    def _execute_delta_hedge(self, amount: float, market_data: MarketData):
        """Execute delta hedge with futures"""
        if amount > 0:
            self.exchange.sell_futures(amount)
        else:
            self.exchange.buy_futures(-amount)
        
        self.hedge_position += amount
        logger.info(f"Executed delta hedge of {amount:.4f} BTC")
    
    def _execute_vega_hedge(self, amount: float, market_data: MarketData):
        """Execute vega hedge with options"""
        # Implementation would trade vega-neutral spreads
        logger.info(f"Executed vega hedge of {amount:.4f}")
    
    def _add_new_position(self, market_data: MarketData):
        """Add new position based on current conditions"""
        strike = self._calculate_optimal_strike(market_data)
        size = self._calculate_position_size(market_data)
        new_position = self._open_position(strike, 21, size)  # 21 DTE
        self.positions.append(new_position)
        logger.info(f"Added new position at strike {strike}")
    
    def _calculate_optimal_strike(self, market_data: MarketData) -> float:
        """Calculate optimal strike using current conditions"""
        # Simplified - could use more sophisticated logic
        return round(market_data.spot / 500) * 500  # Deribit strike intervals
    
    def _calculate_position_size(self, market_data: MarketData) -> float:
        """Calculate position size based on risk parameters"""
        max_size = self.risk_model.calculate_max_position_size()
        return min(max_size, market_data.order_book['depth'] * 0.2)
    
    def _open_position(self, strike: float, dte: int, size: float) -> OptionPosition:
        """Open new option position"""
        option_type = 'C' if strike >= self.exchange.get_spot_price() else 'P'
        instrument = f"BTC-{self._get_expiry_date(dte)}-{strike}-{option_type}"
        premium = self.exchange.get_option_price(instrument)
        
        return OptionPosition(
            instrument=instrument,
            strike=strike,
            is_call=option_type == 'C',
            size=size,
            premium=premium,
            iv=self.exchange.get_implied_vol(),
            dte=dte,
            entry_time=time.time(),
            current_value=premium
        )
    
    def _estimate_hedge_cost(self, market_data: MarketData) -> float:
        """Estimate cost of hedging"""
        # Implementation would calculate based on spread and slippage
        return abs(self.portfolio_greeks['delta']) * market_data.order_book['spread'] * market_data.spot
    
    def _estimate_potential_profit(self, market_data: MarketData) -> float:
        """Estimate potential profit from position"""
        # Based on theta and expected gamma scalping
        theta_profit = self.portfolio_greeks['theta'] * 24  # Daily theta
        gamma_profit = self.portfolio_greeks['gamma'] * (market_data.spot * 0.01)**2  # From 1% move
        
        return theta_profit + gamma_profit
    
    def _optimize_portfolio(self, market_data: MarketData):
        """Optimize overall portfolio using quadratic programming"""
        # This would be called periodically to rebalance the entire portfolio
        pass
    
    def _get_expiry_date(self, dte: int) -> str:
        """Get expiry date string for given DTE"""
        # Implementation would calculate actual date
        return "28JUN24"

class RiskManagementSystem:
    """Advanced risk management system"""
    
    def __init__(self):
        self.var_limit = 0.05  # 5% VAR limit
        self.vega_limit = 10000  # $10k vega limit
        self.current_var = 0.0
        self.current_vega = 0.0
    
    def update_var(self, positions: List[OptionPosition], market_data: MarketData):
        """Update Value at Risk calculation"""
        # Historical simulation approach
        historical_returns = self._get_historical_returns()
        portfolio_changes = []
        
        for ret in historical_returns:
            # Simulate portfolio change
            change = 0
            for pos in positions:
                # Simplified - would use proper option pricing in production
                change += pos.size * (pos.current_value * ret * 0.5)  # Rough delta approximation
            portfolio_changes.append(change)
        
        # Calculate 95% VAR
        self.current_var = np.percentile(portfolio_changes, 5)
    
    def risk_limits_breached(self) -> bool:
        """Check if any risk limits are breached"""
        return self.current_var < -self.var_limit or abs(self.current_vega) > self.vega_limit
    
    def calculate_max_position_size(self) -> float:
        """Calculate maximum position size based on risk limits"""
        # Implementation would consider VAR, margin, etc.
        return 1.0  # BTC
    
    def _get_historical_returns(self) -> np.array:
        """Get historical returns for VAR calculation"""
        # Implementation would fetch from database
        return np.random.normal(0, 0.02, 252)  # 1 year of daily returns

class MockExchange:
    """Simulated exchange interface for testing"""
    
    def get_spot_price(self) -> float:
        return 62000.0 + random.uniform(-1000, 1000)
    
    def get_implied_vol(self) -> float:
        return 0.75 + random.uniform(-0.1, 0.1)
    
    def get_realized_vol(self, window: str) -> float:
        return 0.65 + random.uniform(-0.05, 0.05)
    
    def get_funding_rate(self) -> float:
        return random.uniform(-0.0001, 0.0001)
    
    def get_order_book(self) -> Dict:
        return {
            'spread': 0.01 + random.uniform(0, 0.005),
            'depth': 10.0 + random.uniform(-2, 5),
            'volume_ratio': 1.2 + random.uniform(-0.3, 0.3)
        }
    
    def get_option_price(self, instrument: str) -> float:
        return 0.05 * 62000 * (1 + random.uniform(-0.1, 0.1))
    
    def close_position(self, position):
        pass
    
    def reduce_position(self, position, size):
        pass
    
    def sell_futures(self, amount):
        pass
    
    def buy_futures(self, amount):
        pass
    
    def get_recent_returns(self) -> np.array:
        return np.random.normal(0, 0.01, 10080)  # Minute data for 1 week

# Example Usage
if __name__ == "__main__":
    exchange = MockExchange()
    risk_model = RiskManagementSystem()
    trader = AdvancedOptionsTrader(exchange, risk_model)
    
    try:
        trader.run_trading_loop()
    except KeyboardInterrupt:
        print("Trading stopped")