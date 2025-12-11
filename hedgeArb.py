import numpy as np
import pandas as pd
from scipy.stats import norm
from arch import arch_model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from typing import Dict, Tuple, Optional
import time
import logging
from dataclasses import dataclass
from collections import deque

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class MarketState:
    """Current market conditions snapshot"""
    spot: float
    iv: float  # implied volatility
    dte: float  # days to expiration
    funding_rate: float
    order_book_imbalance: float  # bid/ask volume ratio
    gamma: float
    vix: float  # volatility index

class DeltaHedgingSystem:
    """
    Comprehensive delta hedging framework with:
    - Hybrid BSM + ML delta forecasting
    - GARCH volatility prediction
    - Crypto-specific adaptations
    - Microsecond-level execution
    """
    
    def __init__(self, exchange_api, config: Optional[Dict] = None):
        self.exchange = exchange_api
        self.config = config or self._default_config()
        
        # Initialize models
        self._init_bsm_parameters()
        self._init_garch_model()
        self._init_lstm_model()
        
        # State tracking
        self.hedge_history = deque(maxlen=1000)
        self.delta_forecast_errors = []
        self.volatility_regime = 'normal'
        
        # Performance metrics
        self.hedge_count = 0
        self.avg_execution_latency = 0
    
    def _default_config(self) -> Dict:
        """Default system parameters"""
        return {
            # Delta hedging parameters
            'normal_hedge_threshold': 0.05,
            'emergency_threshold': 0.10,
            'gamma_threshold': 0.004,
            'notional_multiplier': 1.0,  # BTC per 0.01 delta
            
            # Crypto-specific adjustments
            'funding_rate_alpha': 0.03,
            'weekend_band_multiplier': 2.0,
            'weekend_size_reduction': 0.3,
            'emergency_pause_duration': 60,  # seconds
            
            # ML parameters
            'lstm_weights': 0.3,  # weight for LSTM vs BSM delta
            'training_lookback': 10080,  # minutes (1 week)
            
            # Execution parameters
            'micro_twap_duration': 0.015,  # 15ms
            'max_hedge_size': 5.0,  # BTC
            'min_hedge_size': 0.1  # BTC
        }
    
    def _init_bsm_parameters(self):
        """Initialize Black-Scholes-Merton parameters"""
        self.risk_free_rate = 0.0  # Crypto assumption
        self.dividend_yield = 0.0
    
    def _init_garch_model(self):
        """Initialize GARCH volatility forecasting"""
        self.garch_model = arch_model(
            None,  # Will be fit with data
            mean='Zero',
            vol='GARCH',
            p=1,
            q=1,
            dist='Normal'
        )
        self.last_garch_fit = None
    
    def _init_lstm_model(self):
        """Initialize LSTM delta forecasting model"""
        self.lstm_model = Sequential([
            LSTM(64, input_shape=(60, 5)),  # 60 timesteps, 5 features
            Dense(32, activation='relu'),
            Dense(1)
        ])
        self.lstm_model.compile(optimizer='adam', loss='mse')
        self.lstm_scalers = {}  # Feature scalers
    
    def run_hedging_loop(self):
        """Main hedging event loop"""
        last_emergency = 0
        
        while True:
            start_time = time.perf_counter()
            
            # Check for emergency conditions
            if time.time() - last_emergency < self.config['emergency_pause_duration']:
                time.sleep(0.1)
                continue
            
            # Get current market state
            market = self._get_market_state()
            
            # Check volatility regime
            self._update_volatility_regime(market)
            
            # Calculate current portfolio delta
            delta_bsm = self._calculate_bsm_delta(market)
            delta_lstm = self._predict_lstm_delta(market)
            composite_delta = self._blend_deltas(delta_bsm, delta_lstm, market)
            
            # Get current hedge threshold
            threshold = self._get_dynamic_threshold(market)
            
            # Check if hedging needed
            if abs(composite_delta) > threshold:
                # Calculate hedge size
                hedge_size = self._calculate_hedge_size(composite_delta, market)
                
                # Execute hedge
                exec_report = self._execute_hedge(hedge_size, market)
                
                # Handle emergencies
                if abs(composite_delta) > self.config['emergency_threshold']:
                    last_emergency = time.time()
                    self._handle_emergency(market)
                
                # Log execution
                self._log_hedge(composite_delta, hedge_size, exec_report)
            
            # Adaptive sleep based on market conditions
            sleep_duration = self._calculate_sleep_interval(market)
            time.sleep(max(0, sleep_duration - (time.perf_counter() - start_time)))
    
    def _get_market_state(self) -> MarketState:
        """Get current market conditions from exchange"""
        # In production, would use real-time API calls
        return MarketState(
            spot=62000.50,
            iv=0.82,  # 82%
            dte=14.5,
            funding_rate=0.0002,  # 0.02%
            order_book_imbalance=1.2,  # bid/ask ratio
            gamma=0.0035,
            vix=75.0  # Crypto VIX equivalent
        )
    
    def _update_volatility_regime(self, market: MarketState):
        """Classify current volatility regime"""
        if market.vix > 85:
            self.volatility_regime = 'high'
        elif market.vix < 60:
            self.volatility_regime = 'low'
        else:
            self.volatility_regime = 'normal'
    
    def _calculate_bsm_delta(self, market: MarketState) -> float:
        """Calculate Black-Scholes-Merton delta with crypto adjustments"""
        # For options portfolio, would sum deltas across positions
        # Here we calculate sample delta for an ATM option
        
        S = market.spot
        K = S  # ATM
        T = market.dte / 365
        iv = market.iv
        r = self.risk_free_rate
        q = self.dividend_yield
        
        d1 = (np.log(S/K) + (r - q + iv**2/2)*T) / (iv*np.sqrt(T))
        delta = norm.cdf(d1)
        
        # Crypto funding rate adjustment
        delta += self.config['funding_rate_alpha'] * market.funding_rate * np.sqrt(T)
        
        # Weekend adjustment
        if self._is_weekend():
            delta *= 1.1  # Increase sensitivity for weekend volatility
            
        return delta
    
    def _predict_lstm_delta(self, market: MarketState) -> float:
        """Predict delta using LSTM model"""
        # Prepare input features
        features = np.array([
            market.spot,
            market.iv,
            market.funding_rate,
            market.order_book_imbalance,
            market.gamma
        ]).reshape(1, -1)
        
        # Scale features (pretrained scaler)
        features_scaled = self._scale_features(features)
        
        # Create time sequence (in production would use real historical sequence)
        sequence = np.tile(features_scaled, (60, 1)).reshape(1, 60, 5)
        
        # Predict
        lstm_delta = self.lstm_model.predict(sequence, verbose=0)[0][0]
        
        return lstm_delta
    
    def _blend_deltas(self, bsm_delta: float, lstm_delta: float, 
                     market: MarketState) -> float:
        """Combine BSM and LSTM deltas"""
        weight = self.config['lstm_weights']
        
        # Adjust weights based on volatility regime
        if self.volatility_regime == 'high':
            weight = min(0.5, weight * 1.5)  # Increase ML weight in high vol
        elif self.volatility_regime == 'low':
            weight = max(0.1, weight * 0.8)  # Decrease in low vol
            
        composite_delta = (1 - weight) * bsm_delta + weight * lstm_delta
        
        # Apply gamma adjustment
        if market.gamma > self.config['gamma_threshold']:
            composite_delta *= 1.2  # More responsive for high gamma
            
        return composite_delta
    
    def _get_dynamic_threshold(self, market: MarketState) -> float:
        """Calculate adaptive hedge threshold"""
        base_threshold = self.config['normal_hedge_threshold']
        
        # Widen bands for high gamma
        if market.gamma > self.config['gamma_threshold']:
            base_threshold *= 1.5
            
        # Weekend adjustments
        if self._is_weekend():
            base_threshold *= self.config['weekend_band_multiplier']
            
        # Emergency override
        if self.volatility_regime == 'high':
            base_threshold = min(base_threshold, 0.08)
            
        return base_threshold
    
    def _calculate_hedge_size(self, delta: float, market: MarketState) -> float:
        """Calculate futures hedge size"""
        size = -delta * self.config['notional_multiplier']
        
        # Weekend position sizing
        if self._is_weekend():
            size *= (1 - self.config['weekend_size_reduction'])
            
        # Clip to configured limits
        size = np.clip(
            size,
            -self.config['max_hedge_size'],
            self.config['max_hedge_size']
        )
        
        # Round to minimum size
        if abs(size) < self.config['min_hedge_size']:
            size = np.sign(size) * self.config['min_hedge_size']
            
        return size
    
    def _execute_hedge(self, size: float, market: MarketState) -> Dict:
        """Execute hedge with optimal order routing"""
        side = 'sell' if size > 0 else 'buy'
        abs_size = abs(size)
        
        # Determine execution method
        if abs_size <= 2.0:
            return self._execute_immediate_hedge(side, abs_size, market)
        elif abs_size <= 5.0:
            return self._execute_micro_twap(side, abs_size, market)
        else:
            return self._execute_hybrid_hedge(side, abs_size, market)
    
    def _execute_immediate_hedge(self, side: str, size: float, 
                               market: MarketState) -> Dict:
        """Immediate execution for small hedges"""
        try:
            order = self.exchange.create_order(
                instrument='BTC-PERP',
                side=side,
                amount=size,
                type='market',
                params={
                    'time_in_force': 'IOC',
                    'price_limit': self._get_price_limit(market, side)
                }
            )
            return {'status': 'filled', 'size': size, 'order': order}
        except Exception as e:
            logger.error(f"Immediate hedge failed: {str(e)}")
            return {'status': 'failed', 'error': str(e)}
    
    def _execute_micro_twap(self, side: str, size: float, 
                          market: MarketState) -> Dict:
        """Micro-TWAP execution over 15ms"""
        slices = max(2, int(size / 0.5))  # 0.5 BTC slices
        interval = self.config['micro_twap_duration'] / slices
        filled = 0
        
        for i in range(slices):
            slice_size = min(0.5, size - filled)
            try:
                order = self.exchange.create_order(
                    instrument='BTC-PERP',
                    side=side,
                    amount=slice_size,
                    type='limit',
                    price=self._get_slice_price(market, side),
                    params={'post_only': True}
                )
                filled += order.get('filled', 0)
                time.sleep(interval)
            except Exception as e:
                logger.warning(f"TWAP slice failed: {str(e)}")
                
        return {'status': 'partial', 'filled': filled, 'total': size}
    
    def _execute_hybrid_hedge(self, side: str, size: float, 
                            market: MarketState) -> Dict:
        """Hybrid VWAP + dark pool execution"""
        # Primary VWAP execution
        vwap_size = size * 0.75
        vwap_report = self._execute_vwap_hedge(side, vwap_size, market)
        
        # Dark pool execution
        dark_size = size - vwap_report.get('filled', 0)
        dark_report = self._execute_dark_pool(side, dark_size, market)
        
        return {
            'status': 'hybrid',
            'vwap': vwap_report,
            'dark_pool': dark_report,
            'total_filled': vwap_report.get('filled', 0) + dark_report.get('filled', 0)
        }
    
    def _execute_vwap_hedge(self, side: str, size: float, 
                          market: MarketState) -> Dict:
        """VWAP-based execution"""
        # Get volume profile (in production would use real data)
        profile = self._get_volume_profile()
        
        # Execute according to profile
        filled = 0
        for bucket in profile:
            target_size = size * bucket['allocation']
            try:
                order = self.exchange.create_order(
                    instrument='BTC-PERP',
                    side=side,
                    amount=target_size,
                    type='limit',
                    price=bucket['price'],
                    params={'time_in_force': 'IOC'}
                )
                filled += order.get('filled', 0)
            except Exception as e:
                logger.warning(f"VWAP bucket failed: {str(e)}")
                
        return {'status': 'vwap', 'filled': filled}
    
    def _execute_dark_pool(self, side: str, size: float,
                         market: MarketState) -> Dict:
        """Dark pool execution"""
        try:
            # Try exchange hidden liquidity first
            order = self.exchange.create_order(
                instrument='BTC-PERP',
                side=side,
                amount=size,
                type='hidden_limit',
                price=self._get_mid_price(market),
                params={'hidden': True}
            )
            return {'status': 'filled', 'venue': 'exchange_dark', 'size': size}
        except Exception as e:
            logger.warning(f"Exchange dark pool failed: {str(e)}")
            
        # Fallback to OTC (implementation would vary by platform)
        return {'status': 'failed', 'venue': 'otc', 'size': size}
    
    def _handle_emergency(self, market: MarketState):
        """Emergency protocols for extreme moves"""
        logger.warning(f"Emergency triggered - pausing new hedges for "
                      f"{self.config['emergency_pause_duration']}s")
        
        # Additional emergency actions could include:
        # - Reducing position sizes
        # - Switching to more conservative delta model
        # - Alerting risk team
    
    def _log_hedge(self, delta: float, size: float, report: Dict):
        """Record hedge execution"""
        self.hedge_history.append({
            'timestamp': time.time(),
            'delta': delta,
            'size': size,
            'report': report,
            'regime': self.volatility_regime
        })
        self.hedge_count += 1
    
    def _calculate_sleep_interval(self, market: MarketState) -> float:
        """Determine polling interval based on market conditions"""
        base_interval = 0.05  # 50ms default
        
        # Increase interval during low volatility
        if self.volatility_regime == 'low':
            return base_interval * 2
            
        # Decrease interval during high gamma
        if market.gamma > self.config['gamma_threshold']:
            return base_interval / 2
            
        return base_interval
    
    def _is_weekend(self) -> bool:
        """Check if current time is weekend (Fri 20:00 UTC to Sun 23:59 UTC)"""
        # Implementation would use UTC timestamp
        return False  # Placeholder
    
    def _scale_features(self, features: np.array) -> np.array:
        """Scale features for LSTM input"""
        # In production would use pretrained scalers
        return features / np.array([100000, 1.0, 0.01, 10.0, 0.01])
    
    def _get_price_limit(self, market: MarketState, side: str) -> float:
        """Get price limit based on current market"""
        if side == 'buy':
            return market.spot * 1.002  # 0.2% above
        else:
            return market.spot * 0.998  # 0.2% below
    
    def _get_slice_price(self, market: MarketState, side: str) -> float:
        """Get price for TWAP slice"""
        if side == 'buy':
            return market.spot * 0.999  # 0.1% below
        else:
            return market.spot * 1.001  # 0.1% above
    
    def _get_mid_price(self, market: MarketState) -> float:
        """Get current mid price"""
        return market.spot
    
    def _get_volume_profile(self) -> list:
        """Get historical volume profile (mock implementation)"""
        return [
            {'allocation': 0.3, 'price': 62000},
            {'allocation': 0.4, 'price': 62050},
            {'allocation': 0.3, 'price': 62100}
        ]

class GARCHVolatilityForecaster:
    """
    GARCH-based realized volatility forecasting
    """
    
    def __init__(self, lookback: int = 10080):  # 1 week of minute data
        self.lookback = lookback
        self.model = arch_model(None, mean='Zero', vol='GARCH', p=1, q=1)
        self.last_fit_time = None
    
    def update_model(self, returns: np.array):
        """Update GARCH model with new returns data"""
        self.model = self.model.fit(returns, update_freq=0, disp='off')
        self.last_fit_time = time.time()
    
    def forecast_volatility(self, horizon: int = 3) -> float:
        """
        Forecast volatility over given horizon (periods)
        Returns annualized volatility estimate
        """
        if not self.model.fit:
            raise ValueError("Model not yet fit with data")
            
        forecast = self.model.forecast(horizon=horizon)
        return np.sqrt(forecast.variance.iloc[-1, -1] * 365)  # Annualize
    
    def calculate_iv_rv_spread(self, iv: float, rv_window: int = 7) -> float:
        """
        Calculate IV-RV spread using recent realized vol
        iv: current implied volatility (annualized)
        rv_window: days for realized vol calculation
        """
        # Get recent returns (implementation would use real data)
        returns = self._get_recent_returns(rv_window)
        
        # Calculate realized vol
        rv = np.std(returns) * np.sqrt(365)  # Annualize
        
        return iv - rv
    
    def _get_recent_returns(self, days: int) -> np.array:
        """Get recent returns (mock implementation)"""
        # In production would fetch from database
        return np.random.normal(0, 0.01, days * 1440)  # Mock minute returns

class RiskManager:
    """
    Comprehensive risk management system
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._default_config()
        self.position_sizes = {}
        self.drawdown_monitor = DrawdownMonitor()
        self.liquidity_checker = LiquidityValidator()
    
    def _default_config(self) -> Dict:
        return {
            'max_position_size': 0.05,  # 5% of capital
            'daily_loss_limit': 0.02,  # 2%
            'circuit_breaker_threshold': -0.1,  # -10%
            'liquidity_requirements': {
                'BTC': {'min_oi': 1_000_000, 'max_spread': 0.02},
                'ETH': {'min_oi': 500_000, 'max_spread': 0.025},
                'DEFAULT': {'min_oi': 100_000, 'max_spread': 0.05}
            }
        }
    
    def validate_trade(self, asset: str, size: float, price: float) -> bool:
        """Check if trade meets risk requirements"""
        # Position sizing check
        if not self._check_position_size(asset, size):
            return False
            
        # Liquidity check
        if not self.liquidity_checker.validate(asset, size, price):
            return False
            
        # Drawdown check
        if self.drawdown_monitor.breached_limits():
            return False
            
        return True
    
    def _check_position_size(self, asset: str, size: float) -> bool:
        """Verify position size within limits"""
        max_size = self.config['max_position_size'] * self._get_portfolio_value()
        current = self.position_sizes.get(asset, 0)
        
        if abs(current + size) > max_size:
            logger.warning(f"Position size limit exceeded for {asset}")
            return False
        return True

class DrawdownMonitor:
    """Track portfolio drawdowns and trigger circuit breakers"""
    
    def __init__(self):
        self.peak_value = None
        self.current_value = None
        self.drawdown_history = []
    
    def update_value(self, new_value: float):
        """Update portfolio value"""
        if self.peak_value is None or new_value > self.peak_value:
            self.peak_value = new_value
        self.current_value = new_value
        self.drawdown_history.append(self.current_drawdown())
    
    def current_drawdown(self) -> float:
        """Calculate current drawdown from peak"""
        if self.peak_value is None or self.peak_value == 0:
            return 0
        return (self.current_value - self.peak_value) / self.peak_value
    
    def breached_limits(self) -> bool:
        """Check if drawdown limits breached"""
        current = self.current_drawdown()
        return current < -0.1  # 10% drawdown limit

class LiquidityValidator:
    """Validate instrument liquidity before trading"""
    
    def validate(self, asset: str, size: float, price: float) -> bool:
        """Check if instrument meets liquidity requirements"""
        # Implementation would check:
        # - Order book depth at target size
        # - Recent volume
        # - Spread characteristics
        return True  # Placeholder

# Initialize system components
exchange = DeribitAPI()
hedging_system = DeltaHedgingSystem(exchange)
vol_forecaster = GARCHVolatilityForecaster()
risk_manager = RiskManager()

# Main trading loop
while True:
    # Get market data
    market_data = exchange.get_market_data()
    
    # Update volatility forecast
    returns = exchange.get_recent_returns()
    vol_forecaster.update_model(returns)
    iv_rv_spread = vol_forecaster.calculate_iv_rv_spread(market_data.iv)
    
    # Run delta hedging
    if iv_rv_spread > 0:  # Only hedge when IV > RV
        hedging_system.run_hedging_loop()
    
    # Risk checks
    if not risk_manager.validate_trade('BTC', size, price):
        logger.warning("Trade rejected by risk manager")
    
    time.sleep(1)