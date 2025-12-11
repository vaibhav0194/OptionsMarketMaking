import numpy as np
import pandas as pd
from scipy.stats import norm
from arch import arch_model
from typing import Dict, Tuple, List, Optional
import time
import logging
from dataclasses import dataclass
from collections import deque
from enum import Enum
from TailHedger import TailHedgePosition,TailHedger,TailRiskSignal
from JumpModel import JumpDiffusionHedger
from WeekendRiskManager import WeekendRiskManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VolatilityRegime(Enum):
    NORMAL = 1
    EVENT = 2
    POST_EVENT = 3
    CRISIS = 4

@dataclass
class OptionPosition:
    """Track individual option position"""
    strike: float
    is_call: bool
    size: float  # in BTC
    premium: float
    dte: int
    iv: float
    entry_time: float = time.time()

@dataclass
class PortfolioGreeks:
    """Aggregated Greek exposures"""
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    iv_rv_spread: float = 0.0

class GammaScalpingSystem:
    """
    Complete implementation of:
    - Ultra-low latency gamma scalping
    - IV-RV arbitrage
    - Advanced risk management
    """
    
    def __init__(self, exchange_api, config: Optional[Dict] = None):
        self.exchange = exchange_api
        self.config = config or self._default_config()
        
        # Trading state
        self.positions = []
        self.hedge_position = 0.0  # BTC futures
        self.account_equity = 1_000_000  # USD, would be dynamic in production
        
        # Volatility tracking
        self.volatility_regime = VolatilityRegime.NORMAL
        self.garch_model = self._init_garch_model()
        self.iv_rv_history = deque(maxlen=1000)
        
        # Risk management
        self.daily_pnl = 0.0
        self.max_daily_loss = self.config['max_daily_loss']
        self.circuit_breakers_active = False
        
        # Performance metrics
        self.scalping_profits = 0.0
        self.theta_collected = 0.0
        self.hedge_count = 0
    
    def _default_config(self) -> Dict:
        """Default system parameters"""
        return {
            # Trading parameters
            'target_dte': 14,  # days to expiration
            'straddle_size': 1.0,  # BTC
            'iv_rv_threshold': 0.20,  # 20% IV > RV
            
            # Hedging parameters
            'delta_threshold': 0.05,
            'gamma_threshold': 0.004,
            'hedge_notional': 1.0,  # BTC per 1.0 delta
            
            # Risk parameters
            'max_position_size': 0.05,  # 5% of equity
            'max_daily_loss': 0.05,  # 5%
            'stoploss_multiplier': 2.0,  # 2x premium
            'circuit_breaker_levels': {
                'reduce_50': 0.05,  # 5% move
                'flat_all': 0.08,    # 8% move
                'long_gamma': 0.12   # 12% move
            },
            
            # Volatility regime parameters
            'iv_rv_spreads': {
                VolatilityRegime.NORMAL: 0.15,
                VolatilityRegime.EVENT: 0.35,
                VolatilityRegime.POST_EVENT: -0.20
            }
        }
    
    def _init_garch_model(self):
        """Initialize GARCH(1,1) model for RV forecasting"""
        return arch_model(None, mean='Zero', vol='GARCH', p=1, q=1)
    
    # def run_strategy_loop(self):
    #     """Main trading event loop"""
    #     last_hedge_time = time.time()
        
    #     while True:
    #         # Check risk limits first
    #         if not self._risk_checks_passed():
    #             time.sleep(1)
    #             continue
            
    #         # Update market state
    #         market = self._get_market_state()
            
    #         # Check volatility regime
    #         self._update_volatility_regime(market)
            
    #         # Manage existing positions
    #         self._manage_positions(market)
            
    #         # Gamma scalping execution
    #         if time.time() - last_hedge_time > 0.1:  # 100ms throttle
    #             self._gamma_scalping_hedge(market)
    #             last_hedge_time = time.time()
            
    #         # IV-RV arbitrage entry
    #         if self._iv_rv_arbitrage_signal(market):
    #             self._enter_straddle(market)
            
    #         # Sleep to control rate
    #         time.sleep(0.05)  # 50ms
    def run_strategy_loop(self):
    # Initialize risk management modules
    tail_hedger = TailHedger(self.exchange)
    jump_model = JumpDiffusionHedger()
    weekend_manager = WeekendRiskManager(self.exchange)
    
    last_hedge_time = time.time()
    last_risk_check = time.time()
    
    while True:
        # Check risk limits first
        if not self._risk_checks_passed():
            time.sleep(1)
            continue
        
        # Update market state
        market = self._get_market_state()
        
        # Check volatility regime
        self._update_volatility_regime(market)
        
        # Manage existing positions
        self._manage_positions(market)
        
        # Run risk management every 15 seconds (adjustable)
        if time.time() - last_risk_check > 15:
            # Apply tail hedges
            tail_hedge = tail_hedger.run_monitoring(market)
            if tail_hedge:
                logger.info(f"Added tail hedge: {tail_hedge.instrument}")
            
            # Weekend adjustments
            weekend_adj = weekend_manager.check_weekend_risk(market)
            if weekend_adj['delta_threshold']:
                self.config['delta_threshold'] = weekend_adj['delta_threshold']
                logger.info(f"Weekend mode: Delta threshold adjusted to {self.config['delta_threshold']}")
            
            last_risk_check = time.time()
        
        # Gamma scalping execution
        if time.time() - last_hedge_time > 0.1:  # 100ms throttle
            # Get current Greeks
            greeks = self._calculate_greeks(market)
            
            # Adjust delta for jump risk
            adjusted_delta = jump_model.adjust_hedge_for_jumps(market, greeks.delta)
            
            # Only hedge if beyond threshold
            if abs(adjusted_delta) > self.config['delta_threshold']:
                self._gamma_scalping_hedge(market, adjusted_delta)
                last_hedge_time = time.time()
        
        # IV-RV arbitrage entry
        if self._iv_rv_arbitrage_signal(market):
            self._enter_straddle(market)
        
        # Sleep to control rate
        time.sleep(0.05)  # 50ms
    
    def _get_market_state(self) -> Dict:
        """Get current market data from exchange"""
        # In production would use real API calls
        spot = self.exchange.get_spot_price()
        iv_surface = self.exchange.get_iv_surface()
        funding_rate = self.exchange.get_funding_rate()
        
        # Calculate RV
        returns = self.exchange.get_recent_returns(period='1h', lookback=24*7)
        rv = np.std(returns) * np.sqrt(365)  # Annualized
        
        return {
            'spot': spot,
            'iv': iv_surface['atm_14d'],
            'rv': rv,
            'iv_rv_spread': (iv_surface['atm_14d'] - rv) / iv_surface['atm_14d'],
            'funding_rate': funding_rate,
            'hourly_move': self.exchange.get_hourly_move(),
            'orderbook_depth': self.exchange.get_orderbook_depth()
        }
    
    def _update_volatility_regime(self, market: Dict):
        """Classify current volatility conditions"""
        hourly_move = market['hourly_move']
        
        if hourly_move > 0.12:
            self.volatility_regime = VolatilityRegime.CRISIS
        elif hourly_move > 0.08:
            self.volatility_regime = VolatilityRegime.EVENT
        elif market['iv_rv_spread'] < -0.15:
            self.volatility_regime = VolatilityRegime.POST_EVENT
        else:
            self.volatility_regime = VolatilityRegime.NORMAL
    
    def _iv_rv_arbitrage_signal(self, market: Dict) -> bool:
        """Check if IV-RV spread justifies trade entry"""
        # Check basic threshold
        if market['iv_rv_spread'] < self.config['iv_rv_threshold']:
            return False
        
        # Check volatility regime expectations
        expected_spread = self.config['iv_rv_spreads'].get(self.volatility_regime, 0)
        if market['iv_rv_spread'] < expected_spread * 0.8:
            return False
            
        # Check position sizing
        straddle_notional = 2 * market['spot'] * self.config['straddle_size']
        if straddle_notional > self.account_equity * self.config['max_position_size']:
            return False
            
        # Check liquidity
        if market['orderbook_depth'] < self.config['straddle_size'] * 3:
            return False
            
        return True
    
    def _enter_straddle(self, market: Dict):
        """Sell ATM straddle"""
        atm_strike = round(market['spot'] / 500) * 500  # Deribit strike intervals
        
        try:
            # Sell ATM call
            call_order = self.exchange.sell_option(
                instrument=f"BTC-{self._get_expiry_date()}-{atm_strike}-C",
                size=self.config['straddle_size'],
                price=market['iv'] * market['spot'] * np.sqrt(market['dte']/365) / 16  # Rough premium estimate
            )
            
            # Sell ATM put
            put_order = self.exchange.sell_option(
                instrument=f"BTC-{self._get_expiry_date()}-{atm_strike}-P",
                size=self.config['straddle_size'],
                price=market['iv'] * market['spot'] * np.sqrt(market['dte']/365) / 16
            )
            
            # Track positions
            self.positions.append(OptionPosition(
                strike=atm_strike,
                is_call=True,
                size=self.config['straddle_size'],
                premium=call_order['avg_price'],
                dte=self.config['target_dte'],
                iv=market['iv']
            ))
            
            self.positions.append(OptionPosition(
                strike=atm_strike,
                is_call=False,
                size=self.config['straddle_size'],
                premium=put_order['avg_price'],
                dte=self.config['target_dte'],
                iv=market['iv']
            ))
            
            logger.info(f"Entered straddle at {atm_strike}, premium: "
                       f"${call_order['avg_price'] + ${put_order['avg_price']}")
            
        except Exception as e:
            logger.error(f"Straddle entry failed: {str(e)}")
    
    def _get_expiry_date(self) -> str:
        """Get next Deribit expiry date (simplified)"""
        # Implementation would use calendar logic
        return "28JUN24"
    
    def _manage_positions(self, market: Dict):
        """Manage existing option positions"""
        # Check for volatility circuit breakers
        self._check_circuit_breakers(market['hourly_move'])
        
        # Roll positions approaching expiration
        self._roll_positions(market)
        
        # Close losing positions
        self._check_stoplosses(market)
    
    def _check_circuit_breakers(self, hourly_move: float):
        """Implement volatility circuit breakers"""
        levels = self.config['circuit_breaker_levels']
        
        if hourly_move > levels['long_gamma'] and not self.circuit_breakers_active:
            logger.warning(f"Activating long gamma mode (12% move)")
            self._flip_to_long_gamma()
            self.circuit_breakers_active = True
        elif hourly_move > levels['flat_all'] and not self.circuit_breakers_active:
            logger.warning(f"Flattening all positions (8% move)")
            self._flat_all_positions()
            self.circuit_breakers_active = True
        elif hourly_move > levels['reduce_50']:
            logger.warning(f"Reducing positions 50% (5% move)")
            self._reduce_positions(0.5)
        elif self.circuit_breakers_active and hourly_move < levels['reduce_50'] / 2:
            logger.info("Deactivating circuit breakers")
            self.circuit_breakers_active = False
    
    def _flip_to_long_gamma(self):
        """Convert to long gamma position"""
        # Close short options
        for position in self.positions:
            self.exchange.buy_to_close(position)
        
        # Enter long gamma position (simplified)
        atm_strike = round(self._get_market_state()['spot'] / 500) * 500
        self.exchange.buy_option(f"BTC-{self._get_expiry_date()}-{atm_strike}-C", size=self.config['straddle_size'])
        self.exchange.buy_option(f"BTC-{self._get_expiry_date()}-{atm_strike}-P", size=self.config['straddle_size'])
    
    def _flat_all_positions(self):
        """Close all options and hedge positions"""
        for position in self.positions:
            self.exchange.buy_to_close(position)
        self.exchange.close_hedge(self.hedge_position)
        self.positions = []
        self.hedge_position = 0.0
    
    def _reduce_positions(self, fraction: float):
        """Reduce position sizes by given fraction"""
        for position in self.positions:
            reduce_size = position.size * fraction
            self.exchange.buy_to_close(position, reduce_size)
            position.size -= reduce_size
        
        # Reduce hedge proportionally
        hedge_reduce = self.hedge_position * fraction
        self.exchange.adjust_hedge(-hedge_reduce)
        self.hedge_position -= hedge_reduce
    
    def _roll_positions(self, market: Dict):
        """Roll positions to next expiration when DTE < 7"""
        for position in self.positions:
            if position.dte < 7:
                logger.info(f"Rolling position at {position.strike}")
                self.exchange.buy_to_close(position)
                
                # Enter new position
                new_dte = self.config['target_dte']
                new_strike = round(market['spot'] / 500) * 500
                new_iv = market['iv']
                
                if position.is_call:
                    new_position = self.exchange.sell_option(
                        f"BTC-{self._get_expiry_date(new_dte)}-{new_strike}-C",
                        position.size,
                        new_iv * market['spot'] * np.sqrt(new_dte/365) / 16
                    )
                else:
                    new_position = self.exchange.sell_option(
                        f"BTC-{self._get_expiry_date(new_dte)}-{new_strike}-P",
                        position.size,
                        new_iv * market['spot'] * np.sqrt(new_dte/365) / 16
                    )
                
                # Update position
                position.strike = new_strike
                position.dte = new_dte
                position.iv = new_iv
                position.premium = new_position['avg_price']
                position.entry_time = time.time()
    
    def _check_stoplosses(self, market: Dict):
        """Check if any positions hit stoploss"""
        for position in self.positions:
            # Calculate current P&L
            current_price = self.exchange.get_option_price(
                f"BTC-{self._get_expiry_date()}-{position.strike}-{'C' if position.is_call else 'P'}"
            )
            pnl = (position.premium - current_price) * position.size * market['spot']
            
            # Check stoploss
            if pnl < -position.premium * self.config['stoploss_multiplier']:
                logger.warning(f"Stoploss triggered for {position.strike} "
                             f"{'call' if position.is_call else 'put'}")
                self.exchange.buy_to_close(position)
                self.positions.remove(position)
    
    # def _gamma_scalping_hedge(self, market: Dict,delta: float):
    #     """Execute gamma scalping hedge"""
    #     # Calculate portfolio Greeks
    #     greeks = self._calculate_greeks(market)
        
    #     # Check hedge threshold
    #     if abs(greeks.delta) > self.config['delta_threshold']:
    #         # Calculate required hedge
    #         hedge_size = -greeks.delta * self.config['hedge_notional']
    #         hedge_size = np.clip(hedge_size, -5, 5)  # Limit size
            
    #         # Execute hedge
    #         if hedge_size > 0:
    #             self.exchange.sell_futures(hedge_size)
    #         else:
    #             self.exchange.buy_futures(-hedge_size)
            
    #         # Update hedge position
    #         self.hedge_position += hedge_size
    #         self.hedge_count += 1
            
    #         # Log scalping profit
    #         price = market['spot']
    #         if (self.hedge_position > 0 and hedge_size < 0) or (self.hedge_position < 0 and hedge_size > 0):
    #             profit = abs(self.hedge_position) * (price - self.last_hedge_price)
    #             self.scalping_profits += profit
    #             logger.info(f"Scalping profit: ${profit:.2f}")
            
    #         self.last_hedge_price = price
    def _gamma_scalping_hedge(self, market: Dict, delta: float):
    """Execute gamma scalping hedge using jump-adjusted delta"""
    # Calculate portfolio Greeks (for gamma/theta tracking)
    greeks = self._calculate_greeks(market)
    
    # Check hedge threshold using the provided delta (already jump-adjusted)
    if abs(delta) > self.config['delta_threshold']:
        # Calculate required hedge
        hedge_size = -delta * self.config['hedge_notional']
        hedge_size = np.clip(hedge_size, -5, 5)  # Limit size
        
        # Execute hedge
        if hedge_size > 0:
            self.exchange.sell_futures(hedge_size)
        else:
            self.exchange.buy_futures(-hedge_size)
        
        # Update hedge position
        self.hedge_position += hedge_size
        self.hedge_count += 1
        
        # Log scalping profit if reversing position
        price = market['spot']
        if (self.hedge_position > 0 and hedge_size < 0) or (self.hedge_position < 0 and hedge_size > 0):
            profit = abs(self.hedge_position) * (price - self.last_hedge_price)
            self.scalping_profits += profit
            logger.info(f"Scalping profit: ${profit:.2f} (AdjDelta: {delta:.2f})")
        
        self.last_hedge_price = price
        
        # Log gamma exposure
        logger.debug(f"Hedge executed | Delta: {delta:.2f} -> Size: {hedge_size:.2f} BTC | "
                     f"Gamma: {greeks.gamma:.4f} | Theta: ${greeks.theta:.2f}/day")
    def _calculate_greeks(self, market: Dict) -> PortfolioGreeks:
        """Calculate portfolio Greek exposures"""
        greeks = PortfolioGreeks()
        
        for position in self.positions:
            # Calculate option Greeks (simplified BSM)
            S = market['spot']
            K = position.strike
            T = position.dte / 365
            iv = position.iv
            r = 0.0  # Crypto assumption
            
            d1 = (np.log(S/K) + (r + iv**2/2)*T) / (iv*np.sqrt(T))
            d2 = d1 - iv*np.sqrt(T)
            
            if position.is_call:
                delta = norm.cdf(d1)
                gamma = norm.pdf(d1) / (S * iv * np.sqrt(T))
                theta = - (S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)) - r * K * np.exp(-r*T) * norm.cdf(d2)
            else:
                delta = norm.cdf(d1) - 1
                gamma = norm.pdf(d1) / (S * iv * np.sqrt(T))
                theta = - (S * norm.pdf(d1) * iv) / (2 * np.sqrt(T)) + r * K * np.exp(-r*T) * norm.cdf(-d2)
            
            vega = S * norm.pdf(d1) * np.sqrt(T)
            
            # Aggregate Greeks
            greeks.delta += delta * position.size
            greeks.gamma += gamma * position.size
            greeks.theta += theta * position.size
            greeks.vega += vega * position.size
        
        # Add hedge position delta
        greeks.delta += self.hedge_position
        
        # Track IV-RV spread
        greeks.iv_rv_spread = market['iv_rv_spread']
        
        return greeks
    
    def _risk_checks_passed(self) -> bool:
        """Check all risk management constraints"""
        # Daily loss limit
        if self.daily_pnl < -self.max_daily_loss * self.account_equity:
            logger.error(f"Daily loss limit breached: ${self.daily_pnl:.2f}")
            return False
            
        # Position concentration
        total_notional = sum(
            pos.size * pos.strike * (2 if pos.is_call else 1)  # Rough notional estimate
            for pos in self.positions
        )
        if total_notional > self.account_equity * self.config['max_position_size']:
            logger.warning("Position size limit exceeded")
            return False
            
        return True

class MockExchangeAPI:
    """Simulated exchange interface for testing"""
    
    def get_spot_price(self) -> float:
        return 62000.0 + random.uniform(-1000, 1000)
    
    def get_iv_surface(self) -> Dict:
        return {'atm_14d': 0.75, 'atm_30d': 0.80}
    
    def get_funding_rate(self) -> float:
        return random.uniform(-0.0001, 0.0001)
    
    def get_recent_returns(self, period: str, lookback: int) -> np.array:
        return np.random.normal(0, 0.01, lookback)
    
    def get_hourly_move(self) -> float:
        return random.uniform(0, 0.15)
    
    def get_orderbook_depth(self) -> float:
        return random.uniform(10, 100)
    
    def sell_option(self, instrument: str, size: float, price: float) -> Dict:
        return {'avg_price': price, 'size': size}
    
    def buy_to_close(self, position, size: Optional[float] = None):
        pass
    
    def sell_futures(self, size: float):
        pass
    
    def buy_futures(self, size: float):
        pass
    
    def get_option_price(self, instrument: str) -> float:
        return random.uniform(0.01, 0.10) * 62000

# Example Usage
if __name__ == "__main__":
    exchange = MockExchangeAPI()
    strategy = GammaScalpingSystem(exchange)
    
    try:
        strategy.run_strategy_loop()
    except KeyboardInterrupt:
        print("\nStrategy stopped")
        print(f"Total scalping profits: ${strategy.scalping_profits:.2f}")
        print(f"Theta collected: ${strategy.theta_collected:.2f}")
        print(f"Hedge count: {strategy.hedge_count}")