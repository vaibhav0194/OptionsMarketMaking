"""
unified_trader.py - Complete options trading system with strategy selection and advanced monitoring
"""
import time
import logging
from typing import Dict, List, Optional
from gammaScalping import GammaScalpingSystem
from hedgeArb import DeltaHedgingSystem
from strikeSelector import StrikeSelector
from Monitor import AdvancedOptionsTrader, RiskManagementSystem  # Import from Monitor.py

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UnifiedOptionsTrader:
    def __init__(self, exchange_api, config: Optional[Dict] = None):
        self.exchange = exchange_api
        self.config = config or self._default_config()
        
        # Initialize all components
        self.strike_selector = StrikeSelector(exchange_api)
        self.gamma_scalper = GammaScalpingSystem(exchange_api)
        self.delta_hedger = DeltaHedgingSystem(exchange_api)
        
        # Add monitoring system from Monitor.py
        self.risk_model = RiskManagementSystem()
        self.monitor = AdvancedOptionsTrader(exchange_api, self.risk_model)
        
        # Shared state
        self.market_state = None
        self.current_positions = []
        self.active_strategy = None  # 'gamma' or 'delta'
        self.performance_metrics = {
            'gamma_scalping_profits': 0.0,
            'delta_hedging_profits': 0.0,
            'total_theta': 0.0
        }

    def _default_config(self) -> Dict:
        return {
            'strategy_selection': {
                'iv_rv_threshold': 0.25,
                'volatility_threshold': 0.8,
                'gamma_preference_dte': 14,
                'delta_preference_dte': 30
            },
            'execution': {
                'poll_interval': 0.5,
                'warmup_period': 30
            },
            'monitoring': {
                'var_limit': 0.05,
                'max_position_size': 0.1,
                'health_check_interval': 60
            }
        }

    def run(self):
        """Main trading loop with integrated monitoring"""
        logger.info("Starting unified trading system with monitoring")
        
        # Warmup period
        time.sleep(self.config['execution']['warmup_period'])
        last_health_check = time.time()
        
        while True:
            try:
                cycle_start = time.time()
                
                # 1. Update market state
                self._update_market_state()
                
                # 2. Select strikes if no positions
                if not self.current_positions:
                    self._select_new_positions()
                
                # 3. Select strategy based on conditions
                self._select_strategy()
                
                # 4. Run selected strategy
                if self.active_strategy == 'gamma':
                    self._run_gamma_scalping()
                else:
                    self._run_delta_hedging()
                
                # 5. Monitor positions using Monitor.py system
                self._monitor_positions()
                
                # 6. Periodic health checks
                if time.time() - last_health_check > self.config['monitoring']['health_check_interval']:
                    self._health_check()
                    last_health_check = time.time()
                
                # Sleep control
                elapsed = time.time() - cycle_start
                sleep_time = max(0, self.config['execution']['poll_interval'] - elapsed)
                time.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Main loop error: {str(e)}")
                time.sleep(5)  # Recovery pause

    def _update_market_state(self):
        """Collect all market data and update components"""
        self.market_state = {
            'spot': self.exchange.get_spot_price(),
            'iv': self.exchange.get_implied_vol(),
            'rv': self.exchange.get_realized_vol(),
            'orderbook': self.exchange.get_order_book(),
            'vix': self.exchange.get_vix(),
            'funding': self.exchange.get_funding_rate(),
            'time': time.time()
        }
        
        # Update all subsystems
        self.gamma_scalper.update_market_state(self.market_state)
        self.delta_hedger.update_market_state(self.market_state)
        self.monitor._update_portfolio_state(self._convert_to_monitor_format(self.market_state))

    def _convert_to_monitor_format(self, market_state) -> MarketData:
        """Convert unified market state to Monitor.py's MarketData format"""
        return MarketData(
            spot=market_state['spot'],
            iv=market_state['iv'],
            rv=market_state['rv'],
            predicted_rv=self.monitor._predict_realized_vol(),
            funding_rate=market_state['funding'],
            order_book=market_state['orderbook'],
            gamma_risk=self.monitor._calculate_gamma_risk(),
            news_impact=self.monitor._check_news_events()
        )

    def _select_new_positions(self):
        """Select new positions using strike selector"""
        selected = self.strike_selector.select_strikes(self.market_state)
        
        if selected:
            self.current_positions = [
                self.exchange.enter_position(pos['instrument'], pos['size'])
                for pos in selected
            ]
            logger.info(f"Opened new positions: {self.current_positions}")
            
            # Initialize monitoring for new positions
            self._initialize_position_monitoring()

    def _initialize_position_monitoring(self):
        """Initialize monitoring system with new positions"""
        monitor_positions = []
        for pos in self.current_positions:
            monitor_positions.append(
                OptionPosition(
                    instrument=pos['instrument'],
                    size=pos['size'],
                    strike=pos['strike'],
                    is_call=pos['is_call'],
                    premium=pos['premium'],
                    iv=pos['iv'],
                    dte=pos['dte'],
                    entry_time=time.time(),
                    current_value=pos['premium']  # Initial value
                )
            )
        
        # Update monitor with new positions
        self.monitor.positions = monitor_positions

    def _select_strategy(self):
        """Determine which strategy to use based on market conditions"""
        iv_rv_spread = (self.market_state['iv'] - self.market_state['rv']) / self.market_state['iv']
        
        # Use Monitor.py's advanced decision making
        monitor_actions = self.monitor._determine_actions(
            self._convert_to_monitor_format(self.market_state)
        )
        
        # Strategy selection rules
        if PositionAction.CLOSE_POSITION in monitor_actions:
            self._close_all_positions()
            return
        
        if (iv_rv_spread > self.config['strategy_selection']['iv_rv_threshold'] and
            any(pos['dte'] <= self.config['strategy_selection']['gamma_preference_dte'] 
            for pos in self.current_positions)):
            self.active_strategy = 'gamma'
        elif self.market_state['vix'] > self.config['strategy_selection']['volatility_threshold']:
            self.active_strategy = 'delta'
        else:
            # Default based on Monitor.py's recommendation
            if PositionAction.ADJUST_HEDGE in monitor_actions:
                self.active_strategy = 'delta'
            else:
                self.active_strategy = 'gamma'
        
        logger.info(f"Selected strategy: {self.active_strategy}")

    def _run_gamma_scalping(self):
        """Execute gamma scalping strategy"""
        # Get monitoring recommendations first
        monitor_actions = self.monitor._determine_actions(
            self._convert_to_monitor_format(self.market_state))
        
        # Process critical actions
        if PositionAction.CLOSE_POSITION in monitor_actions:
            self._close_all_positions()
            return
        elif PositionAction.REDUCE_POSITION in monitor_actions:
            self._reduce_positions(0.5)
        
        # Run gamma scalping
        self.gamma_scalper.run_strategy_cycle(
            self.market_state,
            self.current_positions,
            self.performance_metrics
        )

    def _run_delta_hedging(self):
        """Execute delta hedging strategy"""
        # Get monitoring recommendations
        monitor_actions = self.monitor._determine_actions(
            self._convert_to_monitor_format(self.market_state))
        
        # Process critical actions
        if PositionAction.CLOSE_POSITION in monitor_actions:
            self._close_all_positions()
            return
        elif PositionAction.ADJUST_HEDGE in monitor_actions:
            # Let delta hedger handle this
            pass
        
        # Run delta hedging
        self.delta_hedger.run_hedging_cycle(
            self.market_state,
            self.current_positions,
            self.performance_metrics
        )

    def _monitor_positions(self):
        """Use Monitor.py to continuously monitor positions"""
        # Convert positions to Monitor.py format
        monitor_positions = []
        for pos in self.current_positions:
            monitor_positions.append(
                OptionPosition(
                    instrument=pos['instrument'],
                    size=pos['size'],
                    strike=pos['strike'],
                    is_call=pos['is_call'],
                    premium=pos['premium'],
                    iv=pos['iv'],
                    dte=pos['dte'],
                    entry_time=pos['entry_time'],
                    current_value=self.exchange.get_option_price(pos['instrument'])
                )
            )
        
        # Update monitor
        self.monitor.positions = monitor_positions
        market_data = self._convert_to_monitor_format(self.market_state)
        self.monitor._update_portfolio_state(market_data)
        
        # Check for alerts
        actions = self.monitor._determine_actions(market_data)
        if actions and actions[0] != PositionAction.HOLD:
            logger.info(f"Monitor alerts: {actions}")
            self._process_monitor_actions(actions, market_data)

    def _process_monitor_actions(self, actions: List[PositionAction], market_data: MarketData):
        """Handle monitoring system recommendations"""
        for action in actions:
            if action == PositionAction.CLOSE_POSITION:
                self._close_all_positions()
                break
            elif action == PositionAction.REDUCE_POSITION:
                self._reduce_positions(0.5)
            elif action == PositionAction.ROLL_POSITION:
                self._roll_positions(market_data)
            elif action == PositionAction.ADD_POSITION:
                self._add_position(market_data)

    def _health_check(self):
        """Comprehensive system health check"""
        # Check risk limits
        if self.risk_model.risk_limits_breached():
            logger.warning("Risk limits breached - reducing exposure")
            self._reduce_positions(0.5)
        
        # Check strategy performance
        self._evaluate_strategy_performance()
        
        # Check system resources
        self._check_system_health()

    def _evaluate_strategy_performance(self):
        """Evaluate and potentially switch strategies based on performance"""
        # Implementation would analyze recent performance metrics
        pass

    def _check_system_health(self):
        """Check technical system health"""
        # Implementation would monitor memory, latency, etc.
        pass

    def _close_all_positions(self):
        """Close all positions across all systems"""
        for position in self.current_positions:
            self.exchange.close_position(position)
        self.current_positions = []
        self.monitor.positions = []
        logger.info("Closed all positions")

    def _reduce_positions(self, fraction: float):
        """Reduce positions across all systems"""
        new_positions = []
        for position in self.current_positions:
            if random.random() < fraction:  # Simple implementation
                self.exchange.close_position(position)
            else:
                new_positions.append(position)
        
        self.current_positions = new_positions
        self.monitor.positions = [p for p in self.monitor.positions 
                                if p.instrument in [pos['instrument'] for pos in new_positions]]
        logger.info(f"Reduced positions by {fraction*100}%")

    def _roll_positions(self, market_data: MarketData):
        """Roll positions using Monitor.py's logic"""
        self.monitor._roll_positions(market_data)
        # Update our positions to match monitor's state
        self.current_positions = self._convert_monitor_positions()

    def _add_position(self, market_data: MarketData):
        """Add new position using Monitor.py's logic"""
        self.monitor._add_new_position(market_data)
        # Update our positions to match monitor's state
        self.current_positions = self._convert_monitor_positions()

    def _convert_monitor_positions(self) -> List[Dict]:
        """Convert Monitor.py positions to our format"""
        return [{
            'instrument': pos.instrument,
            'size': pos.size,
            'strike': pos.strike,
            'is_call': pos.is_call,
            'premium': pos.premium,
            'iv': pos.iv,
            'dte': pos.dte,
            'entry_time': pos.entry_time
        } for pos in self.monitor.positions]

if __name__ == "__main__":
    from exchangeAPI import ExchangeAPI
    exchange = ExchangeAPI()
    trader = UnifiedOptionsTrader(exchange)
    trader.run()