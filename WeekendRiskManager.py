import time
from datetime import datetime, timedelta
from typing import Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WeekendRiskManager:
    """
    Mitigates weekend gap risk by:
    - Tightening delta bands before market close
    - Buying OTM options as protection
    - Reducing position sizes
    Handles pre-weekend hedging and gap risk
    """
    
    def __init__(self, exchange_api, config: Optional[Dict] = None):
        self.exchange = exchange_api
        self.config = config or self._default_config()
        
    def _default_config(self) -> Dict:
        return {
            'pre_weekend_hours': 6,      # Start adjustments 6h before close
            'delta_band_multiplier': 0.5, # Tighten delta thresholds by 50%
            'otm_hedge_size': 0.03,      # 3% of portfolio in OTM options
            'size_reduction': 0.3        # Reduce positions by 30%
        }
    
    def check_weekend_risk(self, market_data: Dict) -> Dict:
        """
        Returns adjustments for weekend risk:
        - New delta threshold
        - Position size scaling
        - Hedge recommendations
        """
        if not self._is_pre_weekend(market_data['timestamp']):
            return {
                'delta_threshold': None,
                'size_scaling': 1.0,
                'hedge_instruments': []
            }
        
        logger.info("Activating weekend risk protocols")
        return {
            'delta_threshold': 
                market_data['delta_threshold'] * self.config['delta_band_multiplier'],
            'size_scaling': 1 - self.config['size_reduction'],
            'hedge_instruments': self._get_weekend_hedges(market_data)
        }
    
    def _is_pre_weekend(self, timestamp: float) -> bool:
        """Check if current time is within pre-weekend window."""
        dt = datetime.fromtimestamp(timestamp)
        is_friday = dt.weekday() == 4  # 4 = Friday
        market_close_hour = 16  # 4 PM UTC
        
        return (
            is_friday and 
            dt.hour >= (market_close_hour - self.config['pre_weekend_hours'])
        )
    
    def _get_weekend_hedges(self, market_data: Dict) -> List[str]:
        """Return list of OTM options to buy for weekend protection."""
        spot = market_data['spot']
        otm_put = f"SPX-{self._next_monday()}-{spot * 0.95}-P"
        otm_call = f"SPX-{self._next_monday()}-{spot * 1.05}-C"
        
        # Size hedges based on config
        put_size = self.config['otm_hedge_size'] / 2 / market_data['put_price']
        call_size = self.config['otm_hedge_size'] / 2 / market_data['call_price']
        
        self.exchange.buy_option(otm_put, put_size)
        self.exchange.buy_option(otm_call, call_size)
        
        return [otm_put, otm_call]
    
    def _next_monday(self) -> str:
        """Get next Monday's date as string (e.g., '24JUN24')."""
        today = datetime.now()
        days_to_monday = (7 - today.weekday()) % 7
        next_monday = today + timedelta(days=days_to_monday)
        return next_monday.strftime('%d%b%y').upper()