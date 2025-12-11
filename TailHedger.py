import numpy as np
from scipy.stats import norm
from typing import Dict, List, Optional
import logging
from dataclasses import dataclass
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TailRiskSignal(Enum):
    NORMAL = 1
    ELEVATED = 2
    EXTREME = 3

@dataclass
class TailHedgePosition:
    instrument: str  # e.g., "SPX-10%-OTM-PUT"
    size: float
    cost: float
    expiry: str
    delta: float

class TailHedger:
    """
    Monitors tail risk indicators (skew, kurtosis, VIX) and dynamically buys OTM puts/calls.
    Dynamically hedges tail risk using OTM options and VIX futures
    """
    
    def __init__(self, exchange_api, config: Optional[Dict] = None):
        self.exchange = exchange_api
        self.config = config or self._default_config()
        self.positions = []
        
    def _default_config(self) -> Dict:
        return {
            'skew_threshold': 2.0,    # 25d put IV / 25d call IV
            'kurtosis_threshold': 5.0, # Excess kurtosis
            'vix_spike_threshold': 0.3, # 30% rise in VIX
            'hedge_notional': 0.05,   # 5% of portfolio
            'otm_percent': 0.10       # 10% OTM strikes
        }
    
    def run_monitoring(self, market_data: Dict) -> Optional[TailHedgePosition]:
        """
        Check tail risk signals and execute hedges if needed.
        Returns new position if created.
        """
        signal = self._assess_tail_risk(market_data)
        
        if signal == TailRiskSignal.NORMAL:
            return None
            
        elif signal == TailRiskSignal.ELEVATED:
            # Buy 10% OTM puts
            strike = market_data['spot'] * (1 - self.config['otm_percent'])
            put = self._buy_otm_put(strike, market_data)
            self.positions.append(put)
            return put
            
        elif signal == TailRiskSignal.EXTREME:
            # Buy 15% OTM puts + VIX calls
            strike = market_data['spot'] * 0.85
            put = self._buy_otm_put(strike, market_data)
            vix_call = self._buy_vix_call(market_data)
            self.positions.extend([put, vix_call])
            return put
    
    def _assess_tail_risk(self, market_data: Dict) -> TailRiskSignal:
        """
        Combine skew, kurtosis, and VIX to classify tail risk.
        """
        skew = market_data['25d_put_iv'] / market_data['25d_call_iv']
        kurtosis = market_data['kurtosis']
        vix_change = (market_data['vix'] - market_data['vix_20d_ma']) / market_data['vix_20d_ma']
        
        if (skew > self.config['skew_threshold'] or 
            kurtosis > self.config['kurtosis_threshold'] or
            vix_change > self.config['vix_spike_threshold']):
            return TailRiskSignal.EXTREME
        elif (skew > self.config['skew_threshold'] * 0.7 or
              vix_change > 0.15):
            return TailRiskSignal.ELEVATED
        else:
            return TailRiskSignal.NORMAL
    
    def _buy_otm_put(self, strike: float, market_data: Dict) -> TailHedgePosition:
        """Buy OTM put option."""
        instrument = f"SPX-{self._get_expiry_date()}-{strike}-P"
        premium = self.exchange.get_option_price(instrument)
        
        # Size based on portfolio notional
        size = self.config['hedge_notional'] / (premium * market_data['spot'])
        
        self.exchange.buy_option(instrument, size)
        return TailHedgePosition(
            instrument=instrument,
            size=size,
            cost=premium,
            expiry=self._get_expiry_date(),
            delta=self._calculate_delta(strike, market_data)
        )
    
    def _buy_vix_call(self, market_data: Dict) -> TailHedgePosition:
        """Buy VIX call option as volatility hedge."""
        strike = market_data['vix'] * 1.2  # 20% OTM
        instrument = f"VIX-{self._get_expiry_date()}-{strike}-C"
        premium = self.exchange.get_option_price(instrument)
        
        size = self.config['hedge_notional'] / premium
        
        self.exchange.buy_option(instrument, size)
        return TailHedgePosition(
            instrument=instrument,
            size=size,
            cost=premium,
            expiry=self._get_expiry_date(),
            delta=0.5  # Simplified
        )
    
    def _calculate_delta(self, strike: float, market_data: Dict) -> float:
        """Calculate delta for OTM put."""
        S = market_data['spot']
        K = strike
        T = market_data['dte'] / 365
        iv = market_data['iv']
        r = 0.01
        
        d1 = (np.log(S/K) + (r + iv**2/2)*T) / (iv*np.sqrt(T))
        return norm.cdf(d1) - 1  # Put delta
    
    def _get_expiry_date(self) -> str:
        """Get next monthly expiry (simplified)."""
        return "21JUN24"