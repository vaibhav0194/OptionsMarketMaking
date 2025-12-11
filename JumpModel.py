import numpy as np
from scipy.stats import poisson
from typing import Dict, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class JumpDiffusionHedger:
    """
    Enhances delta hedging by incorporating jump risk via:
    - Merton jump-diffusion model
    - Poisson process for jump timing
    - Adaptive hedging thresholds
    Models price jumps and adjusts delta hedging for discontinuities
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or self._default_config()
        self.jump_intensity = 0.05  # Avg. jumps per year
        self.jump_size_std = 0.10   # 10% jump volatility
        
    def _default_config(self) -> Dict:
        return {
            'jump_threshold': 0.02,  # 2% prob of jump in next day
            'hedge_multiplier': 1.5, # Increase hedge if jump likely
            'min_jump_size': 0.03    # 3% minimum jump size
        }
    
    def adjust_hedge_for_jumps(self, market_data: Dict, current_delta: float) -> float:
        """
        Returns adjusted delta hedge accounting for jump risk.
        """
        jump_prob = self._calculate_jump_probability(market_data)
        expected_jump = self._estimate_jump_size()
        
        if jump_prob > self.config['jump_threshold']:
            logger.warning(f"Jump risk elevated ({jump_prob:.1%} prob)")
            # Over-hedge proportional to jump risk
            adjustment = 1 + (jump_prob * self.config['hedge_multiplier'])
            return current_delta * adjustment
        return current_delta
    
    def _calculate_jump_probability(self, market_data: Dict) -> float:
        """
        Estimate probability of a jump in the next hedging interval.
        Uses:
        - Historical jump frequency
        - VIX term structure
        - Recent volatility clusters
        """
        # Base intensity (Poisson process)
        prob = 1 - np.exp(-self.jump_intensity * market_data['hedge_interval_days'])
        
        # Adjust for volatility regime
        if market_data['vix'] > 30:
            prob *= 1.5
        if market_data['rv_10d'] > market_data['rv_90d'] * 1.2:
            prob *= 1.3
            
        return min(prob, 0.5)  # Cap at 50%
    
    def _estimate_jump_size(self) -> float:
        """
        Simulate jump size from lognormal distribution.
        """
        return max(
            np.random.lognormal(mean=0, sigma=self.jump_size_std),
            self.config['min_jump_size']
        )
    
    def simulate_jump_impact(self, portfolio_greeks: Dict) -> Dict:
        """
        Stress-test portfolio against simulated jumps.
        Returns { 'p&l_impact': ..., 'new_delta': ... }
        """
        jump_size = self._estimate_jump_size()
        direction = np.random.choice([-1, 1])  # Random up/down
        
        # Delta impact
        delta_change = portfolio_greeks['gamma'] * jump_size * direction
        new_delta = portfolio_greeks['delta'] + delta_change
        
        # P&L impact (Taylor expansion)
        pnl_impact = (
            portfolio_greeks['delta'] * jump_size * direction +
            0.5 * portfolio_greeks['gamma'] * (jump_size ** 2)
        )
        
        return {
            'jump_size': jump_size * direction,
            'pnl_impact': pnl_impact,
            'new_delta': new_delta
        }