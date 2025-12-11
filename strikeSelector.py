import numpy as np
from scipy.stats import norm
from typing import Tuple, Literal
from dataclasses import dataclass
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class MarketConditions:
    """Container for current market state"""
    spot: float
    iv: float  # implied volatility (0.8 for 80%)
    dte: int  # days to expiration
    iv_rank: float  # 0-1, percentile of IV over lookback period
    daily_move_pct: float = 0.0  # absolute daily price move
    funding_rate: float = 0.0  # current perpetual funding rate
    strategy: Literal['straddle', 'strangle'] = 'straddle'
    is_high_impact_event: bool = False  # e.g., FOMC, ETF decision

class StrikeSelector:
    """
    Adaptive strike selection engine for crypto options trading
    Handles BTC, ETH, SOL and other altcoins with market-specific logic
    """
    
    def __init__(self):
        # Asset-specific parameters
        self.asset_params = {
            'BTC': {
                'strike_interval': 500,
                'otm_multiplier': 0.1,
                'min_oi': 1_000_000,  # USD
                'max_spread': 0.02,  # 2%
                'min_strike_distance': 0.05  # 5% from spot
            },
            'ETH': {
                'strike_interval': 25,
                'otm_multiplier': 0.15,
                'min_oi': 500_000,
                'max_spread': 0.025,
                'min_strike_distance': 0.06
            },
            'SOL': {
                'strike_interval': 1,
                'otm_multiplier': 0.2,
                'min_oi': 250_000,
                'max_spread': 0.03,
                'min_strike_distance': 0.08
            },
            'DEFAULT': {
                'strike_interval': 0.5,
                'otm_multiplier': 0.25,
                'min_oi': 100_000,
                'max_spread': 0.05,
                'min_strike_distance': 0.10
            }
        }
        
        # Delta-based strike parameters
        self.delta_params = {
            'normal': 0.15,  # 15-delta for normal conditions
            'extreme': 0.10,  # 10-delta for extreme moves
            'event_risk': 0.12  # 12-delta during high-impact events
        }
        
        # Strike rounding precision
        self.rounding_precision = 2
    
    # def get_strikes(self, asset: str, market: MarketConditions) -> Tuple[float, float]:
    #     """
    #     Main entry point for strike selection
    #     Returns: (call_strike, put_strike)
    #     """
    #     params = self.asset_params.get(asset, self.asset_params['DEFAULT'])
        
    #     # Extreme market condition override
    #     if market.daily_move_pct > 0.10 or market.is_high_impact_event:
    #         target_delta = self._get_target_delta_for_conditions(market)
    #         call_strike = self._calculate_delta_strike(
    #             asset, market.spot, market.iv, market.dte, 
    #             target_delta, is_call=True, funding_rate=market.funding_rate
    #         )
    #         put_strike = self._calculate_delta_strike(
    #             asset, market.spot, market.iv, market.dte,
    #             target_delta, is_call=False, funding_rate=market.funding_rate
    #         )
            
    #         logger.info(f"Using delta-based strikes ({target_delta}Δ): "
    #                    f"Call={call_strike}, Put={put_strike}")
    #         return call_strike, put_strike
        
    #     # Calculate ATM strike
    #     atm_strike = self._calculate_atm_strike(asset, market.spot)
        
    #     # High IV regime - prefer ATM straddles
    #     if market.iv_rank > 0.7 and market.strategy == 'straddle':
    #         logger.info(f"High IV regime - selecting ATM straddle at {atm_strike}")
    #         return atm_strike, atm_strike
        
    #     # Normal conditions - OTM strangles
    #     call_strike, put_strike = self._calculate_otm_strikes(
    #         asset, atm_strike, market.spot, market.iv, market.dte
    #     )
        
    #     # Apply minimum distance safeguards
    #     call_strike = max(call_strike, market.spot * (1 + params['min_strike_distance'])
    #     put_strike = min(put_strike, market.spot * (1 - params['min_strike_distance']))
        
    #     logger.info(f"Normal regime - OTM strangles: "
    #                f"Call={call_strike}, Put={put_strike}")
        
    #     return call_strike, put_strike
    def get_strikes(self, asset: str, market: MarketConditions) -> Tuple[float, float]:
        """
        Enhanced strike selection with explicit regime handling
        """
        params = self.asset_params.get(asset, self.asset_params['DEFAULT'])
        
        # 1. Extreme Market Override (Delta-Based)
        if self._is_extreme_market(market):
            return self._get_delta_based_strikes(asset, market)
        
        # 2. IV-Regime Specific Selection
        if market.iv_rank > 0.7 and self._should_use_straddle(market):
            strikes = self._get_atm_straddle(asset, market.spot)
            logger.info(f"High IV regime - ATM straddle at {strikes}")
        else:
            strikes = self._get_otm_strangles(asset, market)
            logger.info(f"Normal regime - OTM strangles: {strikes}")
        
        # 3. Apply Tail Risk Adjustments
        strikes = self._apply_tail_risk_management(asset, market.spot, strikes, market.iv_rank)
        
        return strikes

    def _is_extreme_market(self, market: MarketConditions) -> bool:
        """Check for extreme conditions requiring delta-based strikes"""
        return (market.daily_move_pct > 0.10 or 
                market.is_high_impact_event or
                market.iv > 1.5)  # 150% IV cutoff

    def _should_use_straddle(self, market: MarketConditions) -> bool:
        """Determine if straddle is preferred over strangle"""
        return (market.strategy == 'straddle' and
                not market.is_high_impact_event and
                market.dte <= 21)  # Only use straddles for shorter DTE

    def _get_atm_straddle(self, asset: str, spot: float) -> Tuple[float, float]:
        """Get ATM strikes with liquidity validation"""
        atm_strike = self._calculate_atm_strike(asset, spot)
        return atm_strike, atm_strike

    def _get_otm_strangles(self, asset: str, market: MarketConditions) -> Tuple[float, float]:
        """Calculate OTM strangles with volatility-adjusted width"""
        params = self.asset_params.get(asset, self.asset_params['DEFAULT'])
        atm_strike = self._calculate_atm_strike(asset, market.spot)
        
        # Dynamic OTM distance based on IV rank
        iv_multiplier = np.clip(market.iv_rank * 1.5, 0.5, 2.0)
        otm_distance = (params['otm_multiplier'] * iv_multiplier * 
                       market.iv * market.spot * np.sqrt(market.dte/365))
        
        call_strike = self._round_to_strike_interval(asset, atm_strike + otm_distance)
        put_strike = self._round_to_strike_interval(asset, atm_strike - otm_distance)
        
        return call_strike, put_strike

    def _apply_tail_risk_management(self, asset: str, spot: float, 
                                  strikes: Tuple[float, float], iv_rank: float) -> Tuple[float, float]:
        """Enforce minimum distances and liquidity safeguards"""
        call_strike, put_strike = strikes
        params = self.asset_params.get(asset, self.asset_params['DEFAULT'])
        
        # Dynamic minimum distance (wider for high IV)
        min_distance_pct = params['min_strike_distance'] * (1 + iv_rank)
        min_distance = spot * min_distance_pct
        
        # Enforce call strike minimum
        if call_strike < spot + min_distance:
            new_call = spot + min_distance
            call_strike = self._round_to_strike_interval(asset, new_call)
            logger.warning(f"Adjusted call strike from {strikes[0]} to {call_strike} for tail risk")
        
        # Enforce put strike minimum
        if put_strike > spot - min_distance:
            new_put = spot - min_distance
            put_strike = self._round_to_strike_interval(asset, new_put)
            logger.warning(f"Adjusted put strike from {strikes[1]} to {put_strike} for tail risk")
        
        return call_strike, put_strike

    def _get_delta_based_strikes(self, asset: str, market: MarketConditions) -> Tuple[float, float]:
        """Get strikes based on delta probabilities for extreme markets"""
        target_delta = self._get_target_delta_for_conditions(market)
        
        call_strike = self._calculate_delta_strike(
            asset, market.spot, market.iv, market.dte,
            target_delta, is_call=True, funding_rate=market.funding_rate
        )
        put_strike = self._calculate_delta_strike(
            asset, market.spot, market.iv, market.dte,
            target_delta, is_call=False, funding_rate=market.funding_rate
        )
        
        # Additional widening during high impact events
        if market.is_high_impact_event:
            call_strike *= 1.02
            put_strike *= 0.98
        
        logger.info(f"Delta-based strikes ({target_delta}Δ): Call={call_strike}, Put={put_strike}")
        return call_strike, put_strike
    
    def _get_target_delta_for_conditions(self, market: MarketConditions) -> float:
        """Determine appropriate delta for current market conditions"""
        if market.is_high_impact_event:
            return self.delta_params['event_risk']
        if market.daily_move_pct > 0.15:
            return self.delta_params['extreme']
        return self.delta_params['normal']
    
    def _calculate_atm_strike(self, asset: str, spot: float) -> float:
        """Calculate at-the-money strike based on asset-specific intervals"""
        interval = self.asset_params.get(asset, self.asset_params['DEFAULT'])['strike_interval']
        return round(spot / interval) * interval
    
    def _calculate_otm_strikes(self, asset: str, atm_strike: float, 
                             spot: float, iv: float, dte: int) -> Tuple[float, float]:
        """Calculate out-of-the-money strangles"""
        params = self.asset_params.get(asset, self.asset_params['DEFAULT'])
        t = dte / 365  # time to expiration in years
        
        # Calculate OTM distance (volatility-adjusted)
        otm_distance = params['otm_multiplier'] * iv * spot * np.sqrt(t)
        
        # Calculate strikes
        call_strike = atm_strike + otm_distance
        put_strike = atm_strike - otm_distance
        
        # Round to appropriate intervals
        call_strike = self._round_to_strike_interval(asset, call_strike)
        put_strike = self._round_to_strike_interval(asset, put_strike)
        
        return call_strike, put_strike
    
    def _round_to_strike_interval(self, asset: str, strike: float) -> float:
        """Round strike to asset-specific interval"""
        interval = self.asset_params.get(asset, self.asset_params['DEFAULT'])['strike_interval']
        return round(strike / interval) * interval
    
    def _calculate_delta_strike(self, asset: str, spot: float, iv: float, 
                              dte: int, target_delta: float, 
                              is_call: bool, funding_rate: float = 0) -> float:
        """
        Calculate strike price for a given target delta using Black-Scholes inversion
        with crypto-specific adjustments
        
        Args:
            spot: Current spot price
            iv: Implied volatility (0.8 for 80%)
            dte: Days to expiration
            target_delta: Desired delta (0.15 for 15-delta)
            is_call: Whether calculating for call or put
            funding_rate: Current perpetual funding rate
            
        Returns:
            Strike price that gives the target delta
        """
        t = max(dte / 365, 1/365)  # time to expiration in years (min 1 day)
        
        # Calculate d1 for target delta
        if is_call:
            d1 = norm.ppf(target_delta)
        else:
            d1 = norm.ppf(1 - target_delta)
        
        # Crypto-specific adjustments
        # 1. Funding rate impact (carry cost)
        d1 += 0.05 * funding_rate * np.sqrt(t)
        
        # 2. Volatility smile adjustment (crypto tends to have steeper smiles)
        if iv > 1.0:  # For very high IV environments
            d1 *= 1.05
        
        # Solve for strike K
        try:
            K = spot * np.exp(-d1 * iv * np.sqrt(t) + (iv**2 / 2) * t)
        except FloatingPointError:
            logger.warning("Numerical instability in strike calculation")
            K = spot * (1 + (0.1 if is_call else -0.1))  # Fallback to 10% OTM
        
        # Round to appropriate strike interval
        K = self._round_to_strike_interval(asset, K)
        
        # Final validation
        if K <= 0:
            logger.error(f"Invalid strike calculated: {K}. Using fallback.")
            fallback_pct = 0.15 if is_call else -0.15
            K = spot * (1 + fallback_pct)
            K = self._round_to_strike_interval(asset, K)
        
        return K
    
    def validate_liquidity(self, asset: str, call_strike: float, 
                          put_strike: float, order_book: dict) -> bool:
        """
        Validate strike liquidity based on order book data
        
        Args:
            order_book: Dictionary containing:
                - 'call_bid_ask': (bid, ask) for call strike
                - 'put_bid_ask': (bid, ask) for put strike
                - 'call_oi': Open interest for call strike
                - 'put_oi': Open interest for put strike
                - 'call_depth': Order book depth in BTC
                - 'put_depth': Order book depth in BTC
                
        Returns:
            bool: True if strikes meet liquidity requirements
        """
        params = self.asset_params.get(asset, self.asset_params['DEFAULT'])
        
        # Calculate spreads
        call_bid, call_ask = order_book.get('call_bid_ask', (0, float('inf')))
        put_bid, put_ask = order_book.get('put_bid_ask', (0, float('inf')))
        
        call_spread = (call_ask - call_bid) / ((call_ask + call_bid)/2) if (call_ask + call_bid) > 0 else float('inf')
        put_spread = (put_ask - put_bid) / ((put_ask + put_bid)/2) if (put_ask + put_bid) > 0 else float('inf')
        
        # Check all conditions
        spread_ok = (call_spread <= params['max_spread'] and 
                    put_spread <= params['max_spread'])
        oi_ok = (order_book.get('call_oi', 0) >= params['min_oi'] and 
                order_book.get('put_oi', 0) >= params['min_oi'])
        depth_ok = (order_book.get('call_depth', 0) >= 2 and  # min 2 BTC
                   order_book.get('put_depth', 0) >= 2)
        
        if not all([spread_ok, oi_ok, depth_ok]):
            logger.warning(f"Liquidity check failed for {asset}. "
                         f"Spreads: Call={call_spread:.2%}, Put={put_spread:.2%}. "
                         f"OI: Call={order_book.get('call_oi', 0)}, Put={order_book.get('put_oi', 0)}. "
                         f"Depth: Call={order_book.get('call_depth', 0)}, Put={order_book.get('put_depth', 0)}")
            return False
        return True

# /* # Normal BTC market
# selector = StrikeSelector('BTC', spot=60000, iv=0.7, dte=14)
# call, put = selector.get_strike(iv_rank=0.8)  # Returns (60000, 60000) ATM straddle

# # ETH during 12% pump
# selector = StrikeSelector('ETH', spot=3500, iv=1.2, dte=7)
# call, put = selector.get_strike(iv_rank=0.6, daily_move_pct=0.12)
# # Returns delta-based strikes like (4200, 3100)

# # SOL altcoin
# selector = StrikeSelector('SOL', spot=120, iv=0.9, dte=21)
# call, put = selector.get_strike(iv_rank=0.5)  # Returns OTM strangle (e.g., 130, 110)*/