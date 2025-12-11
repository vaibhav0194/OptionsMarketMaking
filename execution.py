import time
import random
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import logging
import numpy as np
from collections import deque

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class OrderBookState:
    """Snapshot of current market liquidity"""
    bids: list[Tuple[float, float]]  # (price, quantity)
    asks: list[Tuple[float, float]]
    spread: float
    mid_price: float
    last_update: float  # timestamp

class OrderExecutionEngine:
    """
    Smart order routing system with tiered execution algorithms
    for crypto options and futures trading
    """
    
    def __init__(self, exchange_api, config: Optional[Dict] = None):
        self.exchange = exchange_api
        self.config = config or self._default_config()
        
        # State tracking
        self.order_history = deque(maxlen=1000)
        self.market_impact_history = []
        self.current_volume_profile = {}
        
        # Initialize algorithms
        self._init_algorithms()
    
    def _default_config(self) -> Dict:
        """Default execution parameters"""
        return {
            # Size thresholds (in BTC equivalent)
            'small_order_threshold': 2.0,
            'medium_order_threshold': 5.0,
            
            # Slicing parameters
            'slice_size': 0.5,  # BTC per slice
            'twap_duration': 15,  # seconds
            'vwap_lookback': 300,  # 5 minutes
            
            # Risk controls
            'max_slippage': 0.002,  # 0.2%
            'max_spread': 0.005,  # 0.5%
            'rate_limit': 50,  # requests per second
            
            # Dark pool parameters
            'dark_pool_allocation': 0.25,
            'dark_pool_timeout': 30,  # seconds
            
            # Asset-specific adjustments
            'asset_params': {
                'BTC': {'size_multiplier': 1.0},
                'ETH': {'size_multiplier': 1.2},
                'SOL': {'size_multiplier': 1.5}
            }
        }
    
    def _init_algorithms(self):
        """Initialize algorithm state trackers"""
        self.twap_slices = {}
        self.vwap_buckets = {}
        self.dark_pool_orders = {}
    
    def execute_order(self, 
                    instrument: str,
                    side: str,  # 'buy' or 'sell'
                    size: float,
                    order_type: str = 'smart',
                    urgency: str = 'normal') -> Dict:
        """
        Main execution entry point
        
        Args:
            instrument: Trading pair (e.g., 'BTC-28JUN24-60000-C')
            side: 'buy' or 'sell'
            size: Quantity in BTC/contract terms
            order_type: 'smart', 'market', 'limit', 'twap', 'vwap'
            urgency: 'normal', 'aggressive', 'passive'
            
        Returns:
            Execution report with fills and performance metrics
        """
        # Adjust size for asset type
        asset = self._get_asset_from_instrument(instrument)
        size = self._adjust_size_for_asset(asset, size)
        
        # Get current market state
        book = self._get_order_book(instrument)
        if not self._validate_market_conditions(book, side):
            return {'status': 'rejected', 'reason': 'poor_market_conditions'}
        
        # Select execution algorithm
        if order_type == 'smart':
            return self._smart_router(instrument, side, size, book, urgency)
        elif order_type == 'market':
            return self._execute_market(instrument, side, size)
        elif order_type == 'twap':
            return self._execute_twap(instrument, side, size)
        elif order_type == 'vwap':
            return self._execute_vwap(instrument, side, size)
        else:
            raise ValueError(f"Unknown order type: {order_type}")
    
    def _smart_router(self, 
                     instrument: str,
                     side: str,
                     size: float,
                     book: OrderBookState,
                     urgency: str) -> Dict:
        """
        Intelligent order routing based on size and market conditions
        """
        # Check for immediate fill opportunity
        if size <= self.config['small_order_threshold']:
            if self._can_fill_immediately(book, side, size):
                return self._execute_immediate(instrument, side, size)
        
        # Tiered execution logic
        if size <= self.config['small_order_threshold']:
            return self._execute_immediate(instrument, side, size)
        elif size <= self.config['medium_order_threshold']:
            return self._execute_twap(instrument, side, size, urgency)
        else:
            return self._execute_hybrid(instrument, side, size)
    
    def _execute_immediate(self,
                         instrument: str,
                         side: str,
                         size: float) -> Dict:
        """
        Immediate execution with fill-or-kill
        """
        try:
            # Check current spread
            book = self._get_order_book(instrument)
            if book.spread > self.config['max_spread']:
                return {'status': 'rejected', 'reason': 'wide_spread'}
            
            # Execute with tight limits
            order = self.exchange.create_order(
                instrument=instrument,
                side=side,
                amount=size,
                type='market',
                params={
                    'time_in_force': 'FOK',
                    'price_limit': self._get_price_limit(book, side)
                }
            )
            
            # Log execution
            self._log_execution(order)
            return self._generate_report(order)
            
        except Exception as e:
            logger.error(f"Immediate execution failed: {str(e)}")
            return {'status': 'failed', 'error': str(e)}
    
    def _execute_twap(self,
                    instrument: str,
                    side: str,
                    size: float,
                    urgency: str = 'normal') -> Dict:
        """
        Time-Weighted Average Price execution
        """
        start_time = time.time()
        duration = self.config['twap_duration']
        slice_size = min(self.config['slice_size'], size / 5)
        slices = max(2, int(size / slice_size))
        interval = duration / slices
        
        # Adjust for urgency
        if urgency == 'aggressive':
            interval *= 0.7  # 30% faster
        elif urgency == 'passive':
            interval *= 1.5  # 50% slower
        
        # Initialize tracking
        total_filled = 0
        fills = []
        remaining = size
        
        try:
            for i in range(slices):
                # Calculate next slice
                slice_amount = min(slice_size, remaining)
                if slice_amount <= 0:
                    break
                
                # Get current market
                book = self._get_order_book(instrument)
                
                # Execute slice
                order = self.exchange.create_order(
                    instrument=instrument,
                    side=side,
                    amount=slice_amount,
                    type='limit',
                    price=self._get_slice_price(book, side),
                    params={'post_only': True}
                )
                
                # Monitor fill
                fill_report = self._monitor_order(order, timeout=interval)
                fills.append(fill_report)
                filled = fill_report.get('filled', 0)
                total_filled += filled
                remaining = size - total_filled
                
                # Adjust next slice if needed
                if remaining > 0:
                    slice_size = min(slice_size, remaining / (slices - i - 1))
                
                # Rate limit control
                time.sleep(max(0, interval - (time.time() - start_time - i*interval)))
            
            # Generate final report
            return self._aggregate_fills(fills)
            
        except Exception as e:
            logger.error(f"TWAP execution failed: {str(e)}")
            return {'status': 'partial', 'filled': total_filled, 'error': str(e)}
    
    def _execute_vwap(self,
                    instrument: str,
                    side: str,
                    size: float) -> Dict:
        """
        Volume-Weighted Average Price execution
        """
        # Get historical volume profile
        volume_profile = self._get_volume_profile(instrument)
        if not volume_profile:
            logger.warning("Falling back to TWAP - no volume profile")
            return self._execute_twap(instrument, side, size)
        
        # Calculate target buckets
        buckets = self._calculate_vwap_buckets(size, volume_profile)
        total_filled = 0
        fills = []
        
        try:
            for timestamp, target in buckets.items():
                # Execute for this time bucket
                book = self._get_order_book(instrument)
                order = self.exchange.create_order(
                    instrument=instrument,
                    side=side,
                    amount=target['amount'],
                    type='limit',
                    price=target['price'],
                    params={'time_in_force': 'IOC'}
                )
                
                # Track fills
                fill_report = self._monitor_order(order, timeout=1.0)
                fills.append(fill_report)
                total_filled += fill_report.get('filled', 0)
                
                # Early completion
                if total_filled >= size * 0.95:
                    break
            
            return self._aggregate_fills(fills)
            
        except Exception as e:
            logger.error(f"VWAP execution failed: {str(e)}")
            return {'status': 'partial', 'filled': total_filled, 'error': str(e)}
    
    def _execute_hybrid(self,
                      instrument: str,
                      side: str,
                      size: float) -> Dict:
        """
        Hybrid VWAP + Dark Pool execution
        """
        # Primary VWAP execution
        vwap_size = size * (1 - self.config['dark_pool_allocation'])
        vwap_report = self._execute_vwap(instrument, side, vwap_size)
        
        # Dark Pool execution
        dark_size = size - vwap_report.get('filled', 0)
        dark_report = self._execute_dark_pool(instrument, side, dark_size)
        
        # Combine results
        return self._combine_reports(vwap_report, dark_report)
    
    def _execute_dark_pool(self,
                         instrument: str,
                         side: str,
                         size: float) -> Dict:
        """
        Execute via non-displayed liquidity sources
        """
        # Try exchange's hidden order book first
        try:
            order = self.exchange.create_order(
                instrument=instrument,
                side=side,
                amount=size,
                type='hidden_limit',
                price=self._get_mid_price(instrument),
                params={'hidden': True}
            )
            return self._monitor_order(order, self.config['dark_pool_timeout'])
        except Exception as e:
            logger.warning(f"Exchange dark pool failed: {str(e)}")
        
        # Fallback to OTC desks
        otc_result = self._try_otc_venues(instrument, side, size)
        if otc_result:
            return otc_result
        
        # Final fallback to TWAP
        logger.info("Dark pool failed - falling back to TWAP")
        return self._execute_twap(instrument, side, size, urgency='passive')
    
    # ==============
    # Helper Methods
    # ==============
    
    def _get_order_book(self, instrument: str) -> OrderBookState:
        """Get current order book with caching"""
        # Implementation would use exchange API
        return OrderBookState(
            bids=[(60000, 2.5), (59950, 3.1)],
            asks=[(60050, 1.8), (60100, 2.3)],
            spread=0.0008,
            mid_price=60025,
            last_update=time.time()
        )
    
    def _validate_market_conditions(self, 
                                  book: OrderBookState,
                                  side: str) -> bool:
        """Check if market conditions are suitable for execution"""
        if book.spread > self.config['max_spread']:
            logger.warning(f"Spread {book.spread} exceeds maximum")
            return False
        
        # Check liquidity on target side
        liquidity = book.asks if side == 'buy' else book.bids
        if not liquidity or liquidity[0][1] < 0.1:  # min 0.1 BTC at top
            logger.warning("Insufficient liquidity at top of book")
            return False
        
        return True
    
    def _can_fill_immediately(self,
                             book: OrderBookState,
                             side: str,
                             size: float) -> bool:
        """Check if immediate fill is possible"""
        levels = book.asks if side == 'buy' else book.bids
        cumulative = 0
        for price, amount in levels:
            cumulative += amount
            if cumulative >= size:
                return True
            if price > levels[0][0] * (1 + self.config['max_slippage']):
                return False
        return False
    
    def _get_price_limit(self,
                       book: OrderBookState,
                       side: str) -> float:
        """Get price limit based on current book"""
        if side == 'buy':
            return book.asks[0][0] * (1 + self.config['max_slippage'])
        else:
            return book.bids[0][0] * (1 - self.config['max_slippage'])
    
    def _get_slice_price(self,
                        book: OrderBookState,
                        side: str) -> float:
        """Get limit price for TWAP slice"""
        # Implementation would use more sophisticated logic
        if side == 'buy':
            return book.asks[0][0] * 0.999  # 0.1% below best ask
        else:
            return book.bids[0][0] * 1.001  # 0.1% above best bid
    
    def _get_volume_profile(self,
                          instrument: str) -> Dict:
        """Get historical volume profile for VWAP"""
        # Implementation would use real data
        return {
            int(time.time() + i): {'volume': random.uniform(10, 50), 'price': 60000 + i*10}
            for i in range(20)
        }
    
    def _calculate_vwap_buckets(self,
                              size: float,
                              volume_profile: Dict) -> Dict:
        """Calculate target execution buckets for VWAP"""
        total_volume = sum(v['volume'] for v in volume_profile.values())
        buckets = {}
        
        for timestamp, data in volume_profile.items():
            allocation = size * (data['volume'] / total_volume)
            buckets[timestamp] = {
                'amount': allocation,
                'price': data['price']
            }
        
        return buckets
    
    def _monitor_order(self,
                      order: Dict,
                      timeout: float) -> Dict:
        """Monitor order execution until filled or timeout"""
        start = time.time()
        while time.time() - start < timeout:
            order_status = self.exchange.fetch_order(order['id'])
            if order_status['filled'] >= order_status['amount'] * 0.95:
                return order_status
            time.sleep(0.1)
        
        # Cancel any remaining
        try:
            self.exchange.cancel_order(order['id'])
        except:
            pass
        
        return order_status
    
    def _aggregate_fills(self, fills: list) -> Dict:
        """Combine multiple fill reports into one"""
        total_filled = sum(f.get('filled', 0) for f in fills)
        avg_price = sum(f.get('price', 0)*f.get('filled', 0) for f in fills) / total_filled
        return {
            'status': 'filled' if total_filled > 0 else 'rejected',
            'filled': total_filled,
            'average_price': avg_price,
            'individual_fills': fills
        }
    
    def _combine_reports(self, *reports) -> Dict:
        """Combine multiple execution reports"""
        combined = {
            'status': 'filled',
            'filled': 0,
            'average_price': 0,
            'components': []
        }
        
        total_size = 0
        for report in reports:
            combined['filled'] += report.get('filled', 0)
            combined['average_price'] += report.get('average_price', 0) * report.get('filled', 0)
            total_size += report.get('filled', 0)
            combined['components'].append(report)
            
            if report.get('status') != 'filled':
                combined['status'] = 'partial'
        
        if total_size > 0:
            combined['average_price'] /= total_size
        else:
            combined['status'] = 'rejected'
        
        return combined
    
    def _get_asset_from_instrument(self, instrument: str) -> str:
        """Extract base asset from instrument symbol"""
        return instrument.split('-')[0]
    
    def _adjust_size_for_asset(self, asset: str, size: float) -> float:
        """Adjust size based on asset liquidity characteristics"""
        multiplier = self.config['asset_params'].get(asset, {}).get('size_multiplier', 1.0)
        return size * multiplier
    
    def _get_mid_price(self, instrument: str) -> float:
        """Get current mid price"""
        book = self._get_order_book(instrument)
        return book.mid_price
    
    def _log_execution(self, order: Dict):
        """Record execution details"""
        self.order_history.append({
            'time': time.time(),
            'instrument': order['symbol'],
            'side': order['side'],
            'amount': order['amount'],
            'filled': order.get('filled', 0),
            'price': order.get('price'),
            'type': order['type']
        })