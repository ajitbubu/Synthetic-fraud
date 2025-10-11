"""
Device fingerprinting module for fraud detection.
Captures and analyzes device characteristics to create unique fingerprints.
"""
import hashlib
import json
import platform
import uuid
from typing import Dict, Any, Optional, List, Tuple
import re
import socket
import struct
import subprocess
import sys
import time
from datetime import datetime
import random

import dns.resolver
import pycountry
import tldextract
from user_agents import parse


class DeviceFingerprinter:
    """
    Captures and analyzes device characteristics to create a unique fingerprint.
    Implements various fingerprinting techniques while respecting privacy.
    """
    
    def __init__(self, request_headers: Dict[str, str] = None, 
                 remote_addr: str = None, http_user_agent: str = None):
        """Initialize the device fingerprinter.
        
        Args:
            request_headers: Dictionary of HTTP request headers
            remote_addr: Client's IP address
            http_user_agent: User-Agent string
        """
        self.request_headers = request_headers or {}
        self.remote_addr = remote_addr or self._get_client_ip()
        self.user_agent = http_user_agent or self.request_headers.get('User-Agent', '')
        self.user_agent_parsed = parse(self.user_agent)
        
        # Initialize fingerprint components
        self.fingerprint_components = {}
        self.fingerprint_hash = None
        self.risk_score = 0.0
        self.risk_factors = []
        
        # Cache for expensive operations
        self._cache = {}
    
    def generate_fingerprint(self) -> Dict[str, Any]:
        """Generate a comprehensive device fingerprint.
        
        Returns:
            Dictionary containing fingerprint components and risk assessment
        """
        # 1. Basic device and browser information
        self._collect_basic_info()
        
        # 2. Network information
        self._collect_network_info()
        
        # 3. Browser capabilities
        self._collect_browser_capabilities()
        
        # 4. Screen and display properties
        self._collect_display_info()
        
        # 5. Time and localization
        self._collect_localization_info()
        
        # 6. Advanced fingerprinting techniques
        self._collect_advanced_fingerprints()
        
        # 7. Calculate final fingerprint hash
        self._calculate_fingerprint_hash()
        
        # 8. Assess risk based on fingerprint
        self._assess_risk()
        
        return {
            'fingerprint': self.fingerprint_hash,
            'components': self.fingerprint_components,
            'risk_score': self.risk_score,
            'risk_factors': self.risk_factors,
            'is_suspicious': self.risk_score > 0.7,
            'timestamp': datetime.utcnow().isoformat()
        }
    
    def _collect_basic_info(self) -> None:
        """Collect basic device and browser information."""
        ua = self.user_agent_parsed
        
        self.fingerprint_components.update({
            'user_agent': self.user_agent,
            'browser': {
                'family': ua.browser.family,
                'version': ua.browser.version_string,
                'language': self.request_headers.get('Accept-Language', '')
            },
            'os': {
                'family': ua.os.family,
                'version': getattr(ua.os, 'version_string', '')
            },
            'device': {
                'family': ua.device.family,
                'brand': ua.device.brand,
                'model': ua.device.model,
                'is_mobile': ua.is_mobile,
                'is_tablet': ua.is_tablet,
                'is_pc': ua.is_pc,
                'is_bot': ua.is_bot
            },
            'platform': {
                'system': platform.system(),
                'release': platform.release(),
                'version': platform.version(),
                'machine': platform.machine(),
                'processor': platform.processor()
            }
        })
    
    def _collect_network_info(self) -> None:
        """Collect network-related information."""
        ip_info = self._get_ip_info(self.remote_addr)
        
        self.fingerprint_components.update({
            'network': {
                'ip_address': self.remote_addr,
                'hostname': self._get_hostname(self.remote_addr),
                'asn': ip_info.get('asn', ''),
                'organization': ip_info.get('org', ''),
                'country': ip_info.get('country', ''),
                'city': ip_info.get('city', ''),
                'timezone': ip_info.get('timezone', ''),
                'is_vpn': self._is_vpn_or_proxy(ip_info),
                'is_tor': self._is_tor_node(self.remote_addr),
                'is_datacenter': self._is_datacenter_ip(self.remote_addr),
                'is_cloud_provider': self._is_cloud_provider(ip_info)
            },
            'http_headers': {
                'accept': self.request_headers.get('Accept', ''),
                'accept_encoding': self.request_headers.get('Accept-Encoding', ''),
                'accept_language': self.request_headers.get('Accept-Language', ''),
                'connection': self.request_headers.get('Connection', ''),
                'dnt': self.request_headers.get('DNT', ''),
                'upgrade_insecure_requests': self.request_headers.get('Upgrade-Insecure-Requests', ''),
                'x_forwarded_for': self.request_headers.get('X-Forwarded-For', ''),
                'x_real_ip': self.request_headers.get('X-Real-IP', '')
            }
        })
    
    def _collect_browser_capabilities(self) -> None:
        """Collect browser capabilities and features."""
        # This would be populated by client-side JavaScript in a real implementation
        # For server-side, we'll use what we can from headers
        
        # Check for common automation/headless browser indicators
        is_headless = False
        headless_indicators = []
        
        # Common headless browser user agent strings
        headless_ua_indicators = [
            'HeadlessChrome', 'PhantomJS', 'Nightmare', 'Selenium', 'Puppeteer',
            'Playwright', 'Electron', 'Cypress', 'WebDriver', 'Spider', 'bot',
            'crawler', 'monitor', 'scraper', 'scan', 'screenshot', 'checker'
        ]
        
        if any(indicator in self.user_agent for indicator in headless_ua_indicators):
            is_headless = True
            headless_indicators.append('suspicious_user_agent')
        
        # Check for missing or unusual headers
        if not self.request_headers.get('Accept'):
            headless_indicators.append('missing_accept_header')
            
        if not self.request_headers.get('Accept-Language'):
            headless_indicators.append('missing_accept_language')
        
        self.fingerprint_components.update({
            'browser_capabilities': {
                'cookies_enabled': 'cookie' in self.request_headers.get('Cookie', ''),
                'javascript_enabled': True,  # Would be set by client-side JS
                'local_storage': True,  # Would be set by client-side JS
                'session_storage': True,  # Would be set by client-side JS
                'do_not_track': self.request_headers.get('DNT') == '1',
                'timezone_offset': self._get_timezone_offset(),
                'screen_resolution': self.request_headers.get('X-Screen-Resolution'),
                'color_depth': self.request_headers.get('X-Color-Depth'),
                'pixel_ratio': self.request_headers.get('X-Device-Pixel-Ratio'),
                'touch_support': self.request_headers.get('X-Touch-Support'),
                'hardware_concurrency': self.request_headers.get('X-Hardware-Concurrency'),
                'device_memory': self.request_headers.get('X-Device-Memory'),
                'is_headless': is_headless,
                'headless_indicators': headless_indicators
            }
        })
    
    def _collect_display_info(self) -> None:
        """Collect display and screen information."""
        # In a real implementation, this would come from client-side JavaScript
        # Here we'll use what we can from headers
        
        screen_res = self.request_headers.get('X-Screen-Resolution', '0x0')
        color_depth = self.request_headers.get('X-Color-Depth', '24')
        
        try:
            width, height = map(int, screen_res.split('x'))
        except (ValueError, AttributeError):
            width, height = 0, 0
        
        self.fingerprint_components.update({
            'display': {
                'screen_resolution': f"{width}x{height}",
                'available_resolution': screen_res,  # Would be different in JS
                'color_depth': int(color_depth) if color_depth.isdigit() else 24,
                'pixel_ratio': float(self.request_headers.get('X-Device-Pixel-Ratio', '1')),
                'orientation': self.request_headers.get('X-Orientation', 'landscape-primary'),
                'device_pixel_ratio': float(self.request_headers.get('X-Device-Pixel-Ratio', '1')),
                'inner_width': width,
                'inner_height': height,
                'outer_width': width,
                'outer_height': height
            }
        })
    
    def _collect_localization_info(self) -> None:
        """Collect timezone and localization information."""
        timezone = self.request_headers.get('X-Timezone') or 'UTC'
        language = self.request_headers.get('Accept-Language', 'en-US,en;q=0.9').split(',')[0]
        
        # Try to get country from language code
        country_code = language.split('-')[-1].upper() if '-' in language else ''
        country_name = ''
        
        try:
            country = pycountry.countries.get(alpha_2=country_code)
            if country:
                country_name = country.name
        except (KeyError, LookupError):
            pass
        
        self.fingerprint_components.update({
            'localization': {
                'timezone': timezone,
                'language': language,
                'country_code': country_code,
                'country_name': country_name,
                'locale': self.request_headers.get('Accept-Language', ''),
                'date_format': self._detect_date_format(),
                'number_format': self._detect_number_format()
            }
        })
    
    def _collect_advanced_fingerprints(self) -> None:
        """Collect advanced fingerprinting data (would be client-side in real implementation)."""
        # These would be populated by client-side JavaScript in a real implementation
        # For server-side, we'll include placeholders
        
        self.fingerprint_components.update({
            'advanced_fingerprinting': {
                'canvas': self._generate_canvas_fingerprint(),
                'webgl': self._generate_webgl_fingerprint(),
                'audio_context': self._generate_audio_fingerprint(),
                'fonts': [],  # Would be populated by client-side JS
                'plugins': [],  # Would be populated by client-side JS
                'touch_support': self._detect_touch_support(),
                'hardware': {
                    'concurrency': int(self.request_headers.get('X-Hardware-Concurrency', '4')),
                    'device_memory': int(self.request_headers.get('X-Device-Memory', '4')),
                    'cpu_cores': self._detect_cpu_cores(),
                    'gpu': self._detect_gpu_info()
                },
                'battery': self._get_battery_info(),
                'connection': self._get_connection_info(),
                'storage': self._get_storage_info()
            }
        })
    
    def _calculate_fingerprint_hash(self) -> None:
        """Calculate a unique hash of the fingerprint components."""
        # Create a stable JSON string representation
        fingerprint_str = json.dumps(
            self.fingerprint_components, 
            sort_keys=True, 
            default=str
        )
        
        # Generate a SHA-256 hash of the fingerprint
        self.fingerprint_hash = hashlib.sha256(fingerprint_str.encode('utf-8')).hexdigest()
    
    def _assess_risk(self) -> None:
        """Assess risk based on fingerprint characteristics."""
        risk_factors = []
        
        # 1. Check for known bots and crawlers
        if self.user_agent_parsed.is_bot:
            risk_factors.append(('known_bot', 0.8))
        
        # 2. Check for headless browsers
        if self.fingerprint_components.get('browser_capabilities', {}).get('is_headless', False):
            risk_factors.append(('headless_browser', 0.9))
        
        # 3. Check for VPN/Proxy/Tor
        network = self.fingerprint_components.get('network', {})
        if network.get('is_vpn', False):
            risk_factors.append(('vpn_proxy_detected', 0.7))
        if network.get('is_tor', False):
            risk_factors.append(('tor_network', 0.8))
        
        # 4. Check for data center IPs
        if network.get('is_datacenter', False):
            risk_factors.append(('datacenter_ip', 0.6))
        
        # 5. Check for browser/OS inconsistencies
        browser = self.fingerprint_components.get('browser', {})
        os_info = self.fingerprint_components.get('os', {})
        
        # Example: Chrome on Windows but with Linux-like user agent
        if ('chrome' in browser.get('family', '').lower() and 
            'windows' in self.user_agent.lower() and 
            'linux' in os_info.get('family', '').lower()):
            risk_factors.append(('browser_os_mismatch', 0.7))
        
        # 6. Check for missing or suspicious headers
        headers = self.fingerprint_components.get('http_headers', {})
        if not headers.get('accept_language'):
            risk_factors.append(('missing_accept_language', 0.4))
        
        # 7. Check for automation tools
        automation_indicators = ['selenium', 'puppeteer', 'playwright', 'cypress']
        if any(indicator in self.user_agent.lower() for indicator in automation_indicators):
            risk_factors.append(('automation_tool_detected', 0.9))
        
        # 8. Check for browser extensions that might be used for automation
        if 'webdriver' in self.user_agent.lower():
            risk_factors.append(('webdriver_detected', 0.8))
        
        # Calculate overall risk score (0-1)
        if risk_factors:
            total_weight = sum(weight for _, weight in risk_factors)
            self.risk_score = min(1.0, sum(score * weight for score, weight in risk_factors) / total_weight)
        else:
            self.risk_score = 0.0
        
        self.risk_factors = [factor[0] for factor in risk_factors]
    
    # ===== Helper Methods =====
    
    def _get_client_ip(self) -> str:
        """Get the client's IP address from request headers."""
        # Check for forwarded headers (common in proxy setups)
        for header in ('X-Forwarded-For', 'X-Real-IP', 'Proxy-Client-IP', 'WL-Proxy-Client-IP'):
            if header in self.request_headers:
                # X-Forwarded-For can contain multiple IPs, take the first one
                ip = self.request_headers[header].split(',')[0].strip()
                if ip:
                    return ip
        
        # Fall back to remote address
        return self.remote_addr or '127.0.0.1'
    
    def _get_hostname(self, ip_address: str) -> str:
        """Resolve IP address to hostname."""
        if not ip_address or ip_address == '127.0.0.1':
            return 'localhost'
        
        try:
            return socket.gethostbyaddr(ip_address)[0]
        except (socket.herror, socket.gaierror):
            return ''
    
    def _get_ip_info(self, ip_address: str) -> Dict[str, str]:
        """Get information about an IP address (ASN, organization, etc.)."""
        # In a real implementation, this would query a service like ipinfo.io, MaxMind, etc.
        # For this example, we'll return a placeholder
        return {
            'ip': ip_address,
            'hostname': self._get_hostname(ip_address),
            'asn': 'AS' + str(random.randint(1000, 99999)),
            'org': 'Example ISP',
            'country': 'US',
            'region': 'California',
            'city': 'San Francisco',
            'timezone': 'America/Los_Angeles'
        }
    
    def _is_vpn_or_proxy(self, ip_info: Dict[str, str]) -> bool:
        """Check if the IP is associated with a VPN or proxy."""
        # In a real implementation, this would check against known VPN/proxy IP ranges
        # or use a service like ipinfo.io/vpn-detection
        vpn_indicators = ['vpn', 'proxy', 'tor', 'anonymizer', 'anonymizing', 'anonymous']
        org = ip_info.get('org', '').lower()
        return any(indicator in org for indicator in vpn_indicators)
    
    def _is_tor_node(self, ip_address: str) -> bool:
        """Check if the IP is a known Tor exit node."""
        # In a real implementation, this would check against a list of Tor exit nodes
        # or use a service like check.torproject.org
        return False
    
    def _is_datacenter_ip(self, ip_address: str) -> bool:
        """Check if the IP belongs to a data center."""
        # In a real implementation, this would check against known data center IP ranges
        # or use a service like ipinfo.io/data-centers
        return False
    
    def _is_cloud_provider(self, ip_info: Dict[str, str]) -> bool:
        """Check if the IP belongs to a cloud provider."""
        # In a real implementation, this would check against known cloud provider IP ranges
        cloud_indicators = ['amazon', 'aws', 'google', 'gcp', 'azure', 'microsoft', 
                           'digitalocean', 'linode', 'vultr', 'ovh', 'alibaba', 'tencent']
        org = ip_info.get('org', '').lower()
        return any(indicator in org for indicator in cloud_indicators)
    
    def _get_timezone_offset(self) -> int:
        """Get the client's timezone offset in minutes."""
        # In a real implementation, this would come from client-side JavaScript
        # For server-side, we'll try to get it from headers or use a default
        tz_offset = self.request_headers.get('X-Timezone-Offset')
        if tz_offset and tz_offset.lstrip('-').isdigit():
            return int(tz_offset)
        return 0  # Default to UTC
    
    def _detect_date_format(self) -> str:
        """Detect the user's preferred date format."""
        # In a real implementation, this would analyze the Accept-Language header
        # and other localization hints to determine the most likely date format
        return 'MM/DD/YYYY'  # Default to US format
    
    def _detect_number_format(self) -> str:
        """Detect the user's preferred number format."""
        # In a real implementation, this would analyze the Accept-Language header
        # and other localization hints to determine the number format
        return '1,234.56'  # Default to US format
    
    def _generate_canvas_fingerprint(self) -> str:
        """Generate a canvas fingerprint."""
        # In a real implementation, this would be done client-side with JavaScript
        # and sent to the server. Here we'll generate a placeholder.
        return hashlib.sha256(
            f"canvas_{self.user_agent}_{random.getrandbits(128)}".encode()
        ).hexdigest()
    
    def _generate_webgl_fingerprint(self) -> str:
        """Generate a WebGL fingerprint."""
        # In a real implementation, this would be done client-side with JavaScript
        # and sent to the server. Here we'll generate a placeholder.
        return hashlib.sha256(
            f"webgl_{self.user_agent}_{random.getrandbits(128)}".encode()
        ).hexdigest()
    
    def _generate_audio_fingerprint(self) -> str:
        """Generate an audio context fingerprint."""
        # In a real implementation, this would be done client-side with JavaScript
        # and sent to the server. Here we'll generate a placeholder.
        return hashlib.sha256(
            f"audio_{self.user_agent}_{random.getrandbits(128)}".encode()
        ).hexdigest()
    
    def _detect_touch_support(self) -> bool:
        """Detect if the device supports touch input."""
        # In a real implementation, this would be done client-side with JavaScript
        # For server-side, we'll make an educated guess based on user agent
        ua = self.user_agent.lower()
        return any(term in ua for term in ['mobile', 'android', 'iphone', 'ipad', 'touch'])
    
    def _detect_cpu_cores(self) -> int:
        """Detect the number of CPU cores."""
        # In a real implementation, this would come from client-side JavaScript
        # For server-side, we'll return a default value
        return int(self.request_headers.get('X-Hardware-Concurrency', '4'))
    
    def _detect_gpu_info(self) -> Dict[str, str]:
        """Detect GPU information."""
        # In a real implementation, this would come from client-side WebGL
        return {
            'vendor': 'Unknown',
            'renderer': 'Unknown',
            'unmasked_vendor': '',
            'unmasked_renderer': ''
        }
    
    def _get_battery_info(self) -> Dict[str, Any]:
        """Get battery information."""
        # In a real implementation, this would come from client-side Battery Status API
        return {
            'charging': False,
            'charging_time': 0,
            'discharging_time': float('inf'),
            'level': 1.0
        }
    
    def _get_connection_info(self) -> Dict[str, Any]:
        """Get network connection information."""
        # In a real implementation, this would come from client-side Network Information API
        return {
            'type': self.request_headers.get('X-Connection-Type', 'wifi'),
            'effective_type': '4g',
            'downlink': 10,
            'rtt': 50,
            'save_data': False
        }
    
    def _get_storage_info(self) -> Dict[str, int]:
        """Get storage information."""
        # In a real implementation, this would come from client-side Storage API
        return {
            'local_storage': 5242880,  # 5MB
            'session_storage': 5242880,  # 5MB
            'indexed_db': 10485760,  # 10MB
            'quota': 1073741824,  # 1GB
            'usage': 0,
            'usage_details': {}
        }


def generate_device_id() -> str:
    """Generate a unique device ID."""
    # This is a simple implementation. In production, you might want to use
    # a more sophisticated approach that combines multiple identifiers
    # and persists across sessions using localStorage or similar.
    
    # Get some system information
    system_info = {
        'platform': platform.system(),
        'node': platform.node(),  # Hostname
        'processor': platform.processor(),
        'machine': platform.machine(),
        'python_version': platform.python_version(),
        'timestamp': time.time(),
        'random': random.getrandbits(128)
    }
    
    # Create a hash of the system info
    return hashlib.sha256(json.dumps(system_info, sort_keys=True).encode()).hexdigest()
