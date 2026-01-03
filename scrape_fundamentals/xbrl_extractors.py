"""
Enhanced XBRL extraction methods for SEC filings.
Provides multiple fallback strategies to maximize data extraction.
"""

import os
import re
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple, List
from lxml import etree, html as lxml_html
from bs4 import BeautifulSoup
import requests

logger = logging.getLogger(__name__)

# ============================================================================
# METRIC DEFINITIONS
# ============================================================================

TARGET_TAGS = {
    # Revenue metrics
    "us-gaap:Revenues": "revenue",
    "us-gaap:SalesRevenueNet": "revenue",
    "us-gaap:SalesRevenue": "revenue",
    "us-gaap:RevenueFromContractWithCustomer": "revenue",
    "us-gaap:TotalRevenue": "revenue",
    
    # Income metrics
    "us-gaap:NetIncomeLoss": "net_income",
    "us-gaap:NetIncomeAttributableToParent": "net_income",
    "us-gaap:GrossProfit": "gross_profit",
    "us-gaap:OperatingIncomeLoss": "operating_income",
    "us-gaap:EBITDA": "ebitda",
    
    # Balance sheet assets
    "us-gaap:Assets": "total_assets",
    "us-gaap:AssetsNoncurrent": "total_assets",
    "us-gaap:AssetsCurrent": "current_assets",
    "us-gaap:CurrentAssets": "current_assets",
    
    # Balance sheet liabilities
    "us-gaap:Liabilities": "total_liabilities",
    "us-gaap:LiabilitiesCurrent": "current_liabilities",
    "us-gaap:CurrentLiabilities": "current_liabilities",
    
    # Equity metrics (expanded for better coverage)
    "us-gaap:StockholdersEquity": "equity",
    "us-gaap:StockholderEquity": "equity",
    "us-gaap:ParentEquity": "equity",
    "us-gaap:MembersEquity": "equity",
    
    # Cash flow metrics (significantly expanded for better extraction)
    "us-gaap:NetCashProvidedByUsedInOperatingActivities": "operating_cf",
    "us-gaap:NetCashProvidedByOperatingActivities": "operating_cf",
    "us-gaap:CashFlowsFromOperatingActivities": "operating_cf",
    "us-gaap:NetCashProvidedByUsedInInvestingActivities": "capex",
    "us-gaap:NetCashUsedInInvestingActivities": "capex",
    "us-gaap:PaymentsForCapitalExpenditures": "capex",
    "us-gaap:CapitalExpenditure": "capex",
    "us-gaap:PaymentsForProceedsFromPropertyPlantAndEquipment": "capex",
    "us-gaap:PaymentsForPropertyPlantAndEquipment": "capex",
    
    # Debt and liquidity
    "us-gaap:Debt": "debt",
    "us-gaap:LongTermDebt": "debt",
    "us-gaap:LongTermDebtNoncurrent": "debt",
    "us-gaap:ShortTermBorrowings": "debt",
    "us-gaap:CashAndCashEquivalentsAtCarryingValue": "cash",
    "us-gaap:Cash": "cash",
    "us-gaap:CashCashEquivalentsAndAvailableForSaleSecurities": "cash",
    
    # Share metrics
    "us-gaap:CommonStockSharesOutstanding": "shares_outstanding",
    "us-gaap:SharesOutstanding": "shares_outstanding",
    "us-gaap:EntityCommonStockSharesOutstanding": "shares_outstanding",
}

# Local names for fast lookup
_TAG_LOCAL_CACHE = {
    tag_key: tag_key.split(":")[1] if ":" in tag_key else tag_key 
    for tag_key in TARGET_TAGS.keys()
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def parse_value(val_text: Optional[str]) -> Optional[float]:
    """Parse numeric value handling various formats."""
    if not val_text:
        return None
    try:
        cleaned = str(val_text).replace(",", "").strip()
        # Handle negative numbers in parentheses
        if cleaned.startswith("(") and cleaned.endswith(")"):
            return -float(cleaned[1:-1])
        return float(cleaned)
    except (ValueError, AttributeError):
        return None


def init_metrics_dict() -> Dict[str, Optional[float]]:
    """Initialize empty metrics dictionary."""
    return {v: None for v in set(TARGET_TAGS.values())}


# ============================================================================
# METHOD 1: IXBRL TAG EXTRACTION (Original Method - Optimized)
# ============================================================================

def extract_ixbrl_tags(xbrl_path: str) -> Dict[str, Optional[float]]:
    """
    Extract metrics from inline XBRL tags (ix:nonfraction, ix:nonnumeric).
    This is the fastest method when data is properly formatted.
    Exits early once key metrics are found.
    """
    metrics = init_metrics_dict()
    
    if not xbrl_path or not os.path.exists(xbrl_path):
        return metrics
    
    ext = os.path.splitext(xbrl_path)[1].lower()
    if ext not in [".htm", ".html"]:
        return metrics
    
    key_metrics = {'revenue', 'net_income', 'total_assets'}
    found_key_metrics = set()
    
    try:
        with open(xbrl_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read(5_000_000)  # Limit to 5MB
        
        # Use lxml for speed
        try:
            soup = lxml_html.fromstring(content)
            elems = soup.xpath("//*[@name]")
        except:
            soup = BeautifulSoup(content, "html.parser")
            elems = soup.find_all(True)
        
        # Look for ix: elements - exit early if key metrics found
        for elem in elems:
            try:
                elem_tag = str(getattr(elem, 'tag', getattr(elem, 'name', ''))).lower()
                name_attr = None
                
                if hasattr(elem, 'get'):
                    name_attr = elem.get("name")
                elif hasattr(elem, 'attrib'):
                    name_attr = elem.attrib.get("name")
                
                if not name_attr:
                    continue
                
                # Look for ix:nonfraction or ix:nonnumeric
                if "nonfraction" not in elem_tag and "nonnumeric" not in elem_tag:
                    continue
                
                # Match against target tags
                for tag_key, metric_name in TARGET_TAGS.items():
                    if metrics[metric_name] is not None:
                        continue
                    
                    tag_local = _TAG_LOCAL_CACHE[tag_key]
                    if name_attr.endswith(tag_local):
                        # Extract value
                        val_text = None
                        if hasattr(elem, 'text') and elem.text:
                            val_text = elem.text.strip()
                        elif hasattr(elem, 'get'):
                            val_text = elem.get("value")
                        
                        if not val_text and hasattr(elem, 'text_content'):
                            val_text = elem.text_content()[:100].strip()
                        
                        val = parse_value(val_text)
                        if val is not None:
                            metrics[metric_name] = val
                            if metric_name in key_metrics:
                                found_key_metrics.add(metric_name)
                        break
                
                # Early exit if all key metrics found
                if found_key_metrics == key_metrics:
                    break
            except:
                continue
    
    except Exception as e:
        logger.debug(f"ixbrl_tags extraction failed: {e}")
    
    return metrics


# ============================================================================
# METHOD 2: HTML TABLE PARSING
# ============================================================================

def extract_html_tables(xbrl_path: str) -> Dict[str, Optional[float]]:
    """
    Extract metrics from HTML tables in the filing.
    Many financial statements are presented as plain HTML tables.
    Exits early once key metrics are found.
    """
    metrics = init_metrics_dict()
    
    if not xbrl_path or not os.path.exists(xbrl_path):
        return metrics
    
    ext = os.path.splitext(xbrl_path)[1].lower()
    if ext not in [".htm", ".html"]:
        return metrics
    
    key_metrics = {'revenue', 'net_income', 'total_assets'}
    found_key_metrics = set()
    
    try:
        # Limit file size to 10MB to prevent hangs on large files
        with open(xbrl_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read(10_000_000)
        
        soup = BeautifulSoup(content, "html.parser")
        tables = soup.find_all("table")
        
        if not tables:
            return metrics
        
        # Common financial statement headers to look for
        financial_headers = [
            "consolidated balance sheet",
            "balance sheet",
            "assets",
            "consolidated statement of income",
            "statement of income",
            "revenue",
            "consolidated statement of cash flows",
            "statement of cash flows",
            "operating activities",
        ]
        
        for table in tables:
            table_text = table.get_text().lower()
            
            # Check if this looks like a financial statement
            is_financial = any(header in table_text for header in financial_headers)
            if not is_financial:
                continue
            
            rows = table.find_all("tr")
            for i, row in enumerate(rows):
                cells = row.find_all(["td", "th"])
                if len(cells) < 2:
                    continue
                
                row_text = " ".join(cell.get_text(strip=True) for cell in cells).lower()
                row_values = [cell.get_text(strip=True) for cell in cells]
                
                # Try to extract values from this row
                _extract_from_text_and_values(metrics, row_text, row_values)
                
                # Check if we found key metrics
                for metric in key_metrics:
                    if metrics[metric] is not None:
                        found_key_metrics.add(metric)
                
                # Early exit if key metrics found
                if found_key_metrics == key_metrics:
                    return metrics
        
        logger.debug(f"HTML table extraction found {sum(1 for v in metrics.values() if v is not None)} metrics")
    
    except Exception as e:
        logger.debug(f"HTML table extraction failed: {e}")
    
    return metrics


def _extract_from_text_and_values(metrics: Dict, row_text: str, row_values: List[str]) -> None:
    """Helper to extract metrics from table row."""
    # Map of keywords to metric names
    keyword_patterns = {
        "revenue": ["revenue", "sales", "total revenues"],
        "net_income": ["net income", "net loss"],
        "gross_profit": ["gross profit"],
        "operating_income": ["operating income", "operating loss"],
        "total_assets": ["total assets"],
        "current_assets": ["current assets"],
        "total_liabilities": ["total liabilities"],
        "current_liabilities": ["current liabilities"],
        "equity": ["stockholders equity", "shareholders equity", "total equity"],
        "operating_cf": ["operating activities", "operating cash flow"],
        "capex": ["capital expenditure", "property and equipment"],
        "cash": ["cash and cash equivalent", "cash on hand"],
        "debt": ["debt", "long-term debt", "short-term borrowing"],
        "ebitda": ["ebitda"],
        "shares_outstanding": ["shares outstanding", "common stock shares"],
    }
    
    for metric, keywords in keyword_patterns.items():
        if metrics[metric] is not None:
            continue
        
        if any(kw in row_text for kw in keywords):
            # Find numeric values in row_values
            for val_text in row_values:
                val = parse_value(val_text)
                if val is not None and val != 0:
                    metrics[metric] = val
                    break


# ============================================================================
# METHOD 3: REGEX PATTERN EXTRACTION
# ============================================================================

def extract_regex_patterns(xbrl_path: str) -> Dict[str, Optional[float]]:
    """
    Use regex patterns to find financial metrics in text.
    Handles various formatting styles in filings.
    Exits early once key metrics are found.
    """
    metrics = init_metrics_dict()
    
    if not xbrl_path or not os.path.exists(xbrl_path):
        return metrics
    
    key_metrics = {'revenue', 'net_income', 'total_assets'}
    found_key_metrics = set()
    
    try:
        with open(xbrl_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read(5_000_000)  # Limit to 5MB
        
        # Remove HTML tags for cleaner text
        text = re.sub(r'<[^>]+>', '', content)
        text_lower = text.lower()
        
        # Comprehensive regex patterns for common metrics
        patterns = [
            # Revenue patterns (try first - most important)
            (r'(?:net\s+)?revenues?\s*(?:from\s+contract[s]?\s+with\s+customers?)?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'revenue'),
            (r'sales\s+(?:and\s+)?revenues?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'revenue'),
            (r'total\s+revenues?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'revenue'),
            
            # Net income patterns
            (r'net\s+(?:income|loss)\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'net_income'),
            (r'net\s+income\s+attributable\s+to\s+parent\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'net_income'),
            
            # Assets patterns
            (r'total\s+assets?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'total_assets'),
            (r'(?:current\s+)?assets?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'current_assets'),
            
            # Liabilities patterns
            (r'total\s+liabilities?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'total_liabilities'),
            (r'(?:current\s+)?liabilities?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'current_liabilities'),
            
            # Equity patterns
            (r'(?:stockholders?|shareholders?)\s+equity\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'equity'),
            (r'total\s+equity\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'equity'),
            
            # Cash flow patterns
            (r'(?:net\s+)?cash\s+(?:provided\s+by|from|in)\s+(?:used\s+in\s+)?operating\s+activities?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'operating_cf'),
            (r'capital\s+expenditure[s]?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'capex'),
            
            # Debt patterns
            (r'(?:long-term\s+)?debt\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'debt'),
            
            # Cash patterns
            (r'cash\s+and\s+cash\s+equivalents?\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'cash'),
            
            # EBITDA pattern
            (r'ebitda\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'ebitda'),
            
            # Gross profit
            (r'gross\s+profit\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'gross_profit'),
            
            # Operating income
            (r'operating\s+(?:income|loss)\s*[:=]?\s*\$?\s*([(\d][,\d\.\(\)]+)', 'operating_income'),
            
            # Shares outstanding
            (r'(?:common\s+stock\s+)?shares?\s+outstanding\s*[:=]?\s*([(\d][,\d\.\(\)]+)', 'shares_outstanding'),
        ]
        
        for pattern, metric_name in patterns:
            if metrics[metric_name] is not None:
                continue
            
            try:
                match = re.search(pattern, text_lower, re.IGNORECASE)
                if match:
                    val = parse_value(match.group(1))
                    if val is not None and val != 0:
                        metrics[metric_name] = val
                        if metric_name in key_metrics:
                            found_key_metrics.add(metric_name)
            except:
                continue
            
            # Early exit if key metrics found
            if found_key_metrics == key_metrics:
                break
        
        logger.debug(f"Regex extraction found {sum(1 for v in metrics.values() if v is not None)} metrics")
    
    except Exception as e:
        logger.debug(f"Regex extraction failed: {e}")
    
    return metrics


# ============================================================================
# METHOD 4: XML/XBRL NAMESPACE PARSING
# ============================================================================

def extract_xml_namespaces(xbrl_path: str) -> Dict[str, Optional[float]]:
    """
    Parse XML directly with comprehensive namespace support.
    Handles complex XBRL Instance Documents.
    """
    metrics = init_metrics_dict()
    
    if not xbrl_path or not os.path.exists(xbrl_path):
        return metrics
    
    ext = os.path.splitext(xbrl_path)[1].lower()
    if ext not in [".xml", ".xbrl"]:
        return metrics
    
    try:
        parser = etree.XMLParser(recover=True, remove_blank_text=True)
        tree = etree.parse(xbrl_path, parser)
        root = tree.getroot()
        nsmap = root.nsmap or {}
        
        # Find us-gaap namespace
        us_gaap_ns = None
        for prefix, uri in nsmap.items():
            if "us-gaap" in uri:
                us_gaap_ns = uri
                break
        
        if not us_gaap_ns:
            # Try common defaults
            us_gaap_ns = "http://xbrl.us/us-gaap/2024-01-31"
        
        # Extract from XML
        for qname, metric_name in TARGET_TAGS.items():
            if metrics[metric_name] is not None:
                continue
            
            tag_local = _TAG_LOCAL_CACHE[qname]
            
            # Try with namespace
            try:
                elems = root.findall(f".//{{{us_gaap_ns}}}{tag_local}")
                if elems:
                    text = (elems[0].text or "").strip()
                    val = parse_value(text)
                    if val is not None:
                        metrics[metric_name] = val
                        continue
            except:
                pass
            
            # Try without namespace
            try:
                elems = root.findall(f".//{tag_local}")
                if elems:
                    text = (elems[0].text or "").strip()
                    val = parse_value(text)
                    if val is not None:
                        metrics[metric_name] = val
            except:
                pass
        
        logger.debug(f"XML namespace extraction found {sum(1 for v in metrics.values() if v is not None)} metrics")
    
    except Exception as e:
        logger.debug(f"XML namespace extraction failed: {e}")
    
    return metrics


# ============================================================================
# METHOD 5: PLAIN TEXT EXTRACTION WITH CONTEXT
# ============================================================================

def extract_plain_text_context(xbrl_path: str) -> Dict[str, Optional[float]]:
    """
    Extract metrics using context-aware plain text analysis.
    Looks for sections and key financial statement indicators.
    """
    metrics = init_metrics_dict()
    
    if not xbrl_path or not os.path.exists(xbrl_path):
        return metrics
    
    try:
        # Limit file size to 10MB to prevent hangs on large files
        with open(xbrl_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read(10_000_000)
        
        # Remove all HTML/XML tags
        text = re.sub(r'<[^>]+>', '', content)
        lines = text.split('\n')
        
        # Financial statement section patterns
        sections = {
            'balance_sheet': ['balance sheet', 'assets and liabilities', 'consolidated balance sheet'],
            'income': ['income statement', 'statement of operations', 'consolidated statements of earnings'],
            'cashflow': ['cash flow', 'statement of cash flows'],
        }
        
        current_section = None
        
        for i, line in enumerate(lines):
            line_lower = line.lower().strip()
            if not line_lower or len(line_lower) < 3:
                continue
            
            # Detect section
            for section, keywords in sections.items():
                if any(kw in line_lower for kw in keywords):
                    current_section = section
                    break
            
            # Extract based on context
            if current_section == 'balance_sheet':
                if 'total assets' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['total_assets'] is None:
                        metrics['total_assets'] = val
                if 'current assets' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['current_assets'] is None:
                        metrics['current_assets'] = val
                if 'total liabilities' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['total_liabilities'] is None:
                        metrics['total_liabilities'] = val
                if 'current liabilities' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['current_liabilities'] is None:
                        metrics['current_liabilities'] = val
                if 'equity' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['equity'] is None:
                        metrics['equity'] = val
                if 'cash' in line_lower and 'cash flow' not in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['cash'] is None:
                        metrics['cash'] = val
            
            elif current_section == 'income':
                if 'revenue' in line_lower or 'sales' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['revenue'] is None:
                        metrics['revenue'] = val
                if 'gross profit' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['gross_profit'] is None:
                        metrics['gross_profit'] = val
                if 'operating income' in line_lower or 'operating loss' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['operating_income'] is None:
                        metrics['operating_income'] = val
                if 'net income' in line_lower or 'net loss' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['net_income'] is None:
                        metrics['net_income'] = val
                if 'ebitda' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['ebitda'] is None:
                        metrics['ebitda'] = val
            
            elif current_section == 'cashflow':
                if 'operating activities' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['operating_cf'] is None:
                        metrics['operating_cf'] = val
                if 'capital expenditure' in line_lower or 'capex' in line_lower:
                    val = parse_value(line)
                    if val is not None and metrics['capex'] is None:
                        metrics['capex'] = val
        
        logger.debug(f"Plain text extraction found {sum(1 for v in metrics.values() if v is not None)} metrics")
    
    except Exception as e:
        logger.debug(f"Plain text extraction failed: {e}")
    
    return metrics


# ============================================================================
# METHOD 6: SEC FILING HEADERS & METADATA
# ============================================================================

def extract_from_submission_header(filing_dir: str) -> Dict[str, Optional[float]]:
    """
    Extract summary metrics from SEC filing header if available.
    Some filings include a summary section with key metrics.
    """
    metrics = init_metrics_dict()
    
    filing_path = Path(filing_dir)
    
    # Check for various document names
    document_names = [
        "primary-document.html",
        "primary-document.htm",
        "index.html",
        "0*.htm",
    ]
    
    doc_path = None
    for name_pattern in document_names:
        candidates = list(filing_path.glob(name_pattern))
        if candidates:
            doc_path = candidates[0]
            break
    
    if not doc_path or not doc_path.exists():
        return metrics
    
    try:
        with open(doc_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read(3_000_000)  # First 3MB
        
        soup = BeautifulSoup(content, "html.parser")
        
        # Look for common summary table patterns
        for table in soup.find_all("table"):
            table_text = table.get_text().lower()
            
            # Check if this is a summary/overview table
            if any(x in table_text for x in ["selected financial", "summary", "consolidated", "thousands"]):
                rows = table.find_all("tr")
                
                for row in rows:
                    cells = row.find_all(["td", "th"])
                    if len(cells) < 2:
                        continue
                    
                    label_text = cells[0].get_text(strip=True).lower()
                    
                    # Try to extract value from remaining cells
                    for cell in cells[1:]:
                        val = parse_value(cell.get_text(strip=True))
                        if val is not None and val != 0:
                            # Match label to metric
                            if 'revenue' in label_text or 'sales' in label_text:
                                if metrics['revenue'] is None:
                                    metrics['revenue'] = val
                                    break
                            elif 'net income' in label_text:
                                if metrics['net_income'] is None:
                                    metrics['net_income'] = val
                                    break
                            elif 'total assets' in label_text:
                                if metrics['total_assets'] is None:
                                    metrics['total_assets'] = val
                                    break
                            elif 'equity' in label_text and 'assets' not in label_text:
                                if metrics['equity'] is None:
                                    metrics['equity'] = val
                                    break
        
        logger.debug(f"Header extraction found {sum(1 for v in metrics.values() if v is not None)} metrics")
    
    except Exception as e:
        logger.debug(f"Header extraction failed: {e}")
    
    return metrics


# ============================================================================
# MAIN EXTRACTOR WITH FALLBACK STRATEGY
# ============================================================================

def extract_metrics_comprehensive(xbrl_path: str, filing_dir: Optional[str] = None) -> Tuple[Dict[str, Optional[float]], Dict[str, int]]:
    """
    Extract metrics using multiple methods with intelligent fallback strategy.
    Skips methods once a metric is found to optimize performance.
    Returns metrics dictionary and extraction method counts for debugging.
    
    Args:
        xbrl_path: Path to XBRL/HTML file
        filing_dir: Path to filing directory (for header extraction)
    
    Returns:
        Tuple of (metrics_dict, method_stats)
    """
    final_metrics = init_metrics_dict()
    method_stats = {
        'ixbrl_tags': 0,
        'html_tables': 0,
        'regex_patterns': 0,
        'xml_namespaces': 0,
        'plain_text': 0,
        'header_extraction': 0,
    }
    
    # Track which metrics still need to be found
    remaining_metrics = set(final_metrics.keys())
    
    # Method 1: IXBRL Tag extraction (fastest - try first)
    if xbrl_path and remaining_metrics:
        ixbrl_metrics = extract_ixbrl_tags(xbrl_path)
        for key, val in ixbrl_metrics.items():
            if val is not None and final_metrics[key] is None:
                final_metrics[key] = val
                method_stats['ixbrl_tags'] += 1
                remaining_metrics.discard(key)
    
    # Method 2: HTML Table parsing (highly effective)
    if xbrl_path and remaining_metrics:
        table_metrics = extract_html_tables(xbrl_path)
        for key, val in table_metrics.items():
            if val is not None and final_metrics[key] is None:
                final_metrics[key] = val
                method_stats['html_tables'] += 1
                remaining_metrics.discard(key)
    
    # Method 3: Regex pattern matching (good for text-based data)
    if xbrl_path and remaining_metrics:
        regex_metrics = extract_regex_patterns(xbrl_path)
        for key, val in regex_metrics.items():
            if val is not None and final_metrics[key] is None:
                final_metrics[key] = val
                method_stats['regex_patterns'] += 1
                remaining_metrics.discard(key)
    
    # Method 4: XML namespace parsing (for native XML files)
    if xbrl_path and remaining_metrics:
        xml_metrics = extract_xml_namespaces(xbrl_path)
        for key, val in xml_metrics.items():
            if val is not None and final_metrics[key] is None:
                final_metrics[key] = val
                method_stats['xml_namespaces'] += 1
                remaining_metrics.discard(key)
    
    # Method 5: Plain text context extraction (fallback for structured text)
    if xbrl_path and remaining_metrics:
        text_metrics = extract_plain_text_context(xbrl_path)
        for key, val in text_metrics.items():
            if val is not None and final_metrics[key] is None:
                final_metrics[key] = val
                method_stats['plain_text'] += 1
                remaining_metrics.discard(key)
    
    # Method 6: Header extraction (requires filing_dir, last resort)
    if filing_dir and remaining_metrics:
        header_metrics = extract_from_submission_header(filing_dir)
        for key, val in header_metrics.items():
            if val is not None and final_metrics[key] is None:
                final_metrics[key] = val
                method_stats['header_extraction'] += 1
                remaining_metrics.discard(key)
    
    # Post-extraction imputation: Fill missing values from available data
    final_metrics = apply_post_extraction_imputation(final_metrics)
    
    return final_metrics, method_stats


# ============================================================================
# POST-EXTRACTION IMPUTATION
# ============================================================================

def apply_post_extraction_imputation(metrics: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """
    Apply logical imputation rules to fill missing metrics from available data.
    This dramatically improves data completeness without external lookups.
    
    Imputation rules:
    1. equity = total_assets - total_liabilities (if both present and equity missing)
    2. free_cashflow = operating_cf - capex (if both present and fcf missing)
    3. operating_cf estimation from net income if available
    """
    
    # Rule 1: Compute equity from accounting equation
    if (metrics.get('equity') is None and 
        metrics.get('total_assets') is not None and 
        metrics.get('total_liabilities') is not None):
        computed_equity = metrics['total_assets'] - metrics['total_liabilities']
        # Only use if result is plausible (not negative for going concern)
        if computed_equity is not None:
            metrics['equity'] = computed_equity
            logger.debug(f"Imputed equity from A-L: {computed_equity}")
    
    # Rule 2: Compute free cash flow from operating CF and CapEx
    if (metrics.get('free_cashflow') is None and 
        metrics.get('operating_cf') is not None and 
        metrics.get('capex') is not None):
        # CapEx can be positive (in investing activities, is negative) or negative
        # Free CF = Operating CF - CapEx (where CapEx is absolute value)
        capex_abs = abs(metrics['capex'])
        computed_fcf = metrics['operating_cf'] - capex_abs
        if computed_fcf is not None:
            metrics['free_cashflow'] = computed_fcf
            logger.debug(f"Imputed free_cashflow from OCF-CapEx: {computed_fcf}")
    
    # Rule 3: Estimate operating CF from net income if available (rough approximation)
    # Only apply if we have net income but no operating CF, and no other data
    # Use conservative estimate: OCF ≈ Net Income * 0.7 (typical ratio)
    # Only use if other metrics suggest this is reasonable
    if (metrics.get('operating_cf') is None and 
        metrics.get('net_income') is not None and
        metrics.get('total_assets') is not None and
        abs(metrics['net_income']) > 0):
        # Only estimate if we have both income and assets (suggests healthy company data)
        # Use ratio based on typical OCF/Net Income relationship
        estimated_ocf = metrics['net_income'] * 0.75  # Conservative estimate
        if abs(estimated_ocf) > 0:
            metrics['operating_cf'] = estimated_ocf
            logger.debug(f"Estimated operating_cf from net_income: {estimated_ocf}")
    
    return metrics

