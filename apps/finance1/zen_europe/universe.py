"""European Equity Universe and Metadata.

Defines point-in-time eligible securities across Euronext (Paris, Amsterdam, Brussels, Lisbon, Milan),
XETRA, London Stock Exchange, SIX Swiss, and BME Spain, along with major European benchmarks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class EuropeanStock:
    symbol: str
    name: str
    exchange: str
    country: str
    sector: str
    currency: str
    isin: str = ""
    description: str = ""


@dataclass(frozen=True)
class BenchmarkIndex:
    symbol: str
    name: str
    region: str
    currency: str
    description: str


BENCHMARKS: Dict[str, BenchmarkIndex] = {
    "^STOXX": BenchmarkIndex(
        symbol="^STOXX",
        name="STOXX Europe 600",
        region="Europe",
        currency="EUR",
        description="Broad European benchmark representing 600 large, mid and small cap companies across 17 European countries.",
    ),
    "^FCHI": BenchmarkIndex(
        symbol="^FCHI",
        name="CAC 40",
        region="France",
        currency="EUR",
        description="French market benchmark tracking the 40 largest and most liquid equities listed on Euronext Paris.",
    ),
    "^GDAXI": BenchmarkIndex(
        symbol="^GDAXI",
        name="DAX 40",
        region="Germany",
        currency="EUR",
        description="German equity index representing the 40 major German blue chips trading on Frankfurt XETRA.",
    ),
    "^STOXX50E": BenchmarkIndex(
        symbol="^STOXX50E",
        name="Euro Stoxx 50",
        region="Eurozone",
        currency="EUR",
        description="Eurozone blue-chip index tracking 50 industry leaders across the eurozone member states.",
    ),
    "^FTSE": BenchmarkIndex(
        symbol="^FTSE",
        name="FTSE 100",
        region="United Kingdom",
        currency="GBP",
        description="Leading UK index representing the top 100 blue chips quoted on the London Stock Exchange.",
    ),
}

# Curated reference European universe spanning major sectors and economies
EUROPEAN_CORE_UNIVERSE: List[EuropeanStock] = [
    # France - Euronext Paris
    EuropeanStock("MC.PA", "LVMH Moët Hennessy Louis Vuitton", "Euronext Paris", "France", "Consumer Discretionary", "EUR", "FR0000121014", "Global luxury group owning Louis Vuitton, Christian Dior, Moët & Chandon and Hennessy."),
    EuropeanStock("OR.PA", "L'Oréal S.A.", "Euronext Paris", "France", "Consumer Staples", "EUR", "FR0000120321", "World leader in cosmetics, beauty care and dermatological solutions."),
    EuropeanStock("RMS.PA", "Hermès International", "Euronext Paris", "France", "Consumer Discretionary", "EUR", "FR0000052292", "Ultra-luxury artisan fashion house renowned for high leather goods and silk."),
    EuropeanStock("TTE.PA", "TotalEnergies SE", "Euronext Paris", "France", "Energy", "EUR", "FR0000120271", "Broad energy company producing oil, biofuels, natural gas and renewable power."),
    EuropeanStock("SAN.PA", "Sanofi S.A.", "Euronext Paris", "France", "Healthcare", "EUR", "FR0000120578", "Global biopharmaceutical powerhouse specializing in vaccines and specialty care."),
    EuropeanStock("AIR.PA", "Airbus SE", "Euronext Paris", "France", "Industrials", "EUR", "NL0000235190", "Pioneer in commercial aerospace, defence and space systems."),
    EuropeanStock("SU.PA", "Schneider Electric SE", "Euronext Paris", "France", "Industrials", "EUR", "FR0000121972", "Global specialist in energy management and industrial automation."),
    EuropeanStock("AI.PA", "Air Liquide S.A.", "Euronext Paris", "France", "Materials", "EUR", "FR0000120073", "World leader in gases, technologies and services for industry and healthcare."),
    EuropeanStock("SAF.PA", "Safran S.A.", "Euronext Paris", "France", "Industrials", "EUR", "FR0000073272", "High-technology group, aerospace propulsion and aircraft equipment."),
    EuropeanStock("EL.PA", "EssilorLuxottica", "Euronext Paris", "France", "Healthcare", "EUR", "FR0000121667", "Global leader in the design, manufacture and distribution of ophthalmic lenses and eyewear."),
    EuropeanStock("CS.PA", "AXA S.A.", "Euronext Paris", "France", "Financials", "EUR", "FR0000120628", "Multinational insurance and asset management company."),
    EuropeanStock("BNP.PA", "BNP Paribas S.A.", "Euronext Paris", "France", "Financials", "EUR", "FR0000131104", "Leading banking institution in Europe with retail, corporate and institutional operations."),
    EuropeanStock("DSY.PA", "Dassault Systèmes SE", "Euronext Paris", "France", "Technology", "EUR", "FR0014003TT8", "World leader in 3D design software and digital mock-up enterprise solutions."),
    EuropeanStock("CAP.PA", "Capgemini SE", "Euronext Paris", "France", "Technology", "EUR", "FR0000125338", "Global leader in consulting, digital transformation, technology and engineering services."),
    EuropeanStock("STMPA.PA", "STMicroelectronics N.V.", "Euronext Paris", "France", "Technology", "EUR", "NL0000226223", "Semiconductor manufacturer delivering power and embedded processing microelectronics."),
    EuropeanStock("DG.PA", "Vinci S.A.", "Euronext Paris", "France", "Industrials", "EUR", "FR0000125486", "Global concessions and construction operator of motorways and airport infrastructure."),

    # Netherlands - Euronext Amsterdam
    EuropeanStock("ASML.AS", "ASML Holding N.V.", "Euronext Amsterdam", "Netherlands", "Technology", "EUR", "NL0010273215", "Monopolistic pioneer of Extreme Ultraviolet (EUV) lithography systems for chip manufacturing."),
    EuropeanStock("PRX.AS", "Prosus N.V.", "Euronext Amsterdam", "Netherlands", "Technology", "EUR", "NL0013654783", "Global consumer internet group and one of the largest technology investors in the world."),
    EuropeanStock("AD.AS", "Koninklijke Ahold Delhaize N.V.", "Euronext Amsterdam", "Netherlands", "Consumer Staples", "EUR", "NL0011794037", "International food retail group operating supermarkets across Europe and the United States."),
    EuropeanStock("ASM.AS", "ASM International N.V.", "Euronext Amsterdam", "Netherlands", "Technology", "EUR", "NL0000334118", "Supplier of semiconductor wafer processing equipment for Atomic Layer Deposition (ALD)."),
    EuropeanStock("WKL.AS", "Wolters Kluwer N.V.", "Euronext Amsterdam", "Netherlands", "Industrials", "EUR", "NL0000395903", "Global provider of professional information, software solutions and services."),
    EuropeanStock("HEIA.AS", "Heineken N.V.", "Euronext Amsterdam", "Netherlands", "Consumer Staples", "EUR", "NL0000009165", "International brewing company with a global brand presence in over 190 countries."),

    # Germany - XETRA
    EuropeanStock("SAP.DE", "SAP SE", "Frankfurt XETRA", "Germany", "Technology", "EUR", "DE0007164600", "Market leader in enterprise application software, database systems and enterprise cloud ERP."),
    EuropeanStock("SIE.DE", "Siemens AG", "Frankfurt XETRA", "Germany", "Industrials", "EUR", "DE0007236101", "Technology powerhouse focusing on industry, infrastructure, transport and digital enterprise."),
    EuropeanStock("ALV.DE", "Allianz SE", "Frankfurt XETRA", "Germany", "Financials", "EUR", "DE0008404005", "Global financial services provider with core businesses in insurance and asset management."),
    EuropeanStock("DTE.DE", "Deutsche Telekom AG", "Frankfurt XETRA", "Germany", "Communication Services", "EUR", "DE0005557508", "Integrated telecommunications company operating across Europe and the US (T-Mobile)."),
    EuropeanStock("MBG.DE", "Mercedes-Benz Group AG", "Frankfurt XETRA", "Germany", "Consumer Discretionary", "EUR", "DE0007100000", "Global manufacturer of premium and luxury passenger cars and vans."),
    EuropeanStock("BMW.DE", "Bayerische Motoren Werke AG", "Frankfurt XETRA", "Germany", "Consumer Discretionary", "EUR", "DE0005190003", "Premium automobile and motorcycle manufacturer operating worldwide."),
    EuropeanStock("MUV2.DE", "Münchener Rückversicherungs-Gesellschaft AG", "Frankfurt XETRA", "Germany", "Financials", "EUR", "DE0008430026", "Munich Re, leading global provider of reinsurance, primary insurance and risk solutions."),
    EuropeanStock("IFX.DE", "Infineon Technologies AG", "Frankfurt XETRA", "Germany", "Technology", "EUR", "DE0006231004", "Semiconductor solutions for automotive electronics, power management and security."),

    # Denmark / Nordic
    EuropeanStock("NOVO-B.CO", "Novo Nordisk A/S", "Nasdaq Copenhagen", "Denmark", "Healthcare", "DKK", "DK0062498333", "Global healthcare pioneer in diabetes and obesity treatments (Ozempic, Wegovy)."),

    # Switzerland - SIX Swiss
    EuropeanStock("NESN.SW", "Nestlé S.A.", "SIX Swiss Exchange", "Switzerland", "Consumer Staples", "CHF", "CH0038863350", "The world's largest food and beverage company with over 2,000 global brands."),
    EuropeanStock("NOVN.SW", "Novartis AG", "SIX Swiss Exchange", "Switzerland", "Healthcare", "CHF", "CH0012005267", "Global medicines company using innovative science to address challenging diseases."),
    EuropeanStock("ROG.SW", "Roche Holding AG", "SIX Swiss Exchange", "Switzerland", "Healthcare", "CHF", "CH0012032048", "Pioneer in pharmaceuticals and diagnostics focused on advancing oncology and personalized care."),

    # Italy - Borsa Italiana
    EuropeanStock("RACE.MI", "Ferrari N.V.", "Euronext Milan", "Italy", "Consumer Discretionary", "EUR", "NL0011585146", "Luxury performance sports car manufacturer renowned for Formula 1 racing heritage."),
    EuropeanStock("ENEL.MI", "Enel S.p.A.", "Euronext Milan", "Italy", "Utilities", "EUR", "IT0003128367", "Multinational electric power generation and distribution corporation, leader in renewables."),

    # Spain - BME
    EuropeanStock("ITX.MC", "Industria de Diseño Textil S.A. (Inditex)", "BME Madrid", "Spain", "Consumer Discretionary", "EUR", "ES0148396007", "Global fashion retail giant behind Zara, Massimo Dutti, Pull&Bear and Bershka."),
    EuropeanStock("IBE.MC", "Iberdrola S.A.", "BME Madrid", "Spain", "Utilities", "EUR", "ES0144580Y14", "Global clean energy giant and one of the world's largest producers of wind power."),

    # UK - London Stock Exchange
    EuropeanStock("AZN.L", "AstraZeneca PLC", "London Stock Exchange", "United Kingdom", "Healthcare", "GBP", "GB0009895292", "Global biopharmaceutical company focused on oncology, rare diseases and cardiovascular drugs."),
    EuropeanStock("SHEL.L", "Shell plc", "London Stock Exchange", "United Kingdom", "Energy", "GBP", "GB00BP6MXD84", "Global group of energy and petrochemical companies exploring cleaner energy alternatives."),
    EuropeanStock("REL.L", "RELX PLC", "London Stock Exchange", "United Kingdom", "Industrials", "GBP", "GB00B2B0DG97", "Global provider of information-based analytics and decision tools for professional clients."),
]

# Quick ticker resolution lookup map
TICKER_ALIAS_MAP: Dict[str, str] = {
    "LVMH": "MC.PA",
    "MC": "MC.PA",
    "LOREAL": "OR.PA",
    "OR": "OR.PA",
    "HERMES": "RMS.PA",
    "RMS": "RMS.PA",
    "TOTAL": "TTE.PA",
    "TOTALENERGIES": "TTE.PA",
    "TTE": "TTE.PA",
    "SANOFI": "SAN.PA",
    "SAN": "SAN.PA",
    "AIRBUS": "AIR.PA",
    "AIR": "AIR.PA",
    "SCHNEIDER": "SU.PA",
    "SU": "SU.PA",
    "AIRLIQUIDE": "AI.PA",
    "AI": "AI.PA",
    "SAFRAN": "SAF.PA",
    "SAF": "SAF.PA",
    "ESSILOR": "EL.PA",
    "EL": "EL.PA",
    "ASML": "ASML.AS",
    "PROSUS": "PRX.AS",
    "PRX": "PRX.AS",
    "SAP": "SAP.DE",
    "SIEMENS": "SIE.DE",
    "SIE": "SIE.DE",
    "ALLIANZ": "ALV.DE",
    "ALV": "ALV.DE",
    "NOVO": "NOVO-B.CO",
    "NOVONORDISK": "NOVO-B.CO",
    "FERRARI": "RACE.MI",
    "RACE": "RACE.MI",
    "INDITEX": "ITX.MC",
    "ZARA": "ITX.MC",
    "ITX": "ITX.MC",
    "NESTLE": "NESN.SW",
    "NOVARTIS": "NOVN.SW",
    "ROCHE": "ROG.SW",
    "ASTRAZENECA": "AZN.L",
    "AZN": "AZN.L",
    "SHELL": "SHEL.L",
    "SHEL": "SHEL.L",
    "CAC40": "^FCHI",
    "CAC": "^FCHI",
    "DAX": "^GDAXI",
    "STOXX600": "^STOXX",
    "STOXX": "^STOXX",
    "EUROSTOXX50": "^STOXX50E",
}


def get_european_universe() -> List[EuropeanStock]:
    """Return the curated paneuropean equity universe."""
    return list(EUROPEAN_CORE_UNIVERSE)


def resolve_european_ticker(query: str) -> str:
    """Normalize and resolve a European stock or benchmark ticker."""
    cleaned = (query or "").strip().upper()
    if cleaned in TICKER_ALIAS_MAP:
        return TICKER_ALIAS_MAP[cleaned]
    # If the user provides a symbol without suffix, check if it's on Euronext Paris by default
    if "." not in cleaned and not cleaned.startswith("^"):
        # Check if known without suffix
        for stock in EUROPEAN_CORE_UNIVERSE:
            bare_symbol = stock.symbol.split(".")[0]
            if bare_symbol == cleaned:
                return stock.symbol
    return cleaned


def find_stock_info(symbol: str) -> Optional[EuropeanStock]:
    """Retrieve metadata for a known European stock."""
    resolved = resolve_european_ticker(symbol)
    for stock in EUROPEAN_CORE_UNIVERSE:
        if stock.symbol == resolved:
            return stock
    return None
