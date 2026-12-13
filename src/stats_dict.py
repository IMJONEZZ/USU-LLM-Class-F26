"""Map game box-score categories to the corresponding season-stat fields.

Each key is a category from a game's box score. A string value names the direct
season statistic to compare; a three-item list describes either a ratio (third
item ``"div"``) or a paired count (third item ``"stat"``); ``None`` marks a
category with no season comparison.
"""

STATS_TABLE = {
    "passingTDs": "passingTDs",
    "puntReturnYards": "puntReturnYards",
    "totalFumbles": None,
    "yardsPerRushAttempt": ["rushingYards", "rushingAttempts", "div"],
    "totalPenaltiesYards": "penaltyYards",
    "fourthDownEff": ["fourthDownConversions", "fourthDowns", "stat"],
    "tacklesForLoss": "tacklesForLoss",
    "thirdDownEff": ["thirdDownConversions", "thirdDowns", "stat"],
    "qbHurries": None,
    "fumblesRecovered": "fumblesRecovered",
    "netPassingYards": "netPassingYards",
    "turnovers": "turnovers",
    "rushingTDs": "rushingTDs",
    "fumblesLost": "fumblesLost",
    "interceptionYards": "interceptionYards",
    "puntReturnTDs": "puntReturnTDs",
    "firstDowns": "firstDowns",
    "kickReturnYards": "kickReturnYards",
    "completionAttempts": ["passCompletions", "passAttempts", "stat"],
    "sacks": "sacks",
    "kickReturns": "kickReturns",
    "passesDeflected": None,
    "puntReturns": "puntReturns",
    "kickingPoints": None,
    "interceptions": "interceptions",
    "yardsPerPass": ["netPassingYards", "passAttempts", "div"],
    "totalYards": "totalYards",
    "rushingAttempts": "rushingAttempts",
    "defensiveTDs": None,
    "possessionTime": ["possessionTime", 60, "div"],
    "rushingYards": "rushingYards",
    "tackles": None,
    "kickReturnTDs": "kickReturnTDs",
    "passesIntercepted": "passesIntercepted",
    "interceptionTDs": "interceptionTDs",
}
