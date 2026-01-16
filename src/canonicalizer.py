import re

# Canonical label set (machine-clean, closed vocabulary)
CANONICAL = {
    "ad_hominem": "Ad Hominem",
    "strawman": "Strawman",
    "slippery_slope": "Slippery Slope",
    "false_dichotomy": "False Dilemma",
    "red_herring": "Red Herring",
    "appeal_to_emotion": "Appeal to Emotion",
    "circular_reasoning": "Circular Reasoning",
    "hasty_generalization": "Hasty Generalization",
}

# Alias map (human language → canonical key)
ALIASES = {
    # Ad Hominem
    "ad hominem": "ad_hominem",
    "circumstantial ad hominem": "ad_hominem",
    "personal attack": "ad_hominem",

    # Strawman
    "strawman": "strawman",
    "straw man": "strawman",

    # Slippery Slope
    "slippery slope": "slippery_slope",
    "implicit slippery slope": "slippery_slope",

    # False Dilemma
    "false dilemma": "false_dichotomy",
    "false dichotomy": "false_dichotomy",
    "black and white": "false_dichotomy",

    # Red Herring
    "red herring": "red_herring",

    # Appeal to Emotion
    "appeal to emotion": "appeal_to_emotion",
    "appeal to fear": "appeal_to_emotion",
    "appeal to pity": "appeal_to_emotion",

    # Circular Reasoning
    "circular reasoning": "circular_reasoning",
    "begging the question": "circular_reasoning",

    # Hasty Generalization
    "hasty generalization": "hasty_generalization",
}

def extract_fallacies(text: str) -> list[str]:
    """
    Extracts canonical fallacy labels from free-form teacher text.

    Returns:
        List[str]: Ordered list of canonical fallacy labels found.
    """
    if not text:
        return []

    text = text.lower()
    found = []

    for phrase, key in ALIASES.items():
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            canonical_label = CANONICAL[key]
            if canonical_label not in found:
                found.append(canonical_label)

    return found
