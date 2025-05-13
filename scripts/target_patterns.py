import re

# 🔁 Expand patterns slightly to match more phrasing
def find_target_patterns():
    return {
        'percentage_reduction': [
            r'\d+%?\s+(reduction|cut|decline|decrease|lower|mitigation)\s+(from|by|compared to|relative to)\s+\d{4}',
            r'reduce\s+(emissions?|ghg|greenhouse\s+gas)?\s+by\s+\d+%?\s+(by|before|until|in)\s+2030',
            r'\d+\s+percent\s+(below|cut from|reduction from|reduction compared to)\s+\d{4}',
            r'aim\s+to\s+reduce\s+emissions?\s+by\s+\d+%',
            r'target\s+of\s+\d+%?\s+reduction',
            r'commit(?:ted|ment)?\s+to\s+reduce\s+emissions?\s+by\s+\d+%',
            r'pledge\s+to\s+reduce\s+emissions?\s+by\s+\d+%',
            r'goal\s+to\s+reduce\s+emissions?\s+by\s+\d+%',
            r'objective\s+to\s+reduce\s+emissions?\s+by\s+\d+%',
            r'strive\s+to\s+reduce\s+emissions?\s+by\s+\d+%'
        ],
        'net_zero': [
            # Year-specific targets
            r'net[\s-]+zero\s+(emissions?|ghg|greenhouse\s+gas)?\s*(by|before|until|in|target|goal)?\s*\d{4}',
            r'carbon\s+(neutral|neutrality)\s*(by|before|until|in|target|goal)?\s*\d{4}',
            r'(achieve|reach|attain|hit|strive for|work towards)\s+net[\s-]+zero\s*(emissions?)?\s*(by|before|until|in)?\s*\d{4}',
            
            # General net-zero mentions
            r'net[\s-]+zero\s+(emissions?|targets?|goals?|commitments?|ambitions?|strategies?|pathways?|visions?|plans?|policies?|initiatives?)',
            r'carbon\s+(neutral|neutrality)\s+(targets?|goals?|commitments?|ambitions?|strategies?|pathways?|visions?|plans?|policies?|initiatives?)',
            
            # Status and maintenance patterns
            r'carbon\s+neutral\s+status',
            r'maintain.*carbon\s+neutral',
            r'remain.*carbon\s+neutral',
            
            # Simpler patterns
            r'net[\s-]+zero\s+future',
            r'carbon\s+neutral\s+future',
            r'net[\s-]+zero\s+transition',
            r'carbon\s+neutral\s+transition',
            
            # More general mentions
            r'(transition|path|pathway|route)\s+to\s+net[\s-]+zero',
            r'(transition|path|pathway|route)\s+to\s+carbon\s+neutrality',
            r'net[\s-]+zero\s+(objective|aim|pledge|promise|commitment)',
            r'carbon\s+neutral(ity)?\s+(objective|aim|pledge|promise|commitment)',
            
            # Company/organization commitments
            r'committed\s+to\s+(becoming|achieving|reaching)\s+net[\s-]+zero',
            r'committed\s+to\s+(becoming|achieving)\s+carbon\s+neutral',
            r'net[\s-]+zero\s+commitment',
            r'carbon\s+neutral\s+commitment',
            
            # Additional flexible patterns
            r'striving\s+for\s+net[\s-]+zero',
            r'working\s+towards\s+net[\s-]+zero',
            r'path\s+to\s+net[\s-]+zero',
            r'journey\s+to\s+net[\s-]+zero',
            
            # More flexible variations
            r'aim\s+for\s+net[\s-]+zero',
            r'target\s+of\s+net[\s-]+zero',
            r'goal\s+of\s+net[\s-]+zero',
            r'objective\s+of\s+net[\s-]+zero',
            r'pledge\s+for\s+net[\s-]+zero'
        ],
        'intensity': [
            r'emission\s+intensity\s+(reduction|cut|decrease).*2030',
            r'\d+%?\s+reduction\s+in\s+intensity\s+by\s+2030',
            r'emission\s+intensity\s+target\s+of\s+\d+%',
            r'improve\s+emission\s+intensity\s+by\s+\d+%',
            r'emission\s+intensity\s+improvement\s+of\s+\d+%',
            r'emission\s+intensity\s+goal\s+of\s+\d+%',
            r'emission\s+intensity\s+objective\s+of\s+\d+%'
        ],
        'sector_specific': [
            r'\d+\s+percent\s+reduction\s+in\s+\w+\s+sector\s+by\s+2030',
            r'\w+\s+sector\s+emission\s+reduction\s+of\s+\d+%',
            r'\w+\s+sector\s+target\s+of\s+\d+%',
            r'\w+\s+sector\s+to\s+reduce\s+by\s+\d+%',
            r'\w+\s+sector\s+emissions?\s+to\s+be\s+reduced\s+by\s+\d+%',
            r'\w+\s+sector\s+emissions?\s+reduction\s+target\s+of\s+\d+%',
            r'\w+\s+sector\s+emissions?\s+reduction\s+goal\s+of\s+\d+%'
        ],
        'renewable_energy': [
            r'\d+%?\s+(renewable|clean)\s+energy\s+by\s+2030',
            r'increase\s+renewable\s+energy\s+to\s+\d+%',
            r'renewable\s+energy\s+target\s+of\s+\d+%',
            r'\d+%?\s+renewable\s+power\s+generation',
            r'renewable\s+energy\s+share\s+of\s+\d+%',
            r'renewable\s+energy\s+goal\s+of\s+\d+%',
            r'renewable\s+energy\s+objective\s+of\s+\d+%',
            r'renewable\s+energy\s+capacity\s+of\s+\d+%'
        ],
        'transport': [
            r'\d+%?\s+(electric\s+vehicles?|EVs|public\s+transport)\s+by\s+2030',
            r'transport\s+sector\s+emissions?\s+reduction\s+of\s+\d+%',
            r'electrify\s+\d+%?\s+of\s+transport',
            r'zero\s+emission\s+vehicles?\s+target\s+of\s+\d+%',
            r'transport\s+emissions?\s+reduction\s+target\s+of\s+\d+%',
            r'transport\s+sector\s+to\s+reduce\s+emissions?\s+by\s+\d+%',
            r'transport\s+emissions?\s+to\s+be\s+reduced\s+by\s+\d+%'
        ]
    }

# ✅ More robust tagging with improved pattern matching
def match_target_patterns(text, patterns):
    text = text.lower()
    matches = set()  # Use a set to avoid duplicates
    
    # Clean and normalize text
    text = ' '.join(text.split())  # Normalize whitespace
    
    for category, regexes in patterns.items():
        for pattern in regexes:
            if re.search(pattern, text, re.IGNORECASE | re.MULTILINE):  # Add multiline flag
                matches.add(category)
                break
    
    return list(matches)  # Convert set to list
