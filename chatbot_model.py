"""
chatbot_model.py — Smart Plant Chatbot (Complete Edition)
==========================================================
Features (No API — fully local):
  1.  Plant Identification         — name / category lookup
  2.  Watering Guide               — frequency, seasons, symptoms
  3.  Light Requirements           — sun needs, placement tips
  4.  Temperature & Humidity       — ideal range, seasonal advice
  5.  Soil & Potting Info          — soil type, pH, pot/repot guide
  6.  Fertilizer Guide             — NPK, frequency, organic tips
  7.  Disease & Pest Detection     — symptom → cause → solution (rule-based)
  8.  Pruning & Maintenance        — when/how to prune
  9.  Plant Recommendation         — by light / space / experience level
  10. Care Reminders               — watering schedule, repotting alerts
  11. Plant Care FAQs              — predefined Q&A
  12. Chat Understanding           — keyword + TF-IDF + cosine similarity
  13. Growth Tracking              — log & insights (manual logic)
  14. Seasonal Care Tips           — summer / monsoon / winter (India)
  15. Offline Dataset Integration  — CSV-based RAG with 1418 Indian plants
"""

import re
import math
import random
import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ══════════════════════════════════════════════════════════════
#  SECTION 1 — TEXT UTILITIES
# ══════════════════════════════════════════════════════════════

def _clean(text: str) -> str:
    """Normalise messy CSV text."""
    if not text:
        return ""
    text = str(text)
    text = text.replace("\x96", "–").replace("\xa0", " ")
    text = re.sub(r"[^\x20-\x7E\u00A0-\uFFFF]", " ", text)
    return " ".join(text.split()).strip()


def _price_num(v) -> float:
    nums = re.findall(r"\d+\.?\d*", str(v))
    return float(nums[0]) if nums else 999.0


def _pet_label(pet: str) -> str:
    p = pet.lower()
    if any(k in p for k in ["non-toxic", "safe", "yes", "pet-friendly", "pet safe"]):
        return "✅ Safe for pets"
    elif any(k in p for k in ["highly toxic", "very toxic"]):
        return "❌ Highly toxic to pets"
    elif any(k in p for k in ["toxic", "not safe", "no"]):
        return "⚠️ Toxic / Not safe for pets"
    elif "mild" in p:
        return "🟡 Mildly toxic — keep away from pets"
    return "❓ Pet safety unknown — use caution"


# ══════════════════════════════════════════════════════════════
#  SECTION 2 — INTENT DETECTION
# ══════════════════════════════════════════════════════════════

INTENTS = {
    "greeting":     ["hi", "hello", "hey", "namaste", "good morning",
                     "good evening", "good afternoon", "howdy", "what's up"],
    "watering":     ["water", "watering", "irrigat", "moisture", "wet", "dry",
                     "thirsty", "overwater", "underwater", "drought", "how often",
                     "when to water", "how much water"],
    "sunlight":     ["sun", "sunlight", "light", "shade", "bright", "dark",
                     "indoor light", "outdoor", "full sun", "partial shade",
                     "low light", "window", "lux"],
    "soil":         ["soil", "compost", "potting", "loam", "sand", "clay",
                     "drainage", "mulch", "repot", "pot size", "container"],
    "fertilizer":   ["fertilize", "fertilizer", "fertiliser", "fertilizing",
                     "npk", "nutrient", "feed", "feeding",
                     "manure", "organic fertilizer", "urea", "nitrogen",
                     "phosphorus", "potassium", "growth booster"],
    "disease":      ["disease", "pest", "bug", "insect", "fungus", "rot",
                     "yellow", "wilt", "brown", "spot", "mold", "mould",
                     "aphid", "spider mite", "scale", "blight", "dying",
                     "sick", "problem", "leaves falling", "drooping", "curling"],
    "pruning":      ["prune", "pruning", "trim", "trimming", "cut back",
                     "deadhead", "remove dead", "shape plant",
                     "dead leaf", "overgrown"],
    "medicinal":    ["medicinal", "medicine", "heal", "remedy", "ayurved",
                     "therapeutic", "health benefit", "cure", "treatment",
                     "herbal medicine", "pharmacol"],
    "herbal":       ["herbal", "herb", "aromatic", "spice", "cook", "cooking",
                     "edible", "culinary", "flavor", "flavour", "tea",
                     "infusion", "recipe", "cuisine", "eat"],
    "recommend":    ["recommend", "suggest", "best plant", "which plant",
                     "what plant", "good for", "suitable", "ideal plant",
                     "adopt", "choose", "beginner", "easy plant",
                     "low maintenance", "pet safe plant", "for my room",
                     "for my home", "for balcony", "for office",
                     "plants for low light", "plants for high light",
                     "plants for full sun", "plants for bedroom",
                     "plants for bathroom", "plants for office",
                     "which plants grow", "what plants grow",
                     "best suited", "best for", "good plant for"],
    "seasonal":     ["season", "seasonal", "monsoon", "rainy season",
                     "summer care", "winter care", "spring care",
                     "summer tips", "winter tips", "monsoon tips",
                     "autumn", "october", "june", "july", "december"],
    "temperature":  ["temperature", "cold tolerance", "heat tolerance",
                     "how cold", "how hot", "frost", "celsius", "tropics",
                     "ideal temperature", "minimum temp", "maximum temp",
                     "humid", "humidity", "climate range"],
    "growth":       ["growth", "grow faster", "growing slow", "track",
                     "height", "spread", "how big", "how tall", "size"],
    "faq":          ["why", "what causes", "how do i", "is it normal",
                     "can i", "should i", "do plants", "tips for"],
    "reminder":     ["remind", "schedule", "when should i", "how frequently",
                     "alert", "calendar", "routine"],
    "identify":     ["identify", "tell me about", "info about",
                     "information about", "details about",
                     "plant info", "plant details", "all about",
                     "what is this plant", "name of this plant"],
}


def detect_intent(question: str) -> str:
    """
    Detect intent using word-boundary aware matching.
    'hi' will NOT match inside 'hibiscus'.
    Priority order handles overlapping keywords (seasonal before temperature, etc.)
    """
    import re as _re
    q_padded = " " + question.lower() + " "

    def _matches(kw: str) -> bool:
        if " " in kw:
            return kw in q_padded
        return bool(_re.search(r'\b' + _re.escape(kw) + r'\b', q_padded))

    # Priority order prevents mis-fires (seasonal before temperature, reminder before watering, etc.)
    priority_order = [
        "greeting", "growth", "reminder", "seasonal", "pruning",
        "recommend", "medicinal", "herbal",
        "disease", "fertilizer", "soil", "sunlight",
        "watering", "temperature", "faq", "identify",
    ]
    for intent in priority_order:
        keywords = INTENTS.get(intent, [])
        if any(_matches(kw) for kw in keywords):
            return intent
    return "general"


# ══════════════════════════════════════════════════════════════
#  SECTION 3 — BUILT-IN KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════

# FAQ predefined answers
FAQ_KB = {
    "why are my leaves turning yellow": (
        "💛 Yellow leaves are one of the most common plant problems. Here are the main causes:\n\n"
        "1. 💧 **Overwatering** — most common cause. Check if soil is soggy.\n"
        "2. ☀️ **Too little light** — move plant to a brighter spot.\n"
        "3. 🧪 **Nutrient deficiency** — especially nitrogen. Use balanced fertilizer.\n"
        "4. 🌡️ **Temperature stress** — avoid cold drafts or heat vents.\n"
        "5. 🐛 **Pests** — check undersides of leaves for spider mites, aphids.\n"
        "6. 🌱 **Natural aging** — old lower leaves naturally yellow and drop.\n\n"
        "💡 **Fix:** Let soil dry between waterings, ensure proper drainage, and check for pests."
    ),
    "why are leaves falling": (
        "🍂 Leaf drop can happen for several reasons:\n\n"
        "1. 💧 Sudden change in watering routine\n"
        "2. 🌡️ Temperature shock or cold drafts\n"
        "3. ☀️ Moving plant to a low-light area\n"
        "4. 🪣 Overwatering → root rot → leaf drop\n"
        "5. 🏜️ Very dry indoor air (low humidity)\n\n"
        "💡 **Fix:** Keep plant in stable conditions. Avoid moving it frequently."
    ),
    "how to grow faster": (
        "🚀 To boost plant growth:\n\n"
        "1. ☀️ Ensure adequate light (most plants need 4–6 hrs of light)\n"
        "2. 💧 Water correctly — not too much, not too little\n"
        "3. 🧪 Fertilize monthly during growing season (spring–summer)\n"
        "4. 🌱 Use well-draining, nutrient-rich soil\n"
        "5. ✂️ Prune dead/yellowing leaves to redirect energy\n"
        "6. 🪣 Repot when root-bound (roots coming out of drainage holes)\n"
        "7. 🌡️ Maintain ideal temperature range for that species"
    ),
    "how to propagate": (
        "🌱 Common propagation methods:\n\n"
        "1. **Stem cuttings** — cut just below a node, place in water or soil\n"
        "2. **Leaf cuttings** — for succulents, Sansevierias, Begonias\n"
        "3. **Division** — split root clumps during repotting\n"
        "4. **Seeds** — sow in moist seedling mix, keep warm\n"
        "5. **Air layering** — for large woody stems\n\n"
        "💡 Best time: Spring/early summer when plants actively grow."
    ),
    "how to repot": (
        "🪣 Repotting guide:\n\n"
        "1. Choose a pot **1–2 inches larger** than current one\n"
        "2. Use fresh potting mix suited to your plant\n"
        "3. Water the plant a day before repotting\n"
        "4. Gently loosen roots, remove old soil\n"
        "5. Place in new pot, fill with soil, water lightly\n"
        "6. Keep in shade for 1 week after repotting\n\n"
        "⏰ **When to repot:** When roots circle the pot base or come out of drainage holes."
    ),
    "overwatering symptoms": (
        "💧 Signs of overwatering:\n\n"
        "• 🟡 Yellow, mushy, wilting leaves\n"
        "• 🦠 Mold/algae on soil surface\n"
        "• 🍄 Fungus gnats flying around soil\n"
        "• 🌱 Root rot (dark, smelly roots)\n"
        "• 💦 Waterlogged, heavy soil that never dries\n\n"
        "💡 **Fix:** Let soil dry completely, improve drainage, reduce watering frequency."
    ),
    "underwatering symptoms": (
        "🏜️ Signs of underwatering:\n\n"
        "• 🍂 Crispy, dry leaf edges and tips\n"
        "• 😔 Drooping, limp leaves\n"
        "• 🌵 Dry, cracked, pulling-away-from-pot soil\n"
        "• 🍁 Leaves curling inward\n\n"
        "💡 **Fix:** Water thoroughly until it drains out. Do not let plant sit in bone-dry soil."
    ),
}

# Disease → pest symptom to cause mapping (rule-based)
DISEASE_RULES = [
    {
        "symptoms": ["yellow leaves", "yellowing", "yellow spots"],
        "causes": ["overwatering", "nitrogen deficiency", "spider mites", "viral infection"],
        "solution": (
            "🔍 **Possible causes of yellow leaves:**\n"
            "• **Overwatering** → let soil dry, improve drainage\n"
            "• **Spider mites** → wipe leaves with neem oil solution\n"
            "• **Nitrogen deficiency** → apply balanced NPK fertilizer\n"
            "• **Root rot** → unpot, trim black roots, repot in fresh soil"
        ),
    },
    {
        "symptoms": ["white spots", "white powder", "powdery"],
        "causes": ["powdery mildew"],
        "solution": (
            "🍄 **Powdery Mildew detected:**\n"
            "• Spray with: 1 tsp baking soda + 1 litre water + few drops dish soap\n"
            "• Remove badly affected leaves\n"
            "• Improve air circulation\n"
            "• Avoid wetting leaves when watering"
        ),
    },
    {
        "symptoms": ["brown tips", "brown edges", "crispy tips"],
        "causes": ["underwatering", "low humidity", "fluoride toxicity"],
        "solution": (
            "🍂 **Brown leaf tips — possible causes:**\n"
            "• **Low humidity** → mist leaves or use pebble tray with water\n"
            "• **Underwatering** → water more regularly\n"
            "• **Fluoride in tap water** → use filtered/rainwater\n"
            "• **Over-fertilizing** → flush soil with plain water"
        ),
    },
    {
        "symptoms": ["drooping", "wilting", "droopy", "limp"],
        "causes": ["underwatering", "overwatering", "heat stress", "root rot"],
        "solution": (
            "😔 **Wilting / Drooping — possible causes:**\n"
            "• Check soil — **dry?** → water immediately\n"
            "• Check soil — **soggy?** → root rot possible, reduce watering\n"
            "• **Heat stress** → move away from direct afternoon sun\n"
            "• **Repotting shock** → keep in shade, water lightly"
        ),
    },
    {
        "symptoms": ["black spots", "dark spots", "black patches"],
        "causes": ["fungal infection", "bacterial leaf spot", "overwatering"],
        "solution": (
            "🔵 **Black / Dark spots — possible causes:**\n"
            "• **Fungal infection** → spray copper fungicide or neem oil\n"
            "• **Bacterial leaf spot** → remove infected leaves, avoid overhead watering\n"
            "• **Overwatering** → improve drainage, reduce frequency"
        ),
    },
    {
        "symptoms": ["bugs", "insects", "aphids", "tiny insects", "small bugs"],
        "causes": ["aphids", "scale insects", "mealybugs"],
        "solution": (
            "🐛 **Pest infestation — treatment:**\n"
            "• **Aphids** → spray with diluted dish soap solution (1 tsp/litre)\n"
            "• **Mealybugs** → dab with alcohol-soaked cotton swab\n"
            "• **Scale insects** → scrape off + neem oil spray\n"
            "• **General** → spray neem oil every 7 days for 3 weeks\n"
            "• Isolate the plant immediately to prevent spread!"
        ),
    },
    {
        "symptoms": ["root rot", "smelly roots", "mushy roots", "dark roots"],
        "causes": ["overwatering", "poor drainage"],
        "solution": (
            "🌱 **Root Rot — Treatment:**\n"
            "1. Remove plant from pot\n"
            "2. Trim all dark, mushy roots with sterile scissors\n"
            "3. Let roots air dry for 30 minutes\n"
            "4. Repot in fresh, well-draining soil\n"
            "5. Do NOT water for 3–4 days after repotting\n"
            "6. Ensure pot has drainage holes"
        ),
    },
    {
        "symptoms": ["spider mites", "webbing", "web on plant", "tiny red bugs"],
        "causes": ["spider mites"],
        "solution": (
            "🕷️ **Spider Mites — Treatment:**\n"
            "• Spray plant with strong water jet to dislodge mites\n"
            "• Apply neem oil spray (2ml neem + 1L water + soap)\n"
            "• Increase humidity — mites hate moisture\n"
            "• Repeat every 5–7 days for 3 weeks\n"
            "• Remove badly infested leaves"
        ),
    },
]

# Seasonal care tips (India-specific)
SEASONAL_TIPS = {
    "summer": (
        "☀️ **Summer Care Tips (India — March to June):**\n\n"
        "💧 **Watering:** Increase frequency — water daily for most plants, "
        "twice daily in peak heat (40°C+)\n"
        "☀️ **Sunlight:** Move indoor plants away from hot west-facing windows\n"
        "💦 **Humidity:** Mist leaves in morning; use pebble trays with water\n"
        "🌱 **Fertilizing:** Feed every 2 weeks during active growth\n"
        "✂️ **Pruning:** Good time to prune after flowering\n"
        "🪣 **Repotting:** Ideal season — repot before peak summer heat\n"
        "⚠️ **Watch for:** Spider mites thrive in hot, dry conditions"
    ),
    "monsoon": (
        "🌧️ **Monsoon Care Tips (India — July to September):**\n\n"
        "💧 **Watering:** Reduce significantly — rain + humidity = easy overwatering\n"
        "☀️ **Sunlight:** Ensure plants still get indirect light on cloudy days\n"
        "🍄 **Fungus:** Improve air circulation; avoid water on leaves at night\n"
        "🐛 **Pests:** Check weekly for fungus gnats, slugs, and mealybugs\n"
        "🌱 **Fertilizing:** Reduce frequency — roots absorb less in wet soil\n"
        "🪴 **Outdoor plants:** Ensure pots don't sit in standing water\n"
        "✂️ **Pruning:** Remove dead/diseased growth immediately"
    ),
    "winter": (
        "❄️ **Winter Care Tips (India — November to February):**\n\n"
        "💧 **Watering:** Reduce frequency — most plants need 50% less water\n"
        "☀️ **Sunlight:** Move plants closer to south-facing windows for more light\n"
        "🌡️ **Temperature:** Keep tropical plants away from cold drafts & ACs\n"
        "🧪 **Fertilizing:** Stop or minimise — plants are in rest phase\n"
        "🪣 **Repotting:** Avoid — wait till spring\n"
        "💦 **Humidity:** Indoor heating reduces humidity — mist leaves occasionally\n"
        "✂️ **Pruning:** Minimal — just remove dead leaves"
    ),
    "spring": (
        "🌸 **Spring Care Tips (India — February to March):**\n\n"
        "🌱 **Growth phase begins** — plants wake up and grow actively\n"
        "💧 **Watering:** Gradually increase watering frequency\n"
        "🧪 **Fertilizing:** Resume monthly feeding with balanced NPK\n"
        "✂️ **Pruning:** Best time — shape plants before growth flush\n"
        "🪣 **Repotting:** Ideal time to repot root-bound plants\n"
        "🌿 **Propagation:** Best season for cuttings and division"
    ),
}

# Fertilizer guide by plant type
FERTILIZER_GUIDE = {
    "general": (
        "🧪 **General Fertilizer Guide:**\n\n"
        "📊 **NPK Explained:**\n"
        "• **N (Nitrogen)** — promotes green leafy growth\n"
        "• **P (Phosphorus)** — supports roots and flowering\n"
        "• **K (Potassium)** — overall plant health and disease resistance\n\n"
        "⏰ **When to Fertilize:**\n"
        "• Growing season (spring–summer): Every 2–4 weeks\n"
        "• Monsoon: Every 4–6 weeks\n"
        "• Winter (rest phase): Stop or once in 6–8 weeks\n\n"
        "🌿 **Organic Options:**\n"
        "• Vermicompost — excellent all-rounder\n"
        "• Cow dung manure — great NPK balance\n"
        "• Banana peel — rich in potassium\n"
        "• Epsom salt (1 tsp/litre) — magnesium for lush green leaves\n"
        "• Onion peel water — potassium boost\n\n"
        "⚠️ **Avoid:** Over-fertilizing — causes root burn and leaf drop"
    ),
    "flowering": (
        "🌸 **Fertilizer for Flowering Plants:**\n\n"
        "• Use high-phosphorus fertilizer (e.g., NPK 10:30:20)\n"
        "• Feed every 2 weeks during bud formation\n"
        "• Potassium helps with flower colour and fragrance\n"
        "• Bone meal is excellent organic option\n"
        "• Stop feeding after flowering season ends"
    ),
    "succulents": (
        "🌵 **Fertilizer for Succulents & Cacti:**\n\n"
        "• Very light feeding — once every 2 months in growing season\n"
        "• Use diluted liquid fertilizer (half strength)\n"
        "• High potassium, low nitrogen (NPK like 5:10:10)\n"
        "• Never fertilize in winter\n"
        "• Compost tea works well organically"
    ),
}

# Watering schedules
WATERING_SCHEDULES = {
    "succulent":    "🌵 Every 14–21 days. Water deeply, then let soil dry completely.",
    "cactus":       "🌵 Every 21–30 days in summer. Once a month or less in winter.",
    "tropical":     "🌴 Every 5–7 days. Keep soil slightly moist. Mist leaves.",
    "fern":         "🌿 Every 2–3 days. Never let soil dry out. High humidity needed.",
    "herb":         "🌱 Every 2–3 days. Keep soil moist but well-drained.",
    "orchid":       "🌸 Once a week. Let roots dry between watering. Never sit in water.",
    "palm":         "🌴 Every 5–7 days. Water thoroughly, allow drainage.",
    "bamboo":       "🎋 Every 3–5 days. Likes consistently moist soil.",
    "default":      "💧 Every 5–7 days for most indoor plants. Check soil before watering.",
}

# Plant type identifier from name
PLANT_TYPE_HINTS = {
    "succulent":    ["aloe", "echeveria", "sedum", "haworthia", "gasteria", "crassula"],
    "cactus":       ["cactus", "cacti", "cereus", "mammillaria", "opuntia", "euphorbia"],
    "tropical":     ["monstera", "philodendron", "pothos", "alocasia", "colocasia",
                     "banana", "heliconia", "anthurium", "calathea"],
    "fern":         ["fern", "asplenium", "pteris", "nephrolepis", "adiantum"],
    "herb":         ["tulsi", "mint", "basil", "coriander", "curry", "lemon grass",
                     "rosemary", "thyme", "sage"],
    "orchid":       ["orchid", "dendrobium", "vanda", "phalaenopsis", "cymbidium"],
    "palm":         ["palm", "chamaedorea", "livistona", "roystonea", "cocos"],
    "bamboo":       ["bamboo", "bambusa", "dendrocalamus"],
}

# Medicinal/herbal knowledge base
MEDICINAL_KB = {
    "tulsi": {
        "common_name": "Holy Basil / Tulsi",
        "uses": "Immunity booster, cold & cough relief, stress reduction, anti-inflammatory",
        "ayurveda": "Called 'Queen of Herbs' in Ayurveda. Used in Rasayana (rejuvenation therapy)",
        "how_to_use": "Chew 5–7 fresh leaves daily. Make tea with ginger and honey.",
        "caution": "Avoid during pregnancy. May slow blood clotting.",
    },
    "neem": {
        "common_name": "Neem / Indian Lilac",
        "uses": "Antibacterial, antifungal, anti-diabetic, skin diseases, dental care",
        "ayurveda": "All parts (leaf, bark, seed, oil) used in Ayurveda for centuries",
        "how_to_use": "Neem leaf paste for skin. Neem oil for pest control. Chew twig as toothbrush.",
        "caution": "Not for pregnant women. High doses are toxic.",
    },
    "aloe": {
        "common_name": "Aloe Vera",
        "uses": "Skin healing, burn relief, digestive aid, hair growth, sunburn treatment",
        "ayurveda": "Known as 'Ghritkumari'. Used in Ayurveda for pitta (heat) disorders.",
        "how_to_use": "Apply fresh gel to skin/burns. Drink 30ml aloe juice daily for digestion.",
        "caution": "Do not consume large amounts internally. Avoid during pregnancy.",
    },
    "turmeric": {
        "common_name": "Turmeric / Haldi",
        "uses": "Anti-inflammatory (curcumin), antioxidant, wound healing, joint pain, digestion",
        "ayurveda": "Essential in Ayurveda and Indian cooking. 'Golden spice of life'.",
        "how_to_use": "Golden milk (turmeric + milk + pepper). Apply paste on wounds.",
        "caution": "High doses can cause stomach upset. May interfere with blood thinners.",
    },
    "moringa": {
        "common_name": "Moringa / Drumstick Tree",
        "uses": "Highly nutritious — rich in Vitamin A, C, calcium. Anti-diabetic, anti-inflammatory.",
        "ayurveda": "Used in Ayurveda for over 300 diseases. All parts are edible.",
        "how_to_use": "Eat leaves as vegetable/powder. Drumstick pods in sambar. Seeds for water purification.",
        "caution": "Avoid root extracts during pregnancy.",
    },
    "ashwagandha": {
        "common_name": "Ashwagandha / Indian Ginseng",
        "uses": "Adaptogen — reduces stress & anxiety, boosts energy, testosterone, memory",
        "ayurveda": "One of the most important herbs in Ayurveda. Rasayana herb.",
        "how_to_use": "1 tsp powder in warm milk with honey before bed.",
        "caution": "Avoid during pregnancy. May interact with thyroid/diabetes medications.",
    },
    "brahmi": {
        "common_name": "Brahmi / Water Hyssop",
        "uses": "Nootropic — improves memory, focus, reduces anxiety, Alzheimer's support",
        "ayurveda": "Used in Ayurveda for brain health (medhya rasayana).",
        "how_to_use": "Brahmi oil for scalp massage. Brahmi powder in warm water.",
        "caution": "May cause nausea in high doses. Not for very young children.",
    },
    "curry leaf": {
        "common_name": "Curry Leaf / Murraya koenigii",
        "uses": "Anti-diabetic, digestive aid, hair growth, antioxidant, controls cholesterol",
        "ayurveda": "Used in South Indian cooking and folk medicine.",
        "how_to_use": "Add fresh leaves to cooking. Drink curry leaf juice for diabetes management.",
        "caution": "Generally safe when used in cooking. No major cautions.",
    },
    "amla": {
        "common_name": "Indian Gooseberry / Amla",
        "uses": "Highest natural Vitamin C. Immunity, hair growth, digestion, anti-ageing.",
        "ayurveda": "Most important Rasayana in Ayurveda. Used in Chyawanprash.",
        "how_to_use": "Eat fresh, as juice, or dried powder (1 tsp/day).",
        "caution": "May lower blood sugar. Consult doctor if diabetic.",
    },
    "ginger": {
        "common_name": "Ginger / Adrak",
        "uses": "Digestive aid, anti-nausea, anti-inflammatory, cold relief, joint pain",
        "ayurveda": "Called 'Vishwabheshaj' (universal medicine) in Ayurveda.",
        "how_to_use": "Fresh ginger tea. Add to cooking. Ginger + honey for cold.",
        "caution": "Avoid large amounts if on blood thinners or if pregnant.",
    },
    "lemongrass": {
        "common_name": "Lemongrass / Cymbopogon",
        "uses": "Digestive aid, anxiety relief, mosquito repellent, fever reduction, skin care",
        "ayurveda": "Used in Ayurvedic teas (kadha) for digestion and immunity.",
        "how_to_use": "Lemongrass tea. Add to cooking. Essential oil for aromatherapy.",
        "caution": "Generally safe. High amounts of essential oil may irritate skin.",
    },
}


# ══════════════════════════════════════════════════════════════
#  SECTION 4 — MAIN CHATBOT CLASS
# ══════════════════════════════════════════════════════════════

class PlantChatbot:
    """
    Fully offline Smart Plant Chatbot.
    Uses TF-IDF + cosine similarity for plant retrieval.
    All answers are rule-based / template-driven (no LLM API needed).
    """

    def __init__(self,
                 indian_csv:    str = "indianplants_cleaned_v4.csv",
                 house_csv:     str = "house_plants.csv"):

        print("🌿 Initialising Smart Plant Chatbot…")

        # ── Load datasets ─────────────────────────────────────
        frames = []
        for path, label in [(indian_csv, "indianplants_cleaned_v4.csv"),
                             (house_csv,  "house_plants.csv")]:
            try:
                df = pd.read_csv(path).fillna("")
                frames.append(df)
                print(f"  ✅ {label} loaded ({len(df)} rows)")
            except Exception as e:
                print(f"  ⚠️  {label} not found — skipping ({e})")

        if not frames:
            raise RuntimeError("❌ No plant CSV found. Check file paths.")

        self.data = pd.concat(frames, ignore_index=True).fillna("")

        # Standardise column names
        if "Soil Type" in self.data.columns:
            self.data.rename(columns={"Soil Type": "Soil"}, inplace=True)

        # ── Build rich text documents ─────────────────────────
        self.documents   = []
        self.plant_names = []   # parallel list of lowercase plant names

        for _, row in self.data.iterrows():
            doc  = self._build_document(row)
            name = _clean(str(row.get("PlantName", ""))).lower()
            self.documents.append(doc)
            self.plant_names.append(name)

        # ── TF-IDF vectoriser ─────────────────────────────────
        print("  🔢 Building TF-IDF index…")
        self.tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            max_features=20000,
        )
        self.tfidf_matrix = self.tfidf.fit_transform(self.documents)
        print(f"  ✅ Indexed {len(self.documents)} plant documents")

        # ── Conversation memory & growth log ──────────────────
        self.chat_history: list[str] = []
        self.growth_log:   list[dict] = []   # {date, plant, height_cm, notes}

        print("✅ Plant Chatbot ready!\n")


    # ──────────────────────────────────────────────────────────
    #  BUILD DOCUMENT per plant row
    # ──────────────────────────────────────────────────────────
    def _build_document(self, row) -> str:
        def g(f): return _clean(str(row.get(f, "")))

        name     = g("PlantName")
        climate  = g("ClimateRange")
        price    = g("Price")
        pet      = g("PetSafe")
        space    = g("SpaceRequired")
        maint    = g("Maintenance")
        soil     = g("Soil")
        sunlight = g("Sunlight")
        soil_ph  = g("SoilPH")
        min_t    = g("MinTemp")
        max_t    = g("MaxTemp")
        watering = g("Watering")
        medicinal= g("Medicinal")

        temp_str = f"{min_t}–{max_t} °C" if min_t and max_t else climate

        # Derive watering from maintenance text if column missing
        if not watering:
            ml = maint.lower()
            if "wet" in ml or "moist" in ml:
                watering = "Keep soil consistently moist"
            elif "drought" in ml:
                watering = "Drought tolerant — water sparingly every 2–3 weeks"
            elif "occasional" in ml:
                watering = "Water occasionally — every 7–10 days"
            elif "regular" in ml:
                watering = "Regular watering — every 5–7 days"
            else:
                watering = "Moderate — water every 7 days"

        # Medicinal enrichment from built-in KB
        name_lower = name.lower()
        med_extra  = ""
        for key, info in MEDICINAL_KB.items():
            if key in name_lower:
                med_extra = (f"Medicinal Uses: {info['uses']}. "
                             f"Ayurvedic: {info['ayurveda']}. "
                             f"How to use: {info['how_to_use']}")
                break

        lines = [
            f"Plant Name: {name}",
            f"Sunlight: {sunlight or 'Partial shade'}",
            f"Watering: {watering}",
            f"Maintenance: {maint}",
            f"Space Required: {space}",
            f"Soil Type: {soil}" + (f" | pH: {soil_ph}" if soil_ph else ""),
            f"Temperature: {temp_str}",
            f"Climate: {climate}",
            f"Pet Safety: {_pet_label(pet)}",
            f"Price: ₹{price}" if price else "",
        ]
        if medicinal:
            lines.append(f"Medicinal: {medicinal}")
        if med_extra:
            lines.append(med_extra)

        return "\n".join(l for l in lines if l.strip())


    # ──────────────────────────────────────────────────────────
    #  RETRIEVAL — TF-IDF cosine similarity
    # ──────────────────────────────────────────────────────────
    def _retrieve(self, query: str, top_k: int = 5,
                  threshold: float = 0.05) -> list[dict]:
        """Return list of {name, doc, score} for top matching plants."""
        # Priority: exact plant name match
        exact_hits = []
        q_lower = query.lower()
        for i, pname in enumerate(self.plant_names):
            main = pname.split("(")[0].strip()
            if main and len(main) > 3 and main in q_lower:
                exact_hits.append({
                    "name":  self.plant_names[i],
                    "doc":   self.documents[i],
                    "score": 1.0,
                    "row":   self.data.iloc[i],
                })
                if len(exact_hits) >= top_k:
                    break

        if exact_hits:
            return exact_hits

        # Semantic via TF-IDF
        q_vec  = self.tfidf.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        top_i  = scores.argsort()[-top_k:][::-1]

        results = []
        for i in top_i:
            if scores[i] >= threshold:
                results.append({
                    "name":  self.plant_names[i],
                    "doc":   self.documents[i],
                    "score": float(scores[i]),
                    "row":   self.data.iloc[i],
                })
        return results


    # ──────────────────────────────────────────────────────────
    #  PLANT TYPE DETECTION from name
    # ──────────────────────────────────────────────────────────
    def _get_plant_type(self, name: str) -> str:
        n = name.lower()
        for ptype, hints in PLANT_TYPE_HINTS.items():
            if any(h in n for h in hints):
                return ptype
        return "default"


    # ──────────────────────────────────────────────────────────
    #  INTENT HANDLERS
    # ──────────────────────────────────────────────────────────

    def _handle_greeting(self) -> str:
        return (
            "🌿 **Hello! I'm your Smart Plant Assistant!**\n\n"
            "I can help you with:\n"
            "💧 Watering schedules & tips\n"
            "☀️ Sunlight requirements\n"
            "🌱 Soil, potting & fertilizer advice\n"
            "🐛 Disease & pest diagnosis\n"
            "✂️ Pruning & maintenance\n"
            "🏥 Medicinal & herbal plant uses\n"
            "🌿 Plant recommendations\n"
            "🌍 Seasonal care (India — summer/monsoon/winter)\n"
            "📅 Care reminders & growth tracking\n\n"
            "Ask me anything! 😊"
        )

    def _handle_watering(self, question: str, hits: list) -> str:
        q = question.lower()

        # Check for specific plant
        if hits:
            row  = hits[0]["row"]
            name = _clean(str(row.get("PlantName", "")))
            doc  = hits[0]["doc"]
            ptype = self._get_plant_type(name)
            schedule = WATERING_SCHEDULES.get(ptype, WATERING_SCHEDULES["default"])
            maint = _clean(str(row.get("Maintenance", "")))
            climate = _clean(str(row.get("ClimateRange", "")))

            return (
                f"💧 **Watering Guide — {name}**\n\n"
                f"⏰ **Schedule:** {schedule}\n\n"
                f"🌱 **Maintenance note:** {maint}\n\n"
                f"🌡️ **Climate:** {climate}\n\n"
                "🔁 **Seasonal adjustments (India):**\n"
                "• ☀️ Summer — water daily or every 2 days\n"
                "• 🌧️ Monsoon — reduce by 50%, check drainage\n"
                "• ❄️ Winter — water every 10–14 days\n\n"
                "⚠️ **Golden rule:** Always check soil first — "
                "stick finger 1 inch into soil. Water only if dry."
            )

        # Overwatering / underwatering questions
        if "overwater" in q or "too much" in q:
            return FAQ_KB.get("overwatering symptoms",
                              "💧 Overwatering causes yellow leaves, root rot, and fungus gnats.")
        if "underwater" in q or "too little" in q or "forget" in q:
            return FAQ_KB.get("underwatering symptoms",
                              "🏜️ Underwatering causes crispy tips, drooping, and dry soil.")

        return (
            "💧 **General Watering Guide:**\n\n"
            "🌵 Succulents/Cacti — Every 14–21 days\n"
            "🌴 Tropical plants — Every 5–7 days\n"
            "🌿 Ferns / Moisture-lovers — Every 2–3 days\n"
            "🌸 Orchids — Once a week\n"
            "🎋 Bamboo — Every 3–5 days\n"
            "🌱 General indoor — Every 5–7 days\n\n"
            "💡 **Pro tip:** Water in the morning. Always check soil "
            "moisture before watering — overwatering is the #1 plant killer!\n\n"
            "Ask me about a specific plant for exact advice!"
        )

    def _handle_sunlight(self, question: str, hits: list) -> str:
        q = question.lower()

        # ── Case 1: asking about specific plant's sunlight ──────────────
        # Check if a specific plant name appears in the query
        specific_plant = None
        for h in hits:
            pname_full = h["name"]
            pname_main = pname_full.split("(")[0].strip()
            # Check main name in query
            if pname_main and len(pname_main) > 4 and pname_main in q:
                specific_plant = h
                break
            # Check common names inside parentheses (e.g. "neem" in "(Indian Neem Tree, Neem)")
            # Also check each word of the query against full plant name
            import re as _re2
            q_words = [_re2.sub(r"[^a-z]","",w) for w in q.split()]
            q_words = [w for w in q_words if len(w) >= 4
                       and w not in ("what","sunlight","need","does","require",
                                     "requirement","light","plant","best","for",
                                     "the","this","that","which","when","where")]
            if q_words and any(w in pname_full for w in q_words):
                if h["score"] > 0.10:
                    specific_plant = h
                    break

        if specific_plant:
            row   = specific_plant["row"]
            name  = _clean(str(row.get("PlantName", "")))
            maint = _clean(str(row.get("Maintenance", "")))
            climate = _clean(str(row.get("ClimateRange", "")))

            # Derive sunlight from maintenance text (since Sunlight col = all "Partial shade")
            ml = maint.lower()
            if "full sun" in ml or "direct sun" in ml:
                sun_desc = "Full Sun ☀️ — 6–8 hours direct sunlight daily"
                placement = "South or west-facing window / outdoors"
            elif "shade" in ml or "low light" in ml or "indirect" in ml:
                sun_desc = "Partial Shade / Indirect Light 🌤️ — 3–4 hours soft light"
                placement = "East-facing window or well-lit indoor spot"
            else:
                sun_desc = "Bright Indirect Light 🌤️"
                placement = "East or north-facing window, avoid harsh afternoon sun"

            return (
                f"☀️ **Sunlight Requirements — {name}**\n\n"
                f"🌤️ **Light Requirement:** {sun_desc}\n"
                f"🏠 **Best Placement:** {placement}\n"
                f"🌏 **Climate:** {climate}\n\n"
                "💡 **Tips:**\n"
                "• Rotate plant 90° every 2 weeks for even growth\n"
                "• Wipe dusty leaves — cleaner leaves absorb more light\n"
                "• Signs of too much sun: brown scorched patches on leaves\n"
                "• Signs of too little sun: leggy, pale, yellowing new growth"
            )

        # ── Case 2: asking for a LIST of plants by light category ────────
        df = self.data.copy()

        if any(kw in q for kw in ["low light", "no light", "dark", "shade", "shady", "indoor low"]):
            category = "Low Light"
            mask = df["Maintenance"].str.lower().str.contains(
                "shade|low light|indirect|shaded|shadow|shade tolerant|shade-loving", na=False)
            icon = "🌑"
            tip = "Perfect for north-facing rooms, bathrooms, or corners away from windows."

        elif any(kw in q for kw in ["full sun", "high light", "bright light", "direct sun",
                                     "maximum light", "lots of light", "most light"]):
            category = "Full Sun / High Light"
            mask = df["Maintenance"].str.lower().str.contains(
                "full sun|direct sun|sunny|bright sun|sun-loving|high light", na=False)
            icon = "☀️"
            tip = "Place in south or west-facing windows. These plants love 6–8 hrs of direct sunlight."

        elif any(kw in q for kw in ["partial", "medium light", "indirect", "bright indirect"]):
            category = "Partial Shade / Indirect Light"
            mask = df["Maintenance"].str.lower().str.contains(
                "partial shade|indirect|bright indirect|partial sun", na=False)
            icon = "🌤️"
            tip = "Best near east-facing windows. Avoid harsh afternoon direct sun."

        else:
            # Generic sunlight guide
            return (
                "☀️ **Sunlight Guide — Plants by Light Level:**\n\n"
                "🌑 **Low Light Plants (shade-tolerant):**\n"
                "   Ask: *'Which plants grow in low light?'* for a full list from my database\n\n"
                "🌤️ **Indirect/Partial Shade Plants:**\n"
                "   Ask: *'Which plants need partial shade?'*\n\n"
                "☀️ **Full Sun Plants:**\n"
                "   Ask: *'Which plants need full sun?'*\n\n"
                "🏠 **India Window Guide:**\n"
                "• South-facing — brightest (full sun succulents, cacti)\n"
                "• East-facing — morning sun (ideal for most indoor plants)\n"
                "• West-facing — afternoon sun (medium light plants)\n"
                "• North-facing — low light (ferns, pothos, dracaena)\n\n"
                "Ask about a specific plant or light level for exact recommendations!"
            )

        matched = df[mask]
        if matched.empty:
            matched = df.sample(5, random_state=7)

        sample = matched.sample(min(6, len(matched)), random_state=42)

        result = f"{icon} **Plants Best Suited for {category}** ({len(matched)} found in database):\n\n"
        for _, row in sample.iterrows():
            pname = _clean(str(row.get("PlantName", "Unknown")))
            maint = _clean(str(row.get("Maintenance", "")))[:55]
            space = _clean(str(row.get("SpaceRequired", "")))[:35]
            price = _clean(str(row.get("Price", "")))
            pet   = "✅ Pet safe" if any(k in str(row.get("PetSafe","")).lower()
                                         for k in ["safe","yes","non-toxic"]) else "⚠️ Check pet safety"
            result += (
                f"🌿 **{pname}**\n"
                f"   💧 {maint}\n"
                f"   🏡 {space}  💰 ₹{price}  {pet}\n\n"
            )
        result += f"💡 {tip}\n"
        result += f"\n📋 Total {category} plants in database: **{len(matched)}**\n"
        result += "\n💬 Ask about any plant for full care details!"
        return result

    def _handle_soil(self, question: str, hits: list) -> str:
        q = question.lower()

        if hits:
            row  = hits[0]["row"]
            name = _clean(str(row.get("PlantName", "")))
            soil = _clean(str(row.get("Soil", "")))
            ph   = _clean(str(row.get("SoilPH", "")))

            return (
                f"🌱 **Soil & Potting Guide — {name}**\n\n"
                f"🪴 **Soil Type:** {soil}\n"
                f"⚗️ **Ideal pH:** {ph or '6.0–7.0'}\n\n"
                "✅ **Repotting guide:**\n"
                "• Repot every 1–2 years or when roots circle the base\n"
                "• Choose pot 1–2 inches larger than current\n"
                "• Always use pots with drainage holes\n"
                "• Best time: Spring (Feb–March in India)\n\n"
                "🧪 **DIY potting mix (general):**\n"
                "50% garden soil + 30% compost + 20% coarse sand"
            )

        if "repot" in q:
            return FAQ_KB.get("how to repot", "🪣 Repot in spring, into a slightly larger pot with fresh soil.")

        return (
            "🌱 **Soil Guide for Common Plant Types:**\n\n"
            "🌵 Succulents/Cacti — Sandy, fast-draining (50% sand + 50% soil)\n"
            "🌿 Tropical plants — Rich, well-draining (compost + perlite)\n"
            "🌸 Flowering plants — Fertile loamy soil, slightly acidic (pH 6–6.5)\n"
            "🌴 Palms — Sandy loam with good drainage\n"
            "🌱 Vegetables/Herbs — Rich compost-heavy mix\n\n"
            "🧪 **Soil pH guide:**\n"
            "• pH 5.5–6.5 — most indoor plants\n"
            "• pH 6.5–7.5 — vegetables, herbs\n"
            "• pH 4.5–5.5 — acid lovers (azaleas, gardenias)\n\n"
            "Ask me about a specific plant for exact soil recommendations!"
        )

    def _handle_fertilizer(self, question: str, hits: list) -> str:
        q = question.lower()

        if hits:
            row  = hits[0]["row"]
            name = _clean(str(row.get("PlantName", "")))
            soil = _clean(str(row.get("Soil", "")))

            # Extract NPK from soil text
            npk_match = re.search(r"N:P:K\s*=\s*([\d:]+)", soil)
            npk = npk_match.group(1) if npk_match else "3:1:2"

            ptype = self._get_plant_type(name)
            if ptype in FERTILIZER_GUIDE:
                return FERTILIZER_GUIDE[ptype]

            return (
                f"🧪 **Fertilizer Guide — {name}**\n\n"
                f"📊 **Recommended NPK:** {npk}\n\n"
                "⏰ **Schedule:**\n"
                "• Spring–Summer (growing season): Every 2–3 weeks\n"
                "• Monsoon: Every 4–6 weeks\n"
                "• Winter (rest): Once in 6–8 weeks or skip\n\n"
                "🌿 **Organic options:** Vermicompost, cow dung manure, banana peel water\n\n"
                "⚠️ Always water before fertilizing to avoid root burn!"
            )

        ptype_q = "succulents" if "succulent" in q or "cactus" in q else \
                  "flowering"  if "flower" in q else "general"
        return FERTILIZER_GUIDE.get(ptype_q, FERTILIZER_GUIDE["general"])

    def _handle_disease(self, question: str, hits: list) -> str:
        q = question.lower()

        # Match against rule-based disease rules
        for rule in DISEASE_RULES:
            if any(sym in q for sym in rule["symptoms"]):
                return rule["solution"]

        # Check FAQ
        for faq_q, faq_a in FAQ_KB.items():
            if any(word in q for word in faq_q.split()):
                return faq_a

        # Generic pest/disease guide
        return (
            "🐛 **Common Plant Diseases & Pests — India:**\n\n"
            "🟡 **Yellow leaves** → overwatering, low light, or nitrogen deficiency\n"
            "🍂 **Brown tips** → low humidity, underwatering, fluoride in water\n"
            "⬛ **Black spots** → fungal infection (spray neem oil)\n"
            "🍄 **White powder** → powdery mildew (baking soda spray)\n"
            "🐛 **Aphids** → spray dish soap + water solution\n"
            "🕷️ **Spider mites** → neem oil + increase humidity\n"
            "🦗 **Fungus gnats** → let soil dry, add cinnamon powder on soil\n"
            "🌱 **Root rot** → repot in fresh soil, trim rotten roots\n\n"
            "💊 **Universal cure: Neem oil spray** (2ml + 1L water + 2 drops soap)\n"
            "Apply every 7 days for 3 weeks.\n\n"
            "Tell me your specific symptom for a detailed diagnosis!"
        )

    def _handle_pruning(self, question: str, hits: list) -> str:
        if hits:
            row  = hits[0]["row"]
            name = _clean(str(row.get("PlantName", "")))
            maint = _clean(str(row.get("Maintenance", "")))

            return (
                f"✂️ **Pruning & Maintenance — {name}**\n\n"
                f"🔧 **Maintenance level:** {maint}\n\n"
                "✂️ **When to prune:**\n"
                "• Spring (Feb–March) — best time for major pruning\n"
                "• After flowering — trim spent blooms\n"
                "• Anytime — remove dead, yellow, or diseased leaves\n\n"
                "🛠️ **How to prune:**\n"
                "• Use clean, sharp scissors or pruning shears\n"
                "• Cut just above a leaf node (joint)\n"
                "• Remove no more than 1/3 of plant at once\n"
                "• Apply cinnamon powder on cuts to prevent infection\n\n"
                "💡 **Tip:** Pruning stimulates bushy, fuller growth!"
            )

        return (
            "✂️ **General Pruning Guide:**\n\n"
            "⏰ **Best time:** Spring (Feb–March) in India\n\n"
            "📋 **What to remove:**\n"
            "• Dead or yellowing leaves\n"
            "• Damaged or diseased branches\n"
            "• Crossing or crowded branches\n"
            "• Spent flowers (deadheading)\n\n"
            "🛠️ **Tools needed:**\n"
            "• Sharp, clean pruning shears\n"
            "• Gloves (for thorny/toxic plants)\n"
            "• Isopropyl alcohol to sterilise blades\n\n"
            "⚠️ **Never cut more than 1/3 of the plant at once** — causes stress!\n\n"
            "💡 **After pruning:** Place in partial shade for 3–5 days."
        )

    def _handle_medicinal(self, question: str, hits: list) -> str:
        q = question.lower()

        # Check built-in medicinal KB
        for key, info in MEDICINAL_KB.items():
            if key in q:
                return (
                    f"🏥 **{info['common_name']} — Medicinal Uses**\n\n"
                    f"✅ **Uses:** {info['uses']}\n\n"
                    f"📖 **Ayurvedic significance:** {info['ayurveda']}\n\n"
                    f"🍵 **How to use:** {info['how_to_use']}\n\n"
                    f"⚠️ **Caution:** {info['caution']}\n\n"
                    "_Always consult a qualified Ayurvedic practitioner "
                    "or doctor before using plants medicinally._"
                )

        # Use CSV data
        if hits:
            row  = hits[0]["row"]
            name = _clean(str(row.get("PlantName", "")))
            med  = _clean(str(row.get("Medicinal", "")))

            if med:
                return (
                    f"🏥 **Medicinal Uses — {name}**\n\n"
                    f"✅ {med}\n\n"
                    "⚠️ _Always consult a qualified doctor or Ayurvedic practitioner "
                    "before using any plant medicinally._"
                )

            # Check name against KB
            name_l = name.lower()
            for key, info in MEDICINAL_KB.items():
                if key in name_l:
                    return (
                        f"🏥 **{name} — Medicinal Uses**\n\n"
                        f"✅ **Uses:** {info['uses']}\n\n"
                        f"📖 **Ayurvedic:** {info['ayurveda']}\n\n"
                        f"🍵 **How to use:** {info['how_to_use']}\n\n"
                        f"⚠️ **Caution:** {info['caution']}\n\n"
                        "_Consult a doctor before medicinal use._"
                    )

        return (
            "🏥 **Common Medicinal Plants of India:**\n\n"
            "🌿 **Tulsi** — Immunity, cold/cough, stress relief\n"
            "🌱 **Neem** — Antibacterial, skin diseases, dental care\n"
            "💚 **Aloe Vera** — Skin healing, burns, digestive aid\n"
            "🟡 **Turmeric** — Anti-inflammatory, wound healing\n"
            "🌳 **Moringa** — Rich in vitamins, anti-diabetic\n"
            "🍀 **Ashwagandha** — Stress relief, energy booster\n"
            "🧠 **Brahmi** — Memory, focus, anxiety relief\n"
            "🍋 **Amla** — Vitamin C, hair growth, immunity\n"
            "🫚 **Ginger** — Digestion, nausea, joint pain\n"
            "🌾 **Lemongrass** — Digestion, mosquito repellent\n\n"
            "⚠️ _Always consult a doctor before medicinal use._\n\n"
            "Ask me about any specific plant!"
        )

    def _handle_herbal(self, question: str, hits: list) -> str:
        q = question.lower()

        for key, info in MEDICINAL_KB.items():
            if key in q:
                return (
                    f"🌿 **{info['common_name']} — Herbal Uses**\n\n"
                    f"🍵 **Uses:** {info['uses']}\n\n"
                    f"🧑‍🍳 **How to use:** {info['how_to_use']}\n\n"
                    "💡 **Growing tip:** Most herbs need 4–6 hours of sunlight "
                    "and well-draining soil. Great for balcony gardens!"
                )

        return (
            "🌿 **Popular Herbs to Grow at Home (India):**\n\n"
            "🌱 **Tulsi (Holy Basil)** — Teas, immunity kadha\n"
            "🍋 **Lemongrass** — Teas, Asian cooking\n"
            "🧅 **Curry Leaf** — South Indian cooking, hair oil\n"
            "🌿 **Mint** — Chutneys, teas, mojito!\n"
            "🧄 **Coriander** — Indian cooking staple\n"
            "🌾 **Fenugreek** — Dal, diabetes management\n"
            "🫚 **Ginger** — Tea, cooking, nausea relief\n"
            "🟡 **Turmeric** — Cooking, medicine, skin care\n\n"
            "🪴 **Growing tips for herbs:**\n"
            "• Use small pots with good drainage\n"
            "• 4–6 hours of morning sunlight\n"
            "• Water every 2–3 days\n"
            "• Harvest regularly to promote bushy growth\n\n"
            "Ask me about a specific herb!"
        )

    def _handle_recommend(self, question: str, hits: list) -> str:
        q = question.lower()
        df = self.data.copy()

        filters = []

        # ── Filter by light level ────────────────────────────────────────
        if any(kw in q for kw in ["low light", "no light", "dark room", "shady", "shade",
                                   "no sunlight", "without sunlight", "less light"]):
            df = df[df["Maintenance"].str.lower().str.contains(
                "shade|low light|indirect|shaded|shade tolerant|shade-loving", na=False)]
            filters.append("low light / shade tolerant")
        elif any(kw in q for kw in ["full sun", "high light", "direct sun", "bright light",
                                     "maximum light", "lots of sun", "outdoor sun"]):
            df = df[df["Maintenance"].str.lower().str.contains(
                "full sun|direct sun|sunny|bright sun|sun-loving", na=False)]
            filters.append("full sun / high light")

        # ── Filter by experience ─────────────────────────────────────────
        if any(kw in q for kw in ["beginner", "easy", "low maintenance", "simple",
                                   "no experience", "first plant", "easy to grow"]):
            df = df[df["Maintenance"].str.lower().str.contains(
                "low|easy|very low", na=False)]
            filters.append("beginner-friendly (low maintenance)")

        # ── Filter by pet safety ─────────────────────────────────────────
        if "pet" in q or "cat" in q or "dog" in q:
            df = df[df["PetSafe"].str.lower().str.contains(
                "safe|non-toxic|yes|pet-friendly|pet safe|pet-safe", na=False)]
            filters.append("pet-safe")

        # ── Filter by space ──────────────────────────────────────────────
        if any(kw in q for kw in ["small", "apartment", "balcony", "tiny", "compact", "small space"]):
            df = df[df["SpaceRequired"].str.lower().str.contains("small", na=False)]
            filters.append("small space")
        elif any(kw in q for kw in ["large", "garden", "big space", "outdoor"]):
            df = df[df["SpaceRequired"].str.lower().str.contains("large", na=False)]
            filters.append("large space")

        # ── Filter by room type ──────────────────────────────────────────
        if "bedroom" in q:
            df = df[df["Maintenance"].str.lower().str.contains(
                "low|easy|indirect|shade", na=False)]
            filters.append("bedroom-friendly")
        elif "bathroom" in q:
            df = df[df["Maintenance"].str.lower().str.contains(
                "humid|moisture|moist|shade|indirect", na=False)]
            filters.append("bathroom-friendly (humidity loving)")
        elif "office" in q or "desk" in q:
            df = df[df["Maintenance"].str.lower().str.contains(
                "low|easy|indirect|shade", na=False)]
            filters.append("office/desk-friendly")

        # ── Filter by budget ─────────────────────────────────────────────
        budget_match = re.search(r"(\d+)\s*(?:rs|rupee|₹|budget|under|below|less than)", q)
        if budget_match:
            budget = int(budget_match.group(1))
            df["_price"] = df["Price"].apply(_price_num)
            df = df[df["_price"] <= budget]
            df.drop(columns=["_price"], inplace=True, errors="ignore")
            filters.append(f"budget ≤ ₹{budget}")

        # ── Sample results ───────────────────────────────────────────────
        if len(df) == 0:
            return ("🌿 No plants found matching all your filters.\n"
                    "Try relaxing your criteria (e.g., remove budget or space filters).\n"
                    "Or ask: *'Recommend easy plants'* for general suggestions.")

        sample = df.sample(min(6, len(df)), random_state=42)

        if sample.empty:
            return ("🌿 I couldn't find plants matching all your filters. "
                    "Try relaxing some criteria (e.g., remove budget or space filters).")

        filter_str = " + ".join(filters) if filters else "general"
        result = f"🌿 **Plant Recommendations ({filter_str}):**\n\n"

        for _, row in sample.iterrows():
            name  = _clean(str(row.get("PlantName", "Unknown")))
            sun   = _clean(str(row.get("Sunlight", "Partial shade")))
            maint = _clean(str(row.get("Maintenance", "")))[:50]
            price = _clean(str(row.get("Price", "")))
            pet   = _pet_label(_clean(str(row.get("PetSafe", ""))))
            space = _clean(str(row.get("SpaceRequired", "")))[:40]

            result += (
                f"🌱 **{name}**\n"
                f"   ☀️ Sunlight: {sun}  💧 Maintenance: {maint}\n"
                f"   💰 Price: ₹{price}  🏡 Space: {space}\n"
                f"   {pet}\n\n"
            )

        result += "💬 Ask me for care details about any of these plants!"
        return result

    def _handle_temperature(self, question: str, hits: list) -> str:
        q = question.lower()

        # ── Try to find specific plant from the question ─────────────────
        specific_hit = None
        for h in hits:
            pname = h["name"].split("(")[0].strip()
            if pname and len(pname) > 4 and pname in q:
                specific_hit = h
                break
        # Also try exact hits from TF-IDF if score is high enough
        if not specific_hit and hits and hits[0]["score"] > 0.12:
            specific_hit = hits[0]

        if specific_hit:
            row     = specific_hit["row"]
            name    = _clean(str(row.get("PlantName", "")))
            climate = _clean(str(row.get("ClimateRange", "")))
            min_t   = str(row.get("MinTemp", "")).strip()
            max_t   = str(row.get("MaxTemp", "")).strip()
            maint   = _clean(str(row.get("Maintenance", "")))

            # Build temperature range string from ClimateRange if MinTemp/MaxTemp missing
            temp_str = ""
            if min_t and max_t and min_t not in ["", "nan"] and max_t not in ["", "nan"]:
                temp_str = f"{min_t}°C – {max_t}°C"
            elif climate:
                # Extract temperature from ClimateRange text e.g. "20–35°C tropical"
                temp_match = re.search(r"(\d+)[–\-](\d+)\s*°?C", climate)
                if temp_match:
                    temp_str = f"{temp_match.group(1)}°C – {temp_match.group(2)}°C"
                else:
                    temp_str = climate

            # Cold/frost tolerance
            frost_note = ""
            if min_t and min_t not in ["", "nan"]:
                try:
                    min_val = float(min_t)
                    if min_val <= 5:
                        frost_note = "❄️ Can tolerate mild frost (down to {}°C)".format(int(min_val))
                    elif min_val <= 10:
                        frost_note = "🌡️ Keep above {}°C — protect in winter".format(int(min_val))
                    else:
                        frost_note = "🔥 Strictly tropical — keep above {}°C always".format(int(min_val))
                except Exception:
                    frost_note = ""

            return (
                f"🌡️ **Temperature Guide — {name}**\n\n"
                f"🌡️ **Ideal Temperature Range:** {temp_str or 'See climate below'}\n"
                f"🌏 **Climate Type:** {climate}\n"
                + (f"\n{frost_note}\n" if frost_note else "") +
                "\n🇮🇳 **India Seasonal Care:**\n"
                "• ☀️ Summer (Apr–Jun, 35–45°C): Provide afternoon shade, water daily, mist leaves\n"
                "• 🌧️ Monsoon (Jul–Sep): Ideal growing season for most tropical plants\n"
                "• ❄️ Winter (Nov–Feb): Reduce watering, keep away from cold drafts & AC\n\n"
                "💦 **Humidity Tips:**\n"
                "• Place pebble tray with water under pot\n"
                "• Group plants together to create micro-humidity\n"
                "• Mist leaves in the morning (never at night)"
            )

        return (
            "🌡️ **Temperature Guide for Common Plants (India):**\n\n"
            "🌴 **Tropical plants** (most Indian plants) — 18°C–35°C\n"
            "🌵 **Succulents & Cacti** — 10°C–40°C (very heat tolerant)\n"
            "🌸 **Orchids** — 15°C–28°C (avoid extreme heat/cold)\n"
            "🌿 **Ferns** — 15°C–25°C (need humidity)\n"
            "🌱 **Herbs** (Tulsi, Mint, Curry Leaf) — 15°C–35°C\n"
            "🎋 **Bamboo** — 15°C–38°C (very adaptable)\n"
            "🌺 **Hibiscus** — 15°C–35°C\n"
            "🌿 **Neem** — 21°C–32°C (frost sensitive)\n\n"
            "⚠️ **Watch out for:**\n"
            "• Below 10°C — most tropical plants suffer or die\n"
            "• Above 42°C — provide shade net and double watering\n"
            "• AC vents — keep plants at least 1m away from direct cold airflow\n\n"
            "💬 Ask: *'What temperature does Turmeric need?'* for a specific plant!"
        )

    def _handle_seasonal(self, question: str) -> str:
        q = question.lower()
        if "summer" in q or "march" in q or "april" in q or "may" in q or "june" in q:
            return SEASONAL_TIPS["summer"]
        elif "monsoon" in q or "rain" in q or "july" in q or "august" in q or "september" in q:
            return SEASONAL_TIPS["monsoon"]
        elif "winter" in q or "cold" in q or "november" in q or "december" in q or "january" in q:
            return SEASONAL_TIPS["winter"]
        elif "spring" in q or "february" in q:
            return SEASONAL_TIPS["spring"]

        # Default: show all seasons
        return (
            "🌍 **Seasonal Plant Care Guide — India:**\n\n"
            "🌸 **Spring (Feb–Mar):** Best for repotting, pruning, propagation\n"
            "☀️ **Summer (Apr–Jun):** Daily watering, shade cloth, misting\n"
            "🌧️ **Monsoon (Jul–Sep):** Reduce watering, watch for fungus\n"
            "❄️ **Winter (Nov–Jan):** Reduce watering & fertilizer, move indoors\n\n"
            "Ask about a specific season for detailed tips!"
        )

    def _handle_growth(self, question: str) -> str:
        q = question.lower()

        if "log" in q or "track" in q or "record" in q:
            return (
                "📊 **Growth Tracking:**\n\n"
                "To log your plant's growth, say:\n"
                "**'Log: [Plant Name], [Height in cm], [Notes]'**\n\n"
                f"📋 **Your growth log ({len(self.growth_log)} entries):**\n" +
                (self._format_growth_log() if self.growth_log else "No entries yet.")
            )

        return FAQ_KB.get("how to grow faster",
                          "🚀 Ensure proper light, water, soil and fertilizer for faster growth!")

    def _handle_identify(self, question: str, hits: list) -> str:
        q = question.lower()

        # Only show specific plant info when a plant name is actually in the question
        best_hit = None
        for h in hits:
            pname_full = h["name"]          # full lowercase name
            pname_main = pname_full.split("(")[0].strip()

            # Check A: plant name in query (e.g. "tulsi" in "tell me about tulsi")
            if pname_main and len(pname_main) >= 4 and pname_main in q:
                best_hit = h
                break

            # Check B: key query words in plant name
            # e.g. user types "aloe vera" — match "aloe vera variegata"
            import re as _re3
            q_words = [_re3.sub(r"[^a-z]","",w) for w in q.split()]
            q_words = [w for w in q_words if len(w) >= 4
                       and w not in ("tell","about","what","this","show","info",
                                     "plant","which","that","give","details","name",
                                     "the","for","does","need","best","good")]
            if q_words and all(w in pname_full for w in q_words):
                best_hit = h
                break

            # Check C: any significant q-word in plant name (partial match)
            if q_words and any(w in pname_full for w in q_words if len(w) >= 5):
                if h["score"] > 0.18:
                    best_hit = h
                    break

        # Also accept a high-confidence TF-IDF hit (score > 0.30) = very specific query
        if not best_hit and hits and hits[0]["score"] > 0.30:
            best_hit = hits[0]

        if best_hit:
            row   = best_hit["row"]
            name  = _clean(str(row.get("PlantName", "")))
            maint = _clean(str(row.get("Maintenance", "")))
            space = _clean(str(row.get("SpaceRequired", "")))
            soil  = _clean(str(row.get("Soil", "")))
            min_t = str(row.get("MinTemp", "")).strip()
            max_t = str(row.get("MaxTemp", "")).strip()
            pet   = _pet_label(_clean(str(row.get("PetSafe", ""))))
            price = _clean(str(row.get("Price", "")))
            climate = _clean(str(row.get("ClimateRange", "")))
            med   = _clean(str(row.get("Medicinal", "")))

            # Derive sunlight from maintenance
            ml = maint.lower()
            if "full sun" in ml or "direct sun" in ml:
                sun_info = "Full Sun ☀️ (6–8 hrs direct)"
            elif "shade" in ml or "low light" in ml or "indirect" in ml:
                sun_info = "Partial Shade / Indirect Light 🌤️"
            else:
                sun_info = "Bright Indirect Light 🌤️"

            result = (
                f"🌿 **Plant Profile — {name}**\n\n"
                f"☀️ **Sunlight:** {sun_info}\n"
                f"💧 **Care & Watering:** {maint}\n"
                f"🌡️ **Temperature:** {min_t}°C – {max_t}°C | {climate}\n"
                f"🌱 **Soil:** {soil}\n"
                f"🏡 **Space Required:** {space}\n"
                f"🐾 **Pet Safety:** {pet}\n"
                f"💰 **Price:** ₹{price}\n"
            )
            if med:
                result += f"🏥 **Medicinal Uses:** {med}\n"

            # Check built-in medicinal KB
            name_lower = name.lower()
            for key, info in MEDICINAL_KB.items():
                if key in name_lower:
                    result += f"\n🌿 **Known Properties:** {info['uses']}\n"
                    break

            result += "\n💬 Ask me about watering schedule, diseases, medicinal uses, or soil for this plant!"
            return result

        # Generic fallback — plant name not recognised
        return (
            "🔍 **I couldn't identify a specific plant from your question.**\n\n"
            "Try these formats:\n"
            "• *'Tell me about Tulsi'* — common name\n"
            "• *'Info about Ocimum sanctum'* — scientific name\n"
            "• *'Details about Neem tree'* — descriptive\n\n"
            "Or describe what you're looking for:\n"
            "• *'Which plant is best for low light?'*\n"
            "• *'Recommend a beginner-friendly plant'*\n"
            "• *'Best pet-safe plants under ₹200'*\n\n"
            "I have **1,418 Indian plants** in my database!"
        )

    def _handle_reminder(self, question: str, hits: list) -> str:
        if hits:
            row  = hits[0]["row"]
            name = _clean(str(row.get("PlantName", "")))
            ptype = self._get_plant_type(name)
            schedule = WATERING_SCHEDULES.get(ptype, WATERING_SCHEDULES["default"])

            return (
                f"📅 **Care Reminder Schedule — {name}**\n\n"
                f"💧 **Watering:** {schedule}\n\n"
                "🧪 **Fertilizing:**\n"
                "• Spring–Summer: Every 2–3 weeks\n"
                "• Monsoon: Every 4–6 weeks\n"
                "• Winter: Once in 6–8 weeks\n\n"
                "✂️ **Pruning:** Once in spring + remove dead leaves anytime\n\n"
                "🪣 **Repotting:** Every 1–2 years in spring\n\n"
                "🔍 **Pest check:** Monthly — check leaf undersides\n\n"
                "💡 Set phone reminders based on above schedule!"
            )

        return (
            "📅 **Standard Plant Care Reminder Schedule:**\n\n"
            "💧 **Watering** — Check soil every 2–3 days\n"
            "🧪 **Fertilizing** — Monthly (growing season)\n"
            "✂️ **Pruning** — Every spring + as needed\n"
            "🪣 **Repotting** — Every 1–2 years\n"
            "🔍 **Pest inspection** — Monthly\n"
            "💦 **Misting** — 2–3 times a week (humidity lovers)\n\n"
            "💡 Tip: Use your phone calendar to set recurring reminders!"
        )

    def _handle_faq(self, question: str) -> str:
        q = question.lower()
        for faq_q, faq_a in FAQ_KB.items():
            if any(word in q for word in faq_q.split() if len(word) > 3):
                return faq_a

        # Default helpful response
        return (
            "📚 **Common Plant Care FAQs:**\n\n"
            "❓ *Why are my leaves turning yellow?*\n"
            "→ Usually overwatering, low light, or nutrient deficiency\n\n"
            "❓ *Why are leaves falling?*\n"
            "→ Sudden change in conditions, cold draft, or overwatering\n\n"
            "❓ *How to grow faster?*\n"
            "→ Proper light + fertilizer + watering routine\n\n"
            "❓ *How to propagate plants?*\n"
            "→ Stem cuttings, leaf cuttings, division, or seeds\n\n"
            "❓ *Overwatering symptoms?*\n"
            "→ Yellow leaves, mushy stems, fungus gnats, root rot\n\n"
            "Ask me any specific question!"
        )

    def _handle_general(self, question: str, hits: list) -> str:
        if hits:
            row  = hits[0]["row"]
            name = _clean(str(row.get("PlantName", "")))
            doc  = hits[0]["doc"]

            # Format key fields nicely
            lines = [l for l in doc.split("\n") if ":" in l and l.strip()]
            formatted = "\n".join(f"  {l}" for l in lines[:10])

            return (
                f"🌿 **{name}**\n\n"
                f"{formatted}\n\n"
                "💬 Ask me about watering, sunlight, diseases, or medicinal uses!"
            )

        return (
            "🌿 I'm your Smart Plant Assistant! I can help with:\n\n"
            "💧 Watering schedules\n"
            "☀️ Sunlight requirements\n"
            "🌱 Soil & fertilizer\n"
            "🐛 Disease & pest diagnosis\n"
            "✂️ Pruning tips\n"
            "🏥 Medicinal & herbal uses\n"
            "🌍 Seasonal care tips\n"
            "🌿 Plant recommendations\n\n"
            "Try asking: *'How do I care for Tulsi?'* or "
            "*'My plant leaves are turning yellow'*"
        )


    # ──────────────────────────────────────────────────────────
    #  GROWTH LOG HELPERS
    # ──────────────────────────────────────────────────────────
    def _log_growth(self, text: str) -> str:
        """Parse 'Log: PlantName, height_cm, notes' and store entry."""
        parts = re.split(r"[,;]", text.replace("Log:", "").strip())
        if len(parts) < 2:
            return ("⚠️ Format: 'Log: PlantName, height in cm, notes'\n"
                    "Example: 'Log: Tulsi, 15, growing well'")

        entry = {
            "date":   pd.Timestamp.now().strftime("%Y-%m-%d"),
            "plant":  parts[0].strip(),
            "height": parts[1].strip() + " cm" if len(parts) > 1 else "—",
            "notes":  parts[2].strip() if len(parts) > 2 else "—",
        }
        self.growth_log.append(entry)
        return (f"📊 Growth logged for **{entry['plant']}**!\n"
                f"📅 Date: {entry['date']}\n"
                f"📏 Height: {entry['height']}\n"
                f"📝 Notes: {entry['notes']}\n\n"
                f"Total entries: {len(self.growth_log)}")

    def _format_growth_log(self) -> str:
        if not self.growth_log:
            return "No entries yet."
        lines = []
        for e in self.growth_log[-10:]:  # last 10
            lines.append(f"📅 {e['date']} | 🌿 {e['plant']} | "
                         f"📏 {e['height']} | 📝 {e['notes']}")
        return "\n".join(lines)


    # ──────────────────────────────────────────────────────────
    #  MAIN ASK METHOD
    # ──────────────────────────────────────────────────────────
    def ask(self, question: str) -> str:
        if not question or not question.strip():
            return "🌿 Please ask me something about plants!"

        q_clean = question.strip()
        q_lower = q_clean.lower()

        # ── Growth log command ────────────────────────────────
        if q_lower.startswith("log:") or q_lower.startswith("log "):
            return self._log_growth(q_clean)

        # ── Growth log view ───────────────────────────────────
        if "my log" in q_lower or "show log" in q_lower or "growth log" in q_lower:
            return (f"📊 **Your Plant Growth Log ({len(self.growth_log)} entries):**\n\n"
                    + self._format_growth_log())

        # ── Reset memory ──────────────────────────────────────
        if "clear" in q_lower and "history" in q_lower:
            self.chat_history = []
            return "🌿 Chat history cleared!"

        # ── Save user turn (last 6 turns) ─────────────────────
        self.chat_history.append(f"User: {q_clean}")
        if len(self.chat_history) > 12:
            self.chat_history = self.chat_history[-12:]

        # ── Detect intent ─────────────────────────────────────
        intent = detect_intent(q_clean)

        # ── Retrieve relevant plants ──────────────────────────
        hits = self._retrieve(q_clean)

        # ── Route to handler ──────────────────────────────────
        try:
            if intent == "greeting":
                answer = self._handle_greeting()
            elif intent == "watering":
                answer = self._handle_watering(q_clean, hits)
            elif intent == "sunlight":
                answer = self._handle_sunlight(q_clean, hits)
            elif intent == "soil":
                answer = self._handle_soil(q_clean, hits)
            elif intent == "fertilizer":
                answer = self._handle_fertilizer(q_clean, hits)
            elif intent == "disease":
                answer = self._handle_disease(q_clean, hits)
            elif intent == "pruning":
                answer = self._handle_pruning(q_clean, hits)
            elif intent == "medicinal":
                answer = self._handle_medicinal(q_clean, hits)
            elif intent == "herbal":
                answer = self._handle_herbal(q_clean, hits)
            elif intent == "recommend":
                answer = self._handle_recommend(q_clean, hits)
            elif intent == "temperature":
                answer = self._handle_temperature(q_clean, hits)
            elif intent == "seasonal":
                answer = self._handle_seasonal(q_clean)
            elif intent == "growth":
                answer = self._handle_growth(q_clean)
            elif intent == "faq":
                answer = self._handle_faq(q_clean)
            elif intent == "reminder":
                answer = self._handle_reminder(q_clean, hits)
            elif intent == "identify":
                answer = self._handle_identify(q_clean, hits)
            else:
                answer = self._handle_general(q_clean, hits)

        except Exception as e:
            answer = (f"⚠️ Something went wrong: {e}\n\n"
                      "Please try rephrasing your question.")

        # ── Save bot turn ─────────────────────────────────────
        self.chat_history.append(f"Bot: {answer[:200]}")

        return answer

    # ──────────────────────────────────────────────────────────
    #  PUBLIC UTILITIES
    # ──────────────────────────────────────────────────────────
    def lookup_plant(self, name: str) -> dict | None:
        """Direct plant lookup by name."""
        nl = name.lower()
        for i, pname in enumerate(self.plant_names):
            if nl in pname or pname in nl:
                return self.data.iloc[i].to_dict()
        return None

    def filter_plants(self, pet_safe: bool = None,
                      max_price: float = None,
                      maintenance: str = None,
                      space: str = None) -> pd.DataFrame:
        """Filter plants by criteria."""
        df = self.data.copy()
        if pet_safe is True:
            df = df[df["PetSafe"].str.lower().str.contains(
                "safe|non-toxic|yes|pet-friendly|pet safe", na=False)]
        if max_price:
            df["_p"] = df["Price"].apply(_price_num)
            df = df[df["_p"] <= max_price].drop(columns=["_p"])
        if maintenance:
            df = df[df["Maintenance"].str.lower().str.contains(
                maintenance.lower(), na=False)]
        if space:
            df = df[df["SpaceRequired"].str.lower().str.contains(
                space.lower(), na=False)]
        return df.reset_index(drop=True)

    def reset_memory(self):
        self.chat_history = []
        return "🌿 Memory cleared!"