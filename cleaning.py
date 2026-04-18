

# import re
# import pandas as pd
# import numpy as np

# # Input and output files
# INPUT_CSV = "indian_garden_plants_batch1.csv"      # Raw dataset
# OUTPUT_CSV = "indianplants_cleaned_v4.csv"         # Cleaned dataset (new version)

# # --------------------------- Text Cleaning Helper ---------------------------
# # def clean_text_symbols(text):
# #     """Fix broken encoding without removing visible symbols like - or :"""
# #     if pd.isna(text):
# #         return text
# #     text = str(text)

# #     # Clean encoding issues but preserve readable symbols like –, -, :
# #     replacements = {
# #         "：": ":",     # fullwidth colon → normal colon
# #         "Â": "",       # stray encoding
# #         "\u00a0": " ", # non-breaking space
# #         "\ufeff": "",  # BOM
# #         "": "",
# #         "": "",
# #         "": "",
# #         "�": "",       # unknown replacement character (box symbol)
# #     }
# #     for bad, good in replacements.items():
# #         text = text.replace(bad, good)

# #     # Keep en dash/em dash visible for ranges
# #     text = text.replace("–", "–").replace("—", "–")

# #     return text.strip()
# # def clean_text_symbols(text):
# #     if pd.isna(text):
# #         return text
# #     # ensure string
# #     text = str(text)

# #     # First attempt a unicode normalization (NFKC) to collapse weird ligatures
# #     try:
# #         text = unicodedata.normalize("NFKC", text)
# #     except Exception:
# #         pass

# #     replacements = {
# #         "：": ":",     # fullwidth colon → normal colon
# #         "Â": "",       # stray encoding artifact
# #         "\u00a0": " ", # non-breaking space → normal space
# #         "\ufeff": "",  # BOM
# #         "�": "",       # replacement character
# #         # Common mis-decoded byte values shown as control-like chars in some CSVs:
# #         "\x92": "'",   # smart apostrophe
# #         "\x91": "'",   # left single quote
# #         "\x93": '"',   # left double quote
# #         "\x94": '"',   # right double quote
# #         "\x85": "...", # ellipsis
# #         "\x96": "–",   # common represented en-dash/minus artifact -> en dash
# #         "\x97": "—",   # em dash
# #         "\x98": "",    # rarely used
# #     }
# #     for bad, good in replacements.items():
# #         text = text.replace(bad, good)

# #     text = text.replace("—", "—")  # keep em dash
# #     text = text.replace("–", "–")  # keep en dash
# #     text = text.replace("−", "–")  # minus sign -> en dash
   
# #     def remove_controls(s):
# #         return "".join(
# #             ch for ch in s
# #             if (ch >= " " or ch in ("\t", "\n", "\r")) and not (0x7F <= ord(ch) <= 0x9F)
# #         )
# #     text = remove_controls(text)

# #     return text.strip()

# def clean_text_symbols(text):
#     if pd.isna(text):
#         return text
#     # ensure string
#     text = str(text)

#     # First attempt a unicode normalization (NFKC) to collapse weird ligatures
#     try:
#         text = unicodedata.normalize("NFKC", text)
#     except Exception:
#         pass

#     replacements = {
#         "：": ":",     # fullwidth colon → normal colon
#         "Â": "",       # stray encoding artifact
#         "\u00a0": " ", # non-breaking space → normal space
#         "\ufeff": "",  # BOM
#         "�": "",       # replacement character
#         # Common mis-decoded byte values shown as control-like chars in some CSVs:
#         "\x92": "'",   # smart apostrophe
#         "\x91": "'",   # left single quote
#         "\x93": '"',   # left double quote
#         "\x94": '"',   # right double quote
#         "\x85": "...", # ellipsis
#         "\x96": "–",   # common en-dash/minus artifact -> en dash
#         "\x97": "—",   # em dash
#         "\x98": "",    # rarely used
#         "": "–",      # invisible dash that causes box symbol
#         "": "—",      # variant of em dash artifact
#     }
#     for bad, good in replacements.items():
#         text = text.replace(bad, good)

#     # Preserve dash types
#     text = text.replace("−", "–")  # minus sign → en dash
#     text = text.replace("--", "–")

#     # Remove unwanted control characters
#     def remove_controls(s):
#         return "".join(
#             ch for ch in s
#             if (ch >= " " or ch in ("\t", "\n", "\r")) and not (0x7F <= ord(ch) <= 0x9F)
#         )
#     text = remove_controls(text)

#     return text.strip()

# # --------------------------- Price Parsing ---------------------------
# def parse_price(value):
#     """Convert '₹150', 'Rs 200', '150-200' etc. into float."""
#     if pd.isna(value):
#         return np.nan
#     s = str(value)
#     s = s.replace("₹", "").replace("Rs", "").replace("rs", "").replace(",", "").replace(u"\xa0", "")
#     nums = re.findall(r"(\d+(?:\.\d+)?)", s)
#     if not nums:
#         return np.nan
#     nums_f = [float(x) for x in nums]
#     if re.search(r"[\-–—]| to | TO ", s, flags=re.IGNORECASE):
#         return float(sum(nums_f) / len(nums_f))
#     return float(nums_f[0])

# # --------------------------- Soil pH Extraction ---------------------------
# def extract_soil_ph(text):
#     """Extract numeric soil pH from a string (e.g., 'pH 6.0–7.5')."""
#     if pd.isna(text):
#         return None
#     s = str(text).lower()
#     range_match = re.findall(r"ph\s*([0-9]+(?:\.[0-9]+)?)\s*(?:[\-–]|to|–)\s*([0-9]+(?:\.[0-9]+)?)", s)
#     if range_match:
#         a, b = range_match[0]
#         return round((float(a) + float(b)) / 2.0, 2)
#     m = re.findall(r"ph\s*([0-9]+(?:\.[0-9]+)?)", s)
#     if m:
#         return float(m[0])
#     m2 = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*ph", s)
#     if m2:
#         return float(m2[0])
#     return None

# # --------------------------- Column Standardization ---------------------------
# def standardize_columns(df):
#     """Normalize column names to consistent format."""
#     col_map = {}
#     for c in df.columns:
#         c_lower = c.lower().replace(" ", "")
#         if "name" in c_lower:
#             col_map[c] = "PlantName"
#         elif "price" in c_lower or "cost" in c_lower:
#             col_map[c] = "Price"
#         elif "sunlight" in c_lower:
#             col_map[c] = "Sunlight"
#         elif "maint" in c_lower:
#             col_map[c] = "Maintenance"
#         elif "soil" in c_lower and "ph" not in c_lower:
#             col_map[c] = "Soil Type"
#         elif "soil" in c_lower and "ph" in c_lower:
#             col_map[c] = "SoilPH"
#         elif "mintemp" in c_lower or "min_temp" in c_lower:
#             col_map[c] = "MinTemp"
#         elif "maxtemp" in c_lower or "max_temp" in c_lower:
#             col_map[c] = "MaxTemp"
#         elif "climate" in c_lower:
#             col_map[c] = "ClimateRange"
#         elif "pet" in c_lower:
#             col_map[c] = "PetSafe"
#         elif "space" in c_lower:
#             col_map[c] = "SpaceRequired"
#     df = df.rename(columns=col_map)
#     return df

# # --------------------------- Main Cleaning Pipeline ---------------------------
# def main():
#     print("🔹 Starting dataset cleaning...")

#     # Load CSV with fallback encodings
#     try:
#         df = pd.read_csv(INPUT_CSV, encoding="utf-8")
#     except UnicodeDecodeError:
#         df = pd.read_csv(INPUT_CSV, encoding="latin1")
#     except FileNotFoundError:
#         print(f"❌ File not found: {INPUT_CSV}")
#         return

#     print(f"✅ Loaded {len(df)} rows from {INPUT_CSV}")

#     # Standardize columns
#     df = standardize_columns(df)

#     # Clean text fields
#     if "Soil Type" in df.columns:
#         df["Soil Type"] = df["Soil Type"].apply(clean_text_symbols)
#         print("🌱 Cleaned 'Soil Type' column.")
#     else:
#         df["Soil Type"] = "Loamy"

#     if "ClimateRange" in df.columns:
#         df["ClimateRange"] = df["ClimateRange"].apply(clean_text_symbols)
#         print("🌦️ Cleaned 'ClimateRange' column.")
#     else:
#         df["ClimateRange"] = "10–30 °C"

#     # Remove '?' from PetSafe
#     if "PetSafe" in df.columns:
#         df["PetSafe"] = df["PetSafe"].astype(str).str.replace("?", "", regex=False).str.strip()
#         print("🐾 Cleaned '?' from 'PetSafe' column.")
#     else:
#         df["PetSafe"] = "Safe"

#     # Ensure essential columns exist
#     required_cols = ["PlantName", "Price", "Sunlight", "Maintenance"]
#     for col in required_cols:
#         if col not in df.columns:
#             print(f"⚠️ Missing '{col}' column — creating default values.")
#             df[col] = np.nan

#     # Parse Price
#     df["Price"] = df["Price"].apply(parse_price)
#     df["Price"] = df["Price"].fillna(100.0)

#     # Soil pH extraction
#     if "SoilPH" not in df.columns:
#         df["SoilPH"] = None
#     if "Soil Type" in df.columns:
#         df["SoilPH"] = df.apply(
#             lambda row: extract_soil_ph(row["Soil Type"]) if pd.isna(row["SoilPH"]) else row["SoilPH"], axis=1
#         )
#     df["SoilPH"] = df["SoilPH"].fillna(7.0)

#     # Temperature defaults
#     # df["MinTemp"] = pd.to_numeric(df.get("MinTemp", 10.0), errors="coerce").fillna(10.0)
#     # df["MaxTemp"] = pd.to_numeric(df.get("MaxTemp", 35.0), errors="coerce").fillna(35.0)
#     if "MinTemp" in df.columns:
#         df["MinTemp"] = pd.to_numeric(df["MinTemp"], errors="coerce").fillna(10.0)
#     else:
#         df["MinTemp"] = 10.0
        
#     if "MaxTemp" in df.columns:
#         df["MaxTemp"] = pd.to_numeric(df["MaxTemp"], errors="coerce").fillna(35.0)
#     else:
#         df["MaxTemp"] = 35.0


#     # Fill missing general values
#     df["Sunlight"] = df.get("Sunlight", "Partial shade").fillna("Partial shade")
#     df["Maintenance"] = df.get("Maintenance", "Medium").fillna("Medium")
#     df["SpaceRequired"] = df.get("SpaceRequired", "Medium").fillna("Medium")

#     # ⚠️ DO NOT REMOVE DUPLICATES
#     print("✅ Keeping duplicate entries (no rows removed).")

#     # Save cleaned CSV
#     df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
#     print(f"✅ Cleaning complete! Saved cleaned dataset to: {OUTPUT_CSV}")
#     print(f"📊 Final dataset shape: {df.shape}")
#     print(f"🪴 Sample rows:\n{df[['PlantName', 'ClimateRange', 'Soil Type', 'PetSafe', 'Price']].head()}")

# # --------------------------- Entry Point ---------------------------
# if __name__ == "__main__":
#     main()

import re
import pandas as pd
import numpy as np
import unicodedata

# Input and output files
INPUT_CSV = "indian_garden_plants_batch1.csv"      # Raw dataset
OUTPUT_CSV = "indianplants_cleaned_v4.csv"         # Cleaned dataset

#  Text Cleaning Function 
def clean_text_symbols(text):
    if pd.isna(text):
        return text
    text = str(text)

    # Normalize weird Unicode characters
    try:
        text = unicodedata.normalize("NFKC", text)
    except Exception:
        pass

    replacements = {
        "：": ":",     # fullwidth colon → normal colon
        "Â": "",       # stray encoding artifact
        "\u00a0": " ", # non-breaking space → normal space
        "\ufeff": "",  # BOM
        "�": "",       # replacement character
        "\x92": "'",   # smart apostrophe
        "\x91": "'",   # left single quote
        "\x93": '"',   # left double quote
        "\x94": '"',   # right double quote
        "\x85": "...", # ellipsis
        "\x96": "–",   # en dash
        "\x97": "—",   # em dash
        "\x98": "",    # rarely used
        "": "–",      # invisible dash that causes box symbol
        "": "—",      # variant of em dash artifact
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    text = text.replace("−", "–")  # minus sign → en dash
    text = text.replace("--", "–")

    # Remove hidden control characters
    def remove_controls(s):
        return "".join(
            ch for ch in s
            if (ch >= " " or ch in ("\t", "\n", "\r")) and not (0x7F <= ord(ch) <= 0x9F)
        )
    text = remove_controls(text)

    return text.strip()

# --------------------------- Price Parsing ---------------------------
def parse_price(value):
    """Convert '₹150', 'Rs 200', '150-200' etc. into float."""
    if pd.isna(value):
        return np.nan
    s = str(value)
    s = s.replace("₹", "").replace("Rs", "").replace("rs", "").replace(",", "").replace(u"\xa0", "")
    nums = re.findall(r"(\d+(?:\.\d+)?)", s)
    if not nums:
        return np.nan
    nums_f = [float(x) for x in nums]
    if re.search(r"[\-–—]| to | TO ", s, flags=re.IGNORECASE):
        return float(sum(nums_f) / len(nums_f))
    return float(nums_f[0])

# --------------------------- Soil pH Extraction ---------------------------
def extract_soil_ph(text):
    """Extract numeric soil pH from a string (e.g., 'pH 6.0–7.5')."""
    if pd.isna(text):
        return None
    s = str(text).lower()
    range_match = re.findall(r"ph\s*([0-9]+(?:\.[0-9]+)?)\s*(?:[\-–]|to|–)\s*([0-9]+(?:\.[0-9]+)?)", s)
    if range_match:
        a, b = range_match[0]
        return round((float(a) + float(b)) / 2.0, 2)
    m = re.findall(r"ph\s*([0-9]+(?:\.[0-9]+)?)", s)
    if m:
        return float(m[0])
    m2 = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*ph", s)
    if m2:
        return float(m2[0])
    return None

# --------------------------- Column Standardization ---------------------------
def standardize_columns(df):
    """Normalize column names to consistent format."""
    col_map = {}
    for c in df.columns:
        c_lower = c.lower().replace(" ", "")
        if "name" in c_lower:
            col_map[c] = "PlantName"
        elif "price" in c_lower or "cost" in c_lower:
            col_map[c] = "Price"
        elif "sunlight" in c_lower:
            col_map[c] = "Sunlight"
        elif "maint" in c_lower:
            col_map[c] = "Maintenance"
        elif "soil" in c_lower and "ph" not in c_lower:
            col_map[c] = "Soil Type"
        elif "soil" in c_lower and "ph" in c_lower:
            col_map[c] = "SoilPH"
        elif "mintemp" in c_lower or "min_temp" in c_lower:
            col_map[c] = "MinTemp"
        elif "maxtemp" in c_lower or "max_temp" in c_lower:
            col_map[c] = "MaxTemp"
        elif "climate" in c_lower:
            col_map[c] = "ClimateRange"
        elif "pet" in c_lower:
            col_map[c] = "PetSafe"
        elif "space" in c_lower:
            col_map[c] = "SpaceRequired"
    df = df.rename(columns=col_map)
    return df

# Main Cleaning Pipeline
def main():
    print("🔹 Starting dataset cleaning...")

    # Load CSV
    try:
        df = pd.read_csv(INPUT_CSV, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(INPUT_CSV, encoding="latin1")
    except FileNotFoundError:
        print(f"❌ File not found: {INPUT_CSV}")
        return

    print(f"✅ Loaded {len(df)} rows from {INPUT_CSV}")

    # Standardize columns
    df = standardize_columns(df)

    # Clean text-based fields
    if "Soil Type" in df.columns:
        df["Soil Type"] = df["Soil Type"].apply(clean_text_symbols)
        print("🌱 Cleaned 'Soil Type' column.")
    else:
        df["Soil Type"] = "Loamy"

    if "ClimateRange" in df.columns:
        df["ClimateRange"] = df["ClimateRange"].apply(clean_text_symbols)
        print("🌦️ Cleaned 'ClimateRange' column.")
    else:
        df["ClimateRange"] = "10–30 °C"

    if "PetSafe" in df.columns:
        df["PetSafe"] = df["PetSafe"].astype(str).str.replace("?", "", regex=False).str.strip()
        print("🐾 Cleaned '?' from 'PetSafe' column.")
    else:
        df["PetSafe"] = "Safe"

    # Ensure essential columns exist
    required_cols = ["PlantName", "Price", "Sunlight", "Maintenance"]
    for col in required_cols:
        if col not in df.columns:
            print(f"⚠️ Missing '{col}' column — creating default values.")
            df[col] = np.nan

    # Parse Price
    df["Price"] = df["Price"].apply(parse_price)
    df["Price"] = df["Price"].fillna(100.0)

    # Soil pH extraction
    if "SoilPH" not in df.columns:
        df["SoilPH"] = None
    if "Soil Type" in df.columns:
        df["SoilPH"] = df.apply(
            lambda row: extract_soil_ph(row["Soil Type"]) if pd.isna(row["SoilPH"]) else row["SoilPH"], axis=1
        )
    df["SoilPH"] = df["SoilPH"].fillna(7.0)

    # Temperature defaults
    if "MinTemp" in df.columns:
        df["MinTemp"] = pd.to_numeric(df["MinTemp"], errors="coerce").fillna(10.0)
    else:
        df["MinTemp"] = 10.0
        
    if "MaxTemp" in df.columns:
        df["MaxTemp"] = pd.to_numeric(df["MaxTemp"], errors="coerce").fillna(35.0)
    else:
        df["MaxTemp"] = 35.0

    # Fill missing general values
    df["Sunlight"] = df.get("Sunlight", "Partial shade").fillna("Partial shade")
    df["Maintenance"] = df.get("Maintenance", "Medium").fillna("Medium")
    df["SpaceRequired"] = df.get("SpaceRequired", "Medium").fillna("Medium")

    # ---------------- Add PlantImage Column ----------------
    def generate_image_link(name):
        if pd.isna(name) or not str(name).strip():
            return ""
        query = str(name).split("(")[0].strip()
        query = re.sub(r'[^a-zA-Z0-9\s]', '', query)
        return f"https://www.google.com/search?tbm=isch&q={query.replace(' ', '+')}+plant"

    df["PlantImage"] = df["PlantName"].apply(generate_image_link)
    print("🖼️ Added 'PlantImage' column with Google search links.")

    # Save cleaned dataset
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"✅ Cleaning complete! Saved cleaned dataset to: {OUTPUT_CSV}")
    print(f"📊 Final dataset shape: {df.shape}")
    print(f"🪴 Sample rows:\n{df[['PlantName', 'ClimateRange', 'Soil Type', 'PetSafe', 'PlantImage']].head()}")

# --------------------------- Entry Point ---------------------------
if __name__ == "__main__":
    main()
