# import streamlit as st
# import pandas as pd
# import numpy as np
# import cv2
# import re
# import base64
# import xgboost as xgb
# from sklearn.preprocessing import StandardScaler
# from sklearn.cluster import KMeans
# from sklearn.model_selection import train_test_split
# from datetime import datetime, timedelta
# import os
# from chatbot_model import PlantChatbot

# # -------------------- PAGE CONFIG --------------------
# st.set_page_config(
#     page_title="Smart Plant Adoption",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# # -------------------- SESSION STATE --------------------
# if "page" not in st.session_state:
#     st.session_state.page = "home"

# if "profile" not in st.session_state:
#     st.session_state.profile = {
#         "name": "",
#         "email": "",
#         "city": "",
#         "adopted_plants": []
#     }


# @st.cache_resource
# def load_chatbot():
#     return PlantChatbot()

# if "bot" not in st.session_state:
#     st.session_state.bot = load_chatbot()

# # ✅ NEW SESSION STATE (extra personal details)
# if "extra_details" not in st.session_state:
#     st.session_state.extra_details = {
#         "people_at_home": "",
#         "office_time": "",
#         "home_time": "",
#         "floor_no": "",
#         "notification_tone": "Bell"
#     }

# # -------------------- SIDEBAR --------------------
# st.sidebar.title("🌿 Smart Plant System")

# if st.sidebar.button("🏠 Dashboard"):
#     st.session_state.page = "home"
# if st.sidebar.button("🌱 Adoption"):
#     st.session_state.page = "adoption"
# if st.sidebar.button("🪴 Care"):
#     st.session_state.page = "care"
# if st.sidebar.button("🤖 Chatbot"):
#     st.session_state.page = "chatbot"

# st.sidebar.markdown("---")
# st.sidebar.write("👤 **User**")

# # ✅ CLICKABLE USER NAME
# user_name = st.session_state.profile["name"] or "Guest"
# if st.sidebar.button(f"👤 {user_name}"):
#     st.session_state.page = "profile_details"

# # -------------------- COMMON UTILS --------------------
# def parse_price(v):
#     if pd.isna(v): return 100
#     nums = re.findall(r"\d+", str(v))
#     return int(nums[0]) if nums else 100

# def encode(x, mapping, default=1):
#     x = str(x).lower()
#     for k, v in mapping.items():
#         if k in x:
#             return v
#     return default

# def analyze_room_image(path):
#     img = cv2.imread(path)
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#     brightness = np.mean(gray)

#     if brightness > 160:
#         sun = "Full Sun"
#     elif brightness > 90:
#         sun = "Partial Shade"
#     else:
#         sun = "Low Light"

#     h, w = gray.shape
#     area = h * w

#     if area > 800000:
#         return sun, "Large Space", 5
#     elif area > 400000:
#         return sun, "Medium Space", 3
#     else:
#         return sun, "Small Space", 1

# # -------------------- PLANT CONDITION ANALYSIS --------------------
# def analyze_plant_condition(image_path):
#     img = cv2.imread(image_path)
#     hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

#     brightness = np.mean(hsv[:,:,2])
#     green_intensity = np.mean(hsv[:,:,1])

#     if brightness < 70:
#         return "Needs More Light"
#     elif green_intensity < 40:
#         return "Dry / Weak"
#     elif brightness > 160 and green_intensity > 80:
#         return "Healthy"
#     else:
#         return "Needs Care"

# def care_tips(condition, plant):
#     tips = {
#         "Healthy": ["Continue regular watering", "Keep same light", "Monthly fertilizer"],
#         "Dry / Weak": ["Increase watering", "Check soil", "Add compost"],
#         "Needs More Light": ["Move to sunlight", "Avoid dark corners"],
#         "Needs Care": ["Check pests", "Trim leaves", "Improve drainage"]
#     }
#     return tips.get(condition, [])

# # -------------------- HOME / DASHBOARD --------------------
# def home_page():
#     st.markdown("<h1 style='text-align:center'>🌿 Smart Plant Adoption Platform</h1>", unsafe_allow_html=True)

#     col1, col2, col3 = st.columns(3)
#     with col1:
#         name = st.text_input("Name", st.session_state.profile["name"])
#     with col2:
#         email = st.text_input("Email", st.session_state.profile["email"])
#     with col3:
#         city = st.text_input("City", st.session_state.profile["city"])

#     if st.button("💾 Save Profile"):
#         st.session_state.profile.update({"name": name, "email": email, "city": city})
#         st.success("Profile saved")

#     st.markdown("## 🌱 Adopted Plants")

#     if not st.session_state.profile["adopted_plants"]:
#         st.info("No plants adopted yet")
#     else:
#         for p in st.session_state.profile["adopted_plants"]:
#             st.markdown(f"""
#             🌿 **{p['PlantName']}**  
#             💰 Price: ₹{p['Price']}  
#             ☀ Sunlight: {p['Sunlight']}  
#             🌱 Maintenance: {p['Maintenance']}  
#             🏡 Space: {p['SpaceRequired']}  
#             🐶 Pet Safe: {p['PetSafe']}
#             """)

# # -------------------- ADOPTION PAGE --------------------
# def adoption_page():
#     st.title("🌱 Plant Adoption")

#     uploaded = st.file_uploader("Upload room image", ["jpg","png","jpeg"])
#     camera = st.camera_input("Or take photo")

#     if uploaded or camera:
#         img = uploaded if uploaded else camera
#         with open("room.jpg","wb") as f:
#             f.write(img.getbuffer())

#         sun, space, possible = analyze_room_image("room.jpg")
#         st.success(f"☀ {sun} | 📏 {space} | 🌿 {possible} plants")

#         df = pd.read_csv("indianplants_cleaned_v4.csv")

#         df["PriceNum"] = df["Price"].apply(parse_price)
#         df["SunEnc"] = df["Sunlight"].apply(lambda x: encode(x,{"full":2,"partial":1}))
#         df["MaintEnc"] = df["Maintenance"].apply(lambda x: encode(x,{"low":1,"medium":2,"high":3}))
#         df["PetEnc"] = df["PetSafe"].apply(lambda x: 1 if "safe" in str(x).lower() else 0)
#         df["SpaceEnc"] = df["SpaceRequired"].apply(lambda x: encode(x,{"small":1,"medium":2,"large":3}))

#         X = df[["PriceNum","SunEnc","MaintEnc","PetEnc","SpaceEnc"]]
#         y = df["PriceNum"]

#         model = xgb.XGBRegressor()
#         model.fit(X, y)

#         budget = st.slider("Budget per plant", 50, 5000, 300)
#         qty = st.selectbox("Number of plants", range(1, possible+1))

#         df["Score"] = model.predict(X)
#         df["Diff"] = abs(df["PriceNum"] - budget)

#         rec = df.sort_values(["Diff","Score"]).head(qty)

#         st.markdown("## 🌿 Recommended Plants")

#         for i, p in rec.iterrows():
#             st.markdown("---")
#             st.subheader(p["PlantName"])

#             for col in df.columns:
#                 if col not in ["SunEnc","MaintEnc","PetEnc","SpaceEnc","Score","Diff"]:
#                     st.write(f"**{col}:** {p[col]}")

#             if st.button("➕ Adopt this Plant", key=f"adopt_{i}"):
#                 st.session_state.profile["adopted_plants"].append(p.to_dict())
#                 st.success(f"{p['PlantName']} adopted successfully!")

# # -------------------- CARE PAGE --------------------
# def care_page():
#     st.title("🪴 Plant Care Assistant")

#     try:
#         care_df = pd.read_csv("house_plants.csv")
#     except:
#         st.error("❌ house_plants.csv not found")
#         return

#     plant_name = st.text_input("Plant Name")
#     uploaded = st.file_uploader("Upload plant image", ["jpg","png","jpeg"])
#     camera = st.camera_input("Or take photo of plant")

#     if uploaded or camera:
#         img = uploaded if uploaded else camera
#         with open("plant.jpg","wb") as f:
#             f.write(img.getbuffer())

#         condition = analyze_plant_condition("plant.jpg")
#         st.subheader(f"🌿 Plant Condition: **{condition}**")

#         st.markdown("### ✅ Smart Care Suggestions")
#         for t in care_tips(condition, plant_name):
#             st.markdown(f"- {t}")


# # -------------------- Chatbot --------------------
# def chatbot_page():

#     st.title("🌿 Plant Assistant Chatbot")

#     if "messages" not in st.session_state:
#         st.session_state.messages = []

#     # display previous messages
#     for msg in st.session_state.messages:

#         with st.chat_message(msg["role"]):
#             st.write(msg["content"])

#     # user input
#     question = st.chat_input("Ask anything about plants...")

#     if question:

#         st.session_state.messages.append(
#             {"role":"user","content":question}
#         )

#         with st.chat_message("user"):
#             st.write(question)

#         with st.chat_message("assistant"):

#             user_context = f"""
#             User lives in {st.session_state.profile['city']}.
#             People at home: {st.session_state.extra_details['people_at_home']}.
#             """

#             response = st.session_state.bot.ask(question + user_context)

#             st.markdown(f"🌿 {response}")

#         st.session_state.messages.append(
#             {"role":"assistant","content":response}
#         )
# # -------------------- NEW PROFILE DETAILS PAGE --------------------
# def profile_details_page():
#     st.title("👤 Personal Details")

#     name = st.text_input("Full Name", st.session_state.profile["name"])
#     people = st.text_input("People at Home", st.session_state.extra_details["people_at_home"])
#     office = st.time_input("Office Time")
#     home = st.time_input("Home Time")
#     floor = st.text_input("Floor Number", st.session_state.extra_details["floor_no"])
#     city = st.text_input("City", st.session_state.profile["city"])

#     tone = st.selectbox("Notification Tone", ["Bell","Chime","Soft Alert","Nature"])

#     if st.button("▶ Play Tone"):
#         st.audio("https://www.soundjay.com/buttons/sounds/button-3.mp3")

#     if st.button("💾 Save Details"):
#         st.session_state.profile["name"] = name
#         st.session_state.profile["city"] = city
#         st.session_state.extra_details.update({
#             "people_at_home": people,
#             "office_time": str(office),
#             "home_time": str(home),
#             "floor_no": floor,
#             "notification_tone": tone
#         })
#         st.success("Details Saved!")

#     if st.button("Logout"):
#         st.session_state.profile = {"name":"","email":"","city":"","adopted_plants":[]}
#         st.session_state.page = "home"

# # -------------------- ROUTER --------------------
# if st.session_state.page == "home":
#     home_page()
# elif st.session_state.page == "adoption":
#     adoption_page()
# elif st.session_state.page == "care":
#     care_page()
# elif st.session_state.page == "profile_details":
#     profile_details_page()
# elif st.session_state.page == "chatbot":
#     chatbot_page()



"""
trial1.py — Smart Plant Adoption Platform (Complete Edition)
=============================================================
Pages:  Home/Dashboard · Adoption · Care · Chatbot · Profile
"""

import streamlit as st
import pandas as pd
import numpy as np
import cv2
import re
import os
import xgboost as xgb
from datetime import datetime
from chatbot_model import PlantChatbot


# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="🌿 Smart Plant Adoption",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  GLOBAL CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
/* ── General ── */
body { font-family: 'Segoe UI', sans-serif; }
h1, h2, h3 { color: #2d6a4f; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1b4332, #2d6a4f);
}
section[data-testid="stSidebar"] * { color: #d8f3dc !important; }
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.25);
    color: #d8f3dc !important;
    border-radius: 8px;
    width: 100%;
    margin-bottom: 4px;
    font-size: 0.95rem;
    transition: background 0.2s;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.25);
}

/* ── Plant card ── */
.plant-card {
    background: linear-gradient(135deg, #f0fdf4, #dcfce7);
    border: 1px solid #86efac;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}
.plant-card h3 { color: black; margin: 0 0 0.5rem; }
.plant-card p { color: black; }
.tag {
    display: inline-block;
    background: #bbf7d0;
    color: #14532d;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 0.8rem;
    margin: 2px;
    font-weight: 600;
}

/* ── Chat bubbles ── */
.chat-bubble-user {
    background: #dcfce7;
    border-radius: 18px 18px 4px 18px;
    padding: 10px 16px;
    margin: 6px 0 6px 15%;
    color: #14532d;
    font-size: 0.95rem;
}
.chat-bubble-bot {
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-radius: 18px 18px 18px 4px;
    padding: 10px 16px;
    margin: 6px 15% 6px 0;
    color: #1a1a1a;
    font-size: 0.95rem;
    white-space: pre-wrap;
}
.chat-label {
    font-size: 0.75rem;
    color: #6b7280;
    margin: 2px 4px;
}

/* ── Condition card ── */
.condition-card {
    text-align: center;
    padding: 1.5rem;
    border-radius: 12px;
    margin: 1rem 0;
    font-size: 1.1rem;
    font-weight: 600;
}
.healthy     { background: #dcfce7; color: #166534; border: 2px solid #4ade80; }
.dry         { background: #fef9c3; color: #854d0e; border: 2px solid #facc15; }
.needs-light { background: #dbeafe; color: #1e40af; border: 2px solid #60a5fa; }
.needs-care  { background: #fee2e2; color: #991b1b; border: 2px solid #f87171; }

/* ── Hero banner ── */
.hero {
    text-align: center;
    padding: 2rem 1rem 1rem;
}
.hero h1 { font-size: 2.2rem; margin-bottom: 0.25rem; }
.hero p  { color: #6b7280; font-size: 1rem; }

/* ── Metric card ── */
.metric-box {
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-radius: 10px;
    padding: 1rem;
    text-align: center;
}
.metric-val { font-size: 2rem; font-weight: 700; color: #166534; }
.metric-lab { font-size: 0.85rem; color: #6b7280; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  SESSION STATE INIT
# ══════════════════════════════════════════════════════════════
def _init_state():
    defaults = {
        "page": "home",
        "profile": {
            "name": "", "email": "", "city": "",
            "adopted_plants": [],
        },
        "extra_details": {
            "people_at_home": "", "office_time": "",
            "home_time": "", "floor_no": "", "notification_tone": "Bell",
        },
        "messages": [],
        "growth_log": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ══════════════════════════════════════════════════════════════
#  LOAD CHATBOT (cached)
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="🌿 Loading Plant AI…")
def load_chatbot():
    return PlantChatbot(
        indian_csv="indianplants_cleaned_v4.csv",
        house_csv="house_plants.csv",
    )

if "bot" not in st.session_state:
    st.session_state.bot = load_chatbot()


# ══════════════════════════════════════════════════════════════
#  SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🌿 Smart Plant System")
    st.markdown("---")

    nav_items = [
        ("🏠 Dashboard",  "home"),
        ("🌱 Adoption",   "adoption"),
        ("🪴 Care",       "care"),
        ("🤖 Chatbot",    "chatbot"),
    ]
    for label, page in nav_items:
        if st.button(label, key=f"nav_{page}"):
            st.session_state.page = page

    st.markdown("---")
    user_name = st.session_state.profile["name"] or "Guest"
    if st.button(f"👤 {user_name}", key="nav_profile"):
        st.session_state.page = "profile"

    st.markdown("---")
    n_adopted = len(st.session_state.profile["adopted_plants"])
    st.markdown(f"<div style='text-align:center;color:#d8f3dc'>"
                f"🌱 <b>{n_adopted}</b> plant(s) adopted</div>",
                unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════
def parse_price(v) -> int:
    if pd.isna(v): return 100
    nums = re.findall(r"\d+", str(v))
    return int(nums[0]) if nums else 100

def encode_feature(x, mapping: dict, default=1) -> int:
    x = str(x).lower()
    for k, v in mapping.items():
        if k in x:
            return v
    return default

def analyze_room_image(path: str):
    img = cv2.imread(path)
    if img is None:
        return "Partial Shade", "Medium Space", 3
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))

    sun   = "Full Sun"      if brightness > 160 else \
            "Partial Shade" if brightness > 90  else "Low Light"
    h, w  = gray.shape
    area  = h * w
    space = "Large Space"   if area > 800_000 else \
            "Medium Space"  if area > 400_000 else "Small Space"
    slots = 5 if area > 800_000 else 3 if area > 400_000 else 1
    return sun, space, slots

def analyze_plant_condition(path: str) -> str:
    img = cv2.imread(path)
    if img is None:
        return "Unknown"
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness     = float(np.mean(hsv[:, :, 2]))
    green_intensity = float(np.mean(hsv[:, :, 1]))

    if brightness < 70:
        return "Needs More Light"
    elif green_intensity < 40:
        return "Dry / Weak"
    elif brightness > 160 and green_intensity > 80:
        return "Healthy"
    else:
        return "Needs Care"

def care_tips_for(condition: str) -> list:
    return {
        "Healthy":          ["✅ Continue your current routine",
                             "🌱 Monthly balanced fertilizer",
                             "🔍 Check for pests monthly"],
        "Dry / Weak":       ["💧 Increase watering frequency",
                             "🌱 Add compost to soil",
                             "☀️ Check if it needs more light"],
        "Needs More Light": ["☀️ Move to a brighter spot",
                             "🪟 Place near east/south window",
                             "💡 Consider a grow light"],
        "Needs Care":       ["🐛 Inspect for pests on leaf undersides",
                             "✂️ Trim yellowing/dead leaves",
                             "🪣 Check drainage — improve if waterlogged"],
    }.get(condition, ["💬 Ask the chatbot for specific tips!"])


# ══════════════════════════════════════════════════════════════
#  PAGE: HOME / DASHBOARD
# ══════════════════════════════════════════════════════════════
def home_page():
    st.markdown("""
    <div class="hero">
      <h1>🌿 Smart Plant Adoption Platform</h1>
      <p>Adopt, care, and grow your green family — powered by AI</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Profile form ─────────────────────────────────────────
    with st.expander("👤 Your Profile", expanded=not st.session_state.profile["name"]):
        c1, c2, c3 = st.columns(3)
        with c1: name  = st.text_input("Name",  st.session_state.profile["name"])
        with c2: email = st.text_input("Email", st.session_state.profile["email"])
        with c3: city  = st.text_input("City",  st.session_state.profile["city"])

        if st.button("💾 Save Profile"):
            st.session_state.profile.update({"name": name, "email": email, "city": city})
            st.success("✅ Profile saved!")

    # ── Dashboard metrics ─────────────────────────────────────
    st.markdown("### 📊 Your Dashboard")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""<div class="metric-box">
        <div class="metric-val">{len(st.session_state.profile['adopted_plants'])}</div>
        <div class="metric-lab">Plants Adopted</div></div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class="metric-box">
        <div class="metric-val">{len(st.session_state.messages)}</div>
        <div class="metric-lab">Chat Messages</div></div>""", unsafe_allow_html=True)
    with m3:
        city_display = st.session_state.profile["city"] or "—"
        st.markdown(f"""<div class="metric-box">
        <div class="metric-val" style="font-size:1.3rem">{city_display}</div>
        <div class="metric-lab">Your City</div></div>""", unsafe_allow_html=True)
    with m4:
        n_growth = len(st.session_state.bot.growth_log)
        st.markdown(f"""<div class="metric-box">
        <div class="metric-val">{n_growth}</div>
        <div class="metric-lab">Growth Logs</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Adopted plants ────────────────────────────────────────
    st.markdown("### 🌱 My Adopted Plants")
    plants = st.session_state.profile["adopted_plants"]

    if not plants:
        st.info("🌱 No plants adopted yet. Visit the **Adoption** page to find your perfect plant!")
    else:
        for i, p in enumerate(plants):
            name  = p.get("PlantName", "Unknown Plant")
            price = p.get("Price", "—")
            sun   = p.get("Sunlight", "—")
            maint = p.get("Maintenance", "—")
            space = p.get("SpaceRequired", "—")
            pet   = p.get("PetSafe", "—")

            col_info, col_remove = st.columns([5, 1])
            with col_info:
                st.markdown(f"""
                <div class="plant-card">
                  <h3>🌿 {name}</h3>
                  <span class="tag">💰 ₹{price}</span>
                  <span class="tag">☀️ {sun}</span>
                  <span class="tag">🔧 {str(maint)[:30]}</span>
                  <span class="tag">🏡 {str(space)[:30]}</span>
                  <span class="tag">🐾 {str(pet)[:30]}</span>
                </div>
                """, unsafe_allow_html=True)
            with col_remove:
                if st.button("🗑️", key=f"remove_{i}", help="Remove plant"):
                    st.session_state.profile["adopted_plants"].pop(i)
                    st.rerun()

    # ── Quick seasonal tip ────────────────────────────────────
    month = datetime.now().month
    if 3 <= month <= 6:
        season, tip = "☀️ Summer", "Water daily. Move plants away from harsh afternoon sun."
    elif 7 <= month <= 9:
        season, tip = "🌧️ Monsoon", "Reduce watering. Watch for fungal issues."
    elif 10 <= month <= 2 or month == 2:
        season, tip = "❄️ Winter", "Reduce watering & fertilizer. Keep plants warm."
    else:
        season, tip = "🌸 Spring", "Great time to repot, prune, and propagate!"

    st.markdown(f"""
    <div class="plant-card" style="border-color:#86efac; margin-top:1rem; color:black;">
    <h3 style="color:black;">{season} Plant Tip</h3>
    <p style="color:black;">{tip}</p>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: ADOPTION
# ══════════════════════════════════════════════════════════════
def adoption_page():
    st.markdown("""
    <div class="hero">
      <h1>🌱 Plant Adoption</h1>
      <p>Upload a room photo to get personalised plant recommendations</p>
    </div>
    """, unsafe_allow_html=True)

    col_u, col_c = st.columns(2)
    with col_u:
        uploaded = st.file_uploader("📁 Upload room image", ["jpg", "png", "jpeg"])
    with col_c:
        camera = st.camera_input("📷 Take a photo of your room")

    img_source = uploaded or camera

    # ── Manual filter fallback if no image ───────────────────
    st.markdown("#### 🔍 Or filter plants manually")
    with st.expander("Manual Filters", expanded=img_source is None):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            budget_manual = st.number_input("Budget per plant (₹)", 50, 15000, 300)
        with fc2:
            space_manual  = st.selectbox("Space available",
                                          ["Any", "Small", "Medium", "Large"])
        with fc3:
            maint_manual  = st.selectbox("Maintenance preference",
                                          ["Any", "Low", "Moderate", "High"])
        pet_manual = st.checkbox("🐾 Show only pet-safe plants")
        qty_manual = st.slider("Number of plants", 1, 10, 3)
        use_manual = st.button("🔍 Find Plants")

    sun_detected = space_detected = None

    if img_source:
        with open("room.jpg", "wb") as f:
            f.write(img_source.getbuffer())

        sun_detected, space_detected, possible = analyze_room_image("room.jpg")

        st.markdown(f"""
        <div class="plant-card">
          <h3>🔍 Room Analysis</h3>
          <span class="tag">☀️ {sun_detected}</span>
          <span class="tag">📏 {space_detected}</span>
          <span class="tag">🌿 Up to {possible} plants recommended</span>
        </div>
        """, unsafe_allow_html=True)

    # ── Load data and build recommendations ───────────────────
    should_show = img_source is not None or use_manual

    if should_show:
        try:
            df = pd.read_csv("indianplants_cleaned_v4.csv").fillna("")
        except FileNotFoundError:
            st.error("❌ indianplants_cleaned_v4.csv not found.")
            return

        df["PriceNum"] = df["Price"].apply(parse_price)
        df["SunEnc"]   = df["Sunlight"].apply(
            lambda x: encode_feature(x, {"full": 2, "partial": 1, "low": 0}))
        df["MaintEnc"] = df["Maintenance"].apply(
            lambda x: encode_feature(x, {"low": 1, "easy": 1, "moderate": 2,
                                          "medium": 2, "high": 3}))
        df["PetEnc"]   = df["PetSafe"].apply(
            lambda x: 1 if any(k in str(x).lower()
                               for k in ["safe", "non-toxic", "yes", "pet-friendly"]) else 0)
        df["SpaceEnc"] = df["SpaceRequired"].apply(
            lambda x: encode_feature(x, {"small": 1, "medium": 2, "large": 3}))

        feat_cols = ["PriceNum", "SunEnc", "MaintEnc", "PetEnc", "SpaceEnc"]
        X = df[feat_cols]
        y = df["PriceNum"]

        model = xgb.XGBRegressor(n_estimators=50, verbosity=0)
        model.fit(X, y)
        df["Score"] = model.predict(X)

        # Budget & qty
        if img_source:
            budget = st.slider("💰 Budget per plant (₹)", 50, 15000, 300)
            qty    = st.selectbox("🌿 Number of plants", range(1, possible + 1))
        else:
            budget = budget_manual
            qty    = qty_manual

        df["Diff"] = abs(df["PriceNum"] - budget)

        # Apply manual filters
        if use_manual or img_source is None:
            if pet_manual:
                df = df[df["PetEnc"] == 1]
            if space_manual != "Any":
                df = df[df["SpaceRequired"].str.lower().str.contains(
                    space_manual.lower(), na=False)]
            if maint_manual != "Any":
                df = df[df["Maintenance"].str.lower().str.contains(
                    maint_manual.lower(), na=False)]

        # Apply room analysis filter
        if sun_detected:
            sun_map = {"Full Sun": 2, "Partial Shade": 1, "Low Light": 0}
            sun_val = sun_map.get(sun_detected, 1)
            df = df[df["SunEnc"] <= sun_val + 1]

        rec = df.sort_values(["Diff", "Score"]).head(qty)

        st.markdown("### 🌿 Recommended Plants")
        if rec.empty:
            st.warning("No plants match your current filters. Try relaxing them.")
            return

        # for i, p in rec.iterrows():
        #     name  = str(p.get("PlantName", "Unknown Plant"))
        #     price = str(p.get("Price", "—"))
        #     sun   = str(p.get("Sunlight", "—"))
        #     maint = str(p.get("Maintenance", "—"))[:60]
        #     space = str(p.get("SpaceRequired", "—"))[:40]
        #     pet   = str(p.get("PetSafe", "—"))
        #     soil  = str(p.get("Soil Type", p.get("Soil", "—")))[:50]

        #     pet_icon = "✅" if any(k in pet.lower() for k in ["safe", "yes", "non-toxic"]) else "⚠️"

        #     col_card, col_btn = st.columns([5, 1])
        #     with col_card:
        #         st.markdown(f"""
        #         <div class="plant-card">
        #           <h3>{name}</h3>
        #           <span class="tag">💰 ₹{price}</span>
        #           <span class="tag">☀️ {sun}</span>
        #           <span class="tag">🔧 {maint}</span>
        #           <span class="tag">🏡 {space}</span>
        #           <span class="tag">{pet_icon} {pet[:35]}</span>
        #           <span class="tag">🌱 {soil}</span>
        #         </div>
        #         """, unsafe_allow_html=True)
        #     with col_btn:
        #         if st.button("➕ Adopt", key=f"adopt_{i}"):
        #             already = any(
        #                 pp.get("PlantName") == name
        #                 for pp in st.session_state.profile["adopted_plants"]
        #             )
        #             if already:
        #                 st.warning("Already adopted!")
        #             else:
        #                 st.session_state.profile["adopted_plants"].append(p.to_dict())
        #                 st.success(f"🌿 {name} adopted!")

        for i, p in rec.iterrows():
            name  = str(p.get("PlantName", "Unknown Plant"))
            price = str(p.get("Price", "—"))
            sun   = str(p.get("Sunlight", "—"))
            maint = str(p.get("Maintenance", "—"))[:60]
            space = str(p.get("SpaceRequired", "—"))[:40]
            pet   = str(p.get("PetSafe", "—"))
            soil  = str(p.get("Soil Type", p.get("Soil", "—")))[:50]
            
            img_link = str(p.get("PlantImage", ""))
            pet_icon = "✅" if any(k in pet.lower() for k in ["safe", "yes", "non-toxic"]) else "⚠️"

            col_card, col_btn = st.columns([5, 1])
            
            with col_card:
                st.markdown(f"""
                            <div class="plant-card">
                            <h3>{name}</h3>
                            <span class="tag">💰 ₹{price}</span>
                            <span class="tag">☀️ {sun}</span>
                            <span class="tag">🔧 {maint}</span>
                            <span class="tag">🏡 {space}</span>
                            <span class="tag">{pet_icon} {pet[:35]}</span>
                            <span class="tag">🌱 {soil}</span>
                            <span class="tag">🔍 <a href="{img_link}" target="_blank" style="color:#14532d;text-decoration:none;">View Image</a></span>
                            </div>
                            """, unsafe_allow_html=True)
            with col_btn:
                if st.button("➕ Adopt", key=f"adopt_{i}"):
                    already = any(
                        pp.get("PlantName") == name
                        for pp in st.session_state.profile["adopted_plants"]
                    )
                    if already:
                        st.warning("Already adopted!")
                    else:
                        st.session_state.profile["adopted_plants"].append(p.to_dict())
                        st.success(f"🌿 {name} adopted!")
                        
            #     if already:
            #     st.warning("Already adopted!")
            # else:
            #     st.session_state.profile["adopted_plants"].append(p.to_dict())
            #     st.success(f"🌿 {name} adopted!")
# ══════════════════════════════════════════════════════════════
#  PAGE: CARE
# ══════════════════════════════════════════════════════════════
def care_page():
    st.markdown("""
    <div class="hero">
      <h1>🪴 Plant Care Assistant</h1>
      <p>Upload a photo of your plant for instant health diagnosis & care tips</p>
    </div>
    """, unsafe_allow_html=True)

    plant_name = st.text_input("🌿 Plant name (optional — helps give better advice)")

    col_u, col_c = st.columns(2)
    with col_u:
        uploaded = st.file_uploader("📁 Upload plant image", ["jpg", "png", "jpeg"])
    with col_c:
        camera = st.camera_input("📷 Take a photo of your plant")

    img_source = uploaded or camera

    if img_source:
        with open("plant.jpg", "wb") as f:
            f.write(img_source.getbuffer())

        condition = analyze_plant_condition("plant.jpg")

        cond_map = {
            "Healthy":          ("healthy",     "💚 Healthy",          "Your plant is thriving!"),
            "Dry / Weak":       ("dry",         "🟡 Dry / Weak",       "Your plant needs water & nutrients"),
            "Needs More Light": ("needs-light", "🔆 Needs More Light", "Your plant needs a brighter spot"),
            "Needs Care":       ("needs-care",  "🔴 Needs Care",       "Your plant needs attention"),
        }
        css_cls, label, subtitle = cond_map.get(
            condition, ("needs-care", "🌿 Status Unknown", ""))

        st.markdown(f"""
        <div class="condition-card {css_cls}">
          {label}<br>
          <span style="font-size:0.9rem;font-weight:400">{subtitle}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### ✅ Smart Care Suggestions")
        tips = care_tips_for(condition)
        for t in tips:
            st.markdown(f"- {t}")

        # Ask chatbot for more specific advice
        if plant_name:
            st.markdown("---")
            st.markdown("### 🤖 AI Care Advice")
            with st.spinner("Getting AI advice…"):
                bot_q = f"My {plant_name} is showing condition: {condition}. Give me care tips."
                advice = st.session_state.bot.ask(bot_q)
            st.markdown(advice)

    else:
        st.info("📸 Upload or take a photo of your plant to get a health diagnosis.")

        # Show general care tips
        st.markdown("### 💡 General Plant Care Tips")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **💧 Watering**
            - Check soil before watering
            - Water in the morning
            - Ensure good drainage
            - Adjust by season

            **☀️ Light**
            - Most plants: bright indirect light
            - Rotate every 2 weeks
            - Clean dusty leaves
            """)
        with col2:
            st.markdown("""
            **🌱 Soil & Fertilizer**
            - Repot every 1–2 years
            - Fertilize monthly (spring–summer)
            - Use well-draining mix

            **🐛 Pests**
            - Check weekly
            - Neem oil is universal fix
            - Isolate infected plants
            """)


# ══════════════════════════════════════════════════════════════
#  PAGE: CHATBOT
# ══════════════════════════════════════════════════════════════
def chatbot_page():
    st.markdown("""
    <div class="hero">
      <h1>🤖 Plant AI Chatbot</h1>
      <p>Ask anything about plants — care, diseases, medicinal uses, recommendations & more</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Quick prompts ─────────────────────────────────────────
    st.markdown("**💡 Quick questions:**")
    qp_cols = st.columns(4)
    quick_prompts = [
        "💧 How often to water Tulsi?",
        "🌿 Recommend beginner plants",
        "🐛 My leaves are turning yellow",
        "🏥 Medicinal uses of Neem",
        "🌧️ Monsoon care tips",
        "🌱 Best soil for succulents",
        "✂️ When to prune plants?",
        "☀️ Low light indoor plants",
    ]
    for i, qp in enumerate(quick_prompts):
        with qp_cols[i % 4]:
            if st.button(qp, key=f"qp_{i}"):
                # Inject as user message
                st.session_state.messages.append({"role": "user", "content": qp})
                user_ctx = (f"User is from {st.session_state.profile['city']}. "
                            f"People at home: {st.session_state.extra_details['people_at_home']}.")
                resp = st.session_state.bot.ask(qp + " " + user_ctx)
                st.session_state.messages.append({"role": "assistant", "content": resp})
                st.rerun()

    st.markdown("---")

    # ── Chat history display ──────────────────────────────────
    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align:center; padding:2rem; color:#6b7280">
              <div style="font-size:3rem">🌿</div>
              <div style="font-size:1.1rem; margin-top:0.5rem">
                Hello! I'm your Smart Plant Assistant.<br>
                Ask me anything about plants!
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.messages:
                role    = msg["role"]
                content = msg["content"]
                if role == "user":
                    st.markdown(
                        f'<div class="chat-label" style="text-align:right">You</div>'
                        f'<div class="chat-bubble-user">{content}</div>',
                        unsafe_allow_html=True)
                else:
                    # Render markdown in bot messages
                    st.markdown(
                        f'<div class="chat-label">🌿 Plant Assistant</div>',
                        unsafe_allow_html=True)
                    st.markdown(content)

    # ── Chat input ────────────────────────────────────────────
    question = st.chat_input("Ask about plants… (e.g. 'How do I care for Neem?')")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})

        user_ctx = (f"User is from {st.session_state.profile['city']}. "
                    f"People at home: {st.session_state.extra_details['people_at_home']}.")

        with st.spinner("🌿 Thinking…"):
            response = st.session_state.bot.ask(question + " " + user_ctx)

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()

    # ── Controls ──────────────────────────────────────────────
    col_clr, col_exp = st.columns([1, 3])
    with col_clr:
        if st.button("🗑️ Clear chat"):
            st.session_state.messages = []
            st.session_state.bot.reset_memory()
            st.rerun()

    # ── Growth log section ────────────────────────────────────
    with st.expander("📊 Plant Growth Tracker"):
        st.markdown("**Log your plant's growth:**")
        gl1, gl2, gl3, gl4 = st.columns(4)
        with gl1: g_plant  = st.text_input("Plant name", key="g_plant")
        with gl2: g_height = st.number_input("Height (cm)", 0, 500, key="g_height")
        with gl3: g_date   = st.date_input("Date", key="g_date")
        with gl4: g_notes  = st.text_input("Notes", key="g_notes")

        if st.button("➕ Log Growth"):
            if g_plant:
                entry = {
                    "date":   str(g_date),
                    "plant":  g_plant,
                    "height": f"{g_height} cm",
                    "notes":  g_notes or "—",
                }
                st.session_state.bot.growth_log.append(entry)
                st.success(f"✅ Growth logged for {g_plant}!")
            else:
                st.warning("Please enter a plant name.")

        if st.session_state.bot.growth_log:
            log_df = pd.DataFrame(st.session_state.bot.growth_log)
            st.dataframe(log_df, use_container_width=True)

            # If single plant selected, show trend
            plants_in_log = log_df["plant"].unique()
            if len(plants_in_log) > 0:
                selected = st.selectbox("📈 View growth trend for:", plants_in_log)
                plant_df = log_df[log_df["plant"] == selected].copy()
                plant_df["height_num"] = plant_df["height"].str.extract(r"(\d+)").astype(float)
                if len(plant_df) > 1:
                    st.line_chart(plant_df.set_index("date")["height_num"])
        else:
            st.info("No growth entries yet. Log your first entry above!")


# ══════════════════════════════════════════════════════════════
#  PAGE: PROFILE
# ══════════════════════════════════════════════════════════════
def profile_page():
    user_name = st.session_state.profile["name"] or "Guest"
    city_disp = st.session_state.profile["city"] or "Location not set"

    st.markdown(f"""
    <div class="hero">
      <div style="font-size:4rem">🌿</div>
      <h1>{user_name}</h1>
      <p>📍 {city_disp}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 👤 Personal Information")
    c1, c2 = st.columns(2)
    with c1:
        name   = st.text_input("Full Name",    st.session_state.profile["name"])
        people = st.text_input("People at Home", st.session_state.extra_details["people_at_home"])
        floor  = st.text_input("Floor Number",  st.session_state.extra_details["floor_no"])
    with c2:
        email  = st.text_input("Email",  st.session_state.profile["email"])
        city   = st.text_input("City",   st.session_state.profile["city"])
        office = st.time_input("Office Leave Time")
        home_t = st.time_input("Home Arrival Time")

    st.markdown("### 🔔 Notification Preferences")
    tone = st.selectbox("Notification Tone",
                         ["Bell", "Chime", "Soft Alert", "Nature"],
                         index=["Bell", "Chime", "Soft Alert", "Nature"].index(
                             st.session_state.extra_details["notification_tone"]))

    if st.button("▶️ Play Tone Preview"):
        st.audio("https://www.soundjay.com/buttons/sounds/button-3.mp3")

    st.markdown("---")
    col_save, col_logout = st.columns([3, 1])
    with col_save:
        if st.button("💾 Save All Details"):
            st.session_state.profile.update({
                "name": name, "email": email, "city": city})
            st.session_state.extra_details.update({
                "people_at_home":    people,
                "office_time":       str(office),
                "home_time":         str(home_t),
                "floor_no":          floor,
                "notification_tone": tone,
            })
            st.success("✅ All details saved!")
    with col_logout:
        if st.button("🚪 Logout"):
            st.session_state.profile = {
                "name": "", "email": "", "city": "", "adopted_plants": []}
            st.session_state.page = "home"
            st.rerun()


# ══════════════════════════════════════════════════════════════
#  ROUTER
# ══════════════════════════════════════════════════════════════
page = st.session_state.page

if   page == "home":     home_page()
elif page == "adoption": adoption_page()
elif page == "care":     care_page()
elif page == "chatbot":  chatbot_page()
elif page == "profile":  profile_page()
else:
    st.error(f"Unknown page: {page}")
    st.session_state.page = "home"
    st.rerun()