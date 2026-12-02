"""
Clinical Decision Support, Diet Prescription & Exercise Rehabilitation Engine
Computes:
- NEWS2 (National Early Warning Score 2)
- Detected clinical conditions from vitals + AD8232 ECG + MAX30102 PPG + symptoms
- Personalized Recommended Diets (macronutrients, foods to eat/avoid, hydration)
- Personalized Recommended Exercises (safe intensity, routines, HR zones, stop rules)
"""

from typing import Dict, List, Any


def compute_news2_scalar(
    spo2: float,
    heart_rate: float,
    bp_systolic: float,
    body_temp_c: float,
    respiratory_rate: float,
) -> int:
    score = 0
    # Respiration
    if respiratory_rate <= 8 or respiratory_rate >= 25:
        score += 3
    elif 21 <= respiratory_rate <= 24:
        score += 2
    elif 9 <= respiratory_rate <= 11:
        score += 1

    # SpO2
    if spo2 <= 91:
        score += 3
    elif 92 <= spo2 <= 93:
        score += 2
    elif 94 <= spo2 <= 95:
        score += 1

    # Systolic BP
    if bp_systolic <= 90 or bp_systolic >= 220:
        score += 3
    elif 91 <= bp_systolic <= 100:
        score += 2
    elif 101 <= bp_systolic <= 110:
        score += 1

    # Heart Rate
    if heart_rate <= 40 or heart_rate >= 131:
        score += 3
    elif 111 <= heart_rate <= 130:
        score += 2
    elif (41 <= heart_rate <= 50) or (91 <= heart_rate <= 110):
        score += 1

    # Body Temperature
    if body_temp_c <= 35.0:
        score += 3
    elif body_temp_c >= 39.1:
        score += 2
    elif (35.1 <= body_temp_c <= 36.0) or (38.1 <= body_temp_c <= 39.0):
        score += 1

    return int(score)


def assess_patient_conditions(patient: Dict[str, Any]) -> List[str]:
    conditions = []
    spo2 = float(patient.get("spo2", 98))
    hr = float(patient.get("heart_rate", 75))
    sbp = float(patient.get("bp_systolic", 120))
    dbp = float(patient.get("bp_diastolic", 80))
    temp = float(patient.get("body_temp_c", 36.8))
    rr = float(patient.get("respiratory_rate", 16))
    st_dev = abs(float(patient.get("ad8232_st_dev_mv", 0.0)))
    hrv = float(patient.get("ad8232_hrv_ms", 42.0))
    qrs = float(patient.get("ad8232_qrs_ms", 92.0))

    if spo2 < 88:
        conditions.append("Severe Hypoxemia (Critical O2 Desaturation)")
    elif spo2 < 94:
        conditions.append("Mild-to-Moderate Hypoxemia")

    if sbp >= 180 or dbp >= 120:
        conditions.append("Hypertensive Crisis")
    elif sbp >= 140 or dbp >= 90:
        conditions.append("Stage 2 Hypertension")
    elif sbp < 90 or (hr / max(sbp, 1.0)) > 1.0:
        conditions.append("Hypotension / Elevated Shock Index")

    if hr >= 125:
        conditions.append("Severe Tachycardia")
    elif hr >= 100:
        conditions.append("Sinus Tachycardia")
    elif hr <= 48:
        conditions.append("Bradycardia")

    if temp >= 39.0:
        conditions.append("High-Grade Pyrexia / Possible Sepsis")
    elif temp >= 37.8:
        conditions.append("Febrile State")
    elif temp <= 35.3:
        conditions.append("Hypothermia")

    if rr >= 24:
        conditions.append("Tachypnea / Respiratory Distress")

    if st_dev >= 0.15 or qrs >= 120 or hrv < 18:
        conditions.append("AD8232 ECG Abnormality (Arrhythmia / ST Shift / Low HRV)")

    if patient.get("symptom_chest_pain", 0):
        conditions.append("Anginal / Chest Pain Presentation")
    if patient.get("symptom_shortness_breath", 0) and spo2 < 95:
        conditions.append("Cardiopulmonary Dyspnea")

    if not conditions:
        conditions.append("Hemodynamically & Electrically Stable Baseline")

    return conditions


DIET_LIBRARY = {
    "hypertensive": {
        "plan_name": "DASH Cardioprotective Low-Sodium Protocol",
        "target_calories": "1,800 - 2,100 kcal/day",
        "sodium_limit": "< 1,500 mg/day",
        "hydration": "2.0 - 2.4 L/day (avoid caffeinated/energy drinks)",
        "key_nutrients": ["Potassium (4,700 mg)", "Magnesium (420 mg)", "Omega-3 EPA/DHA", "Soluble Fiber (30g)"],
        "foods_to_eat": [
            "Leafy greens (spinach, kale), beets, and potassium-rich avocado",
            "Oats, quinoa, chia seeds, and unsalted walnuts/almonds",
            "Wild-caught fatty fish (salmon, mackerel) 3x/week",
            "Berries (blueberries, strawberries) & hibiscus tea (natural ACE support)",
        ],
        "foods_to_avoid": [
            "Processed meats, canned soups, pickles, and salty snacks",
            "Excess caffeine (>150 mg/day), alcohol, and refined sugars",
            "Trans fats and deep-fried foods",
        ],
        "meal_schedule": "Breakfast: Steel-cut oats + berries + flaxseed | Lunch: Grilled salmon salad + quinoa | Dinner: Steamed veggies + lentils + olive oil",
    },
    "hypoxia_respiratory": {
        "plan_name": "Respiratory-Sparing High-Protein Anti-Inflammatory Diet",
        "target_calories": "2,000 - 2,300 kcal/day (5-6 small meals)",
        "sodium_limit": "< 2,000 mg/day",
        "hydration": "2.2 - 2.8 L warm fluids/day (to thin airway secretions)",
        "key_nutrients": ["Higher Healthy Fats (lowers CO2 quotient)", "Lean Protein (1.2g/kg)", "Vitamin D & C", "Antioxidant Polyphenols"],
        "foods_to_eat": [
            "Small, frequent high-protein meals (eggs, Greek yogurt, tofu, poultry)",
            "Healthy monounsaturated fats (extra virgin olive oil, avocado, nut butters)",
            "Vitamin C & Zinc sources (bell peppers, citrus, pumpkin seeds)",
            "Warm ginger-turmeric broth and steamed cruciferous vegetables",
        ],
        "foods_to_avoid": [
            "Large heavy high-carb meals (increases CO2 production & diaphragm pressure)",
            "Carbonated beverages and gas-forming foods (beans in excess, sodas)",
            "Sulfites, cured meats, and ultra-processed dairy if mucus thickens",
        ],
        "meal_schedule": "5 small nutrient-dense meals: Morning eggs + avocado | Mid-morning smoothie | Afternoon poached chicken + greens | Evening warm soup + fish",
    },
    "fever_sepsis": {
        "plan_name": "Hypermetabolic Fever Hydration & Electrolyte Recovery Plan",
        "target_calories": "2,100 - 2,400 kcal/day (easily digestible)",
        "sodium_limit": "Balanced electrolyte replenishment (ORS/broth)",
        "hydration": "2.8 - 3.5 L/day (ORS, coconut water, clear broths)",
        "key_nutrients": ["Electrolytes (Na/K/Cl)", "Zinc & Vitamin C", "Easily Absorbed Amino Acids", "B-Complex Vitamins"],
        "foods_to_eat": [
            "Oral Rehydration Solution (ORS), clear bone/vegetable broth, coconut water",
            "Soft complex carbs & light proteins (khichdi/rice porridge, soft-boiled eggs, yogurt)",
            "Probiotic kefir/curd and antioxidant-rich kiwi, papaya, steamed apples",
            "Herbal infusions (chamomile, tulsi, ginger-lemon)",
        ],
        "foods_to_avoid": [
            "Heavy red meats, greasy/spicy foods, and raw/unwashed salads",
            "Alcohol, sugary sodas, and iced caffeinated drinks",
            "Dry hard-to-digest snacks",
        ],
        "meal_schedule": "Hourly electrolyte sips | Light semi-solid meals every 3 hours: warm rice-lentil broth, probiotic yogurt, poached protein, citrus hydration",
    },
    "cardiac_arrhythmia": {
        "plan_name": "Cardiac Rhythm & Electrolyte Stabilization Diet",
        "target_calories": "1,850 - 2,150 kcal/day",
        "sodium_limit": "< 1,800 mg/day",
        "hydration": "2.0 - 2.5 L/day steady intake (avoid dehydration spikes)",
        "key_nutrients": ["Magnesium", "Potassium", "CoQ10-rich whole foods", "Marine Omega-3s"],
        "foods_to_eat": [
            "Magnesium-rich pumpkin seeds, Swiss chard, black beans, dark cocoa (85%)",
            "Potassium-rich bananas, sweet potato, white beans, oranges",
            "Sardines, salmon, walnuts, and extra-virgin olive oil",
            "Whole barley, buckwheat, and antioxidant berries",
        ],
        "foods_to_avoid": [
            "All stimulants: espresso, energy drinks, pre-workouts, high-caffeine tea",
            "Alcohol (major atrial fibrillation / arrhythmia trigger)",
            "High-tyramine aged cheeses & excessive simple sugars",
        ],
        "meal_schedule": "Breakfast: Banana + chia + almond milk porridge | Lunch: Mediterranean lentil & olive bowl | Dinner: Baked trout + sweet potato + spinach",
    },
    "preventive_wellness": {
        "plan_name": "Balanced Mediterranean Preventive Wellness Diet",
        "target_calories": "2,000 - 2,300 kcal/day",
        "sodium_limit": "< 2,300 mg/day",
        "hydration": "2.2 - 2.6 L water/day",
        "key_nutrients": ["Plant Fiber (32g+)", "Polyphenols", "Balanced Lean Protein", "Healthy Fats"],
        "foods_to_eat": [
            "Colorful vegetables (5+ servings/day) & whole fruits",
            "Whole grains (millet, oats, brown rice), legumes, and fermented foods",
            "Lean poultry, fish, eggs, or plant proteins with olive oil",
            "Mixed raw nuts and green tea",
        ],
        "foods_to_avoid": [
            "Ultra-processed packaged snacks and sugary beverages",
            "Refined white flour pastries and hydrogenated oils",
        ],
        "meal_schedule": "Breakfast: Vegetable omelet + whole-grain toast | Lunch: Chickpea & roasted veggie bowl | Dinner: Grilled lean protein + greens",
    },
}


EXERCISE_LIBRARY = {
    "critical_stabilization": {
        "protocol_name": "Critical Care Bed-Rest & Guided Respiratory Stabilization",
        "clearance_status": "STRICT MEDICAL CLEARANCE REQUIRED — NO EXERTION",
        "intensity": "Rest / Passive Only (RPE 1-2/10)",
        "target_hr_zone": "Keep HR strictly below resting + 10 BPM",
        "weekly_frequency": "Continuous clinical monitoring; passive micro-movements only when cleared",
        "routines": [
            "Semi-Fowler's positioning (30-45° head elevation) to ease lung expansion",
            "Gentle Pursed-Lip Breathing: inhale 2s through nose, exhale 4s softly (3 min every 2 hours)",
            "Passive ankle pumps (10 reps/hour in bed) to prevent DVT if cleared by nurse",
        ],
        "stop_warnings": [
            "STOP IMMEDIATELY if chest pain, SpO2 < 90%, dizziness, or systolic BP > 180 / < 90 occurs.",
            "Do NOT attempt standing exercises, resistance training, or stair climbing.",
        ],
    },
    "high_risk_supervised": {
        "protocol_name": "Low-Load Monitored Cardiopulmonary Rehab",
        "clearance_status": "Physician-Supervised Light Activity Only",
        "intensity": "Very Light (RPE 2-3/10)",
        "target_hr_zone": "Resting HR + 10 to +20 BPM max",
        "weekly_frequency": "Short 5-10 min bouts, 2x daily with AD8232/MAX30102 monitoring",
        "routines": [
            "Seated Diaphragmatic & Pursed-Lip Breathing (5 min, 2x/day)",
            "Seated Arm Raises & Gentle Shoulder Rolls (8-10 slow reps)",
            "Flat-surface slow indoor walking (5-8 minutes) with continuous SpO2 check (>92%)",
            "Gentle Calf Raises holding chair support (10 reps)",
        ],
        "stop_warnings": [
            "Halt if SpO2 drops >3% below baseline, HR exceeds 115 BPM, or palpitations appear.",
            "Avoid isometric holds (heavy lifting/Valsalva) which spike blood pressure.",
        ],
    },
    "moderate_risk_rehab": {
        "protocol_name": "Zone-2 Aerobic & Blood-Pressure Conditioning",
        "clearance_status": "Cleared for Moderate Controlled Exercise",
        "intensity": "Light-to-Moderate (RPE 4-5/10 — Talk Test Comfortable)",
        "target_hr_zone": "55% - 68% of Max HR (220 - age)",
        "weekly_frequency": "25-30 min/day, 5 days/week",
        "routines": [
            "5 min warm-up: dynamic joint mobility + slow marching",
            "20 min brisk flat walking or stationary cycling at conversational pace",
            "Light resistance bands (2 sets x 12 reps: rows, wall push-ups, chair squats; no breath-holding)",
            "5 min cool-down: box breathing (4-4-4-4) & hamstring/calf stretching",
        ],
        "stop_warnings": [
            "Maintain steady breathing during all resistance reps (exhale on effort).",
            "Pause if chest tightness, irregular pulse, or lightheadedness develops.",
        ],
    },
    "low_normal_conditioning": {
        "protocol_name": "Full Cardiopulmonary & HRV Optimization Program",
        "clearance_status": "Fully Cleared for Aerobic & Strength Training",
        "intensity": "Moderate-to-Vigorous (RPE 6-7/10)",
        "target_hr_zone": "65% - 82% of Max HR (Zone 2 base + 1-2x/wk Zone 3-4 intervals)",
        "weekly_frequency": "35-45 min/day, 5 days/week (3 aerobic + 2 strength/mobility)",
        "routines": [
            "35 min brisk jogging, cycling, or swimming (Zone 2 aerobic endurance)",
            "Functional strength circuit (3 sets x 12 reps: squats, lunges, push-ups, planks, rows)",
            "10 min Yoga / Vagal-Tone Breathwork (4-7-8 breathing) to boost AD8232 HRV",
            "Daily 8,500+ steps active lifestyle target",
        ],
        "stop_warnings": [
            "Include 5-min warm-up and cool-down; stay hydrated during sessions.",
            "Verify recovery HR drops >= 15 BPM within 1 minute post-exercise.",
        ],
    },
}


def get_recommended_diet(patient: Dict[str, Any]) -> Dict[str, Any]:
    spo2 = float(patient.get("spo2", 98))
    sbp = float(patient.get("bp_systolic", 120))
    dbp = float(patient.get("bp_diastolic", 80))
    temp = float(patient.get("body_temp_c", 36.8))
    hr = float(patient.get("heart_rate", 75))
    st_dev = abs(float(patient.get("ad8232_st_dev_mv", 0.0)))
    qrs = float(patient.get("ad8232_qrs_ms", 92.0))

    if temp >= 37.8 or patient.get("symptom_fever", 0):
        key = "fever_sepsis"
    elif spo2 < 94 or float(patient.get("respiratory_rate", 16)) >= 22:
        key = "hypoxia_respiratory"
    elif st_dev >= 0.12 or qrs >= 115 or hr >= 115 or hr <= 48 or patient.get("symptom_palpitations", 0):
        key = "cardiac_arrhythmia"
    elif sbp >= 135 or dbp >= 88:
        key = "hypertensive"
    else:
        key = "preventive_wellness"

    return {"diet_key": key, **DIET_LIBRARY[key]}


def get_recommended_exercise(patient: Dict[str, Any], risk_category: str) -> Dict[str, Any]:
    if risk_category == "Critical Risk" or float(patient.get("spo2", 98)) < 89 or float(patient.get("bp_systolic", 120)) >= 180 or float(patient.get("body_temp_c", 36.8)) >= 39.0:
        key = "critical_stabilization"
    elif risk_category == "High Risk":
        key = "high_risk_supervised"
    elif risk_category == "Moderate Risk":
        key = "moderate_risk_rehab"
    else:
        key = "low_normal_conditioning"

    return {"exercise_key": key, **EXERCISE_LIBRARY[key]}
