import tkinter as tk
from tkinter import ttk, messagebox
import sqlite3
import math
import random
import sys
import os

# Charts
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# Try to import scikit-learn; fallback to formula if unavailable
SKLEARN_AVAILABLE = True
try:
    from sklearn.ensemble import RandomForestRegressor
    import numpy as np
except Exception:
    SKLEARN_AVAILABLE = False

# -----------------------------
# App Constants & Simple Data
# -----------------------------
DB_PATH = "aidiet.db"

ACTIVITY_LEVELS = {
    "Sedentary (little/no exercise)": 1.2,
    "Lightly Active (1-3 days/wk)": 1.375,
    "Moderately Active (3-5 days/wk)": 1.55,
    "Very Active (6-7 days/wk)": 1.725,
    "Super Active (physical job/athlete)": 1.9
}

GOALS = {
    "Weight Loss": -500,    # kcal/day deficit
    "Maintain": 0,
    "Weight Gain": 300      # kcal/day surplus
}

DIET_TYPES = ["Veg", "Non-Veg", "Vegan"]

# sample mini "meal database"
# calories are approximate; macros in grams; ingredients for allergy filtering (simple contains-match)
MEALS = [
    # Breakfast
    {"name": "Oats with Fruits", "meal_type": "Breakfast", "diet": "Veg", "cal": 320, "carb": 55, "protein": 10, "fat": 8, "ingredients": "oats,milk,banana,berries"},
    {"name": "Paneer Sandwich", "meal_type": "Breakfast", "diet": "Veg", "cal": 380, "carb": 45, "protein": 20, "fat": 12, "ingredients": "paneer,bread,veggies"},
    {"name": "Tofu Scramble", "meal_type": "Breakfast", "diet": "Vegan", "cal": 300, "carb": 20, "protein": 22, "fat": 12, "ingredients": "tofu,veggies"},
    {"name": "Eggs & Toast", "meal_type": "Breakfast", "diet": "Non-Veg", "cal": 340, "carb": 28, "protein": 20, "fat": 14, "ingredients": "eggs,bread,butter"},
    # Lunch
    {"name": "Dal, Rice & Salad", "meal_type": "Lunch", "diet": "Veg", "cal": 520, "carb": 75, "protein": 18, "fat": 12, "ingredients": "lentils,rice,salad"},
    {"name": "Grilled Chicken Bowl", "meal_type": "Lunch", "diet": "Non-Veg", "cal": 560, "carb": 60, "protein": 38, "fat": 16, "ingredients": "chicken,rice,veggies"},
    {"name": "Chickpea Quinoa Bowl", "meal_type": "Lunch", "diet": "Vegan", "cal": 540, "carb": 70, "protein": 22, "fat": 14, "ingredients": "chickpeas,quinoa,veggies"},
    {"name": "Paneer Rice Bowl", "meal_type": "Lunch", "diet": "Veg", "cal": 580, "carb": 65, "protein": 26, "fat": 18, "ingredients": "paneer,rice,veggies"},
    # Dinner
    {"name": "Roti, Sabzi & Curd", "meal_type": "Dinner", "diet": "Veg", "cal": 520, "carb": 60, "protein": 20, "fat": 16, "ingredients": "wheat,vegetables,curd"},
    {"name": "Fish Curry & Rice", "meal_type": "Dinner", "diet": "Non-Veg", "cal": 600, "carb": 55, "protein": 35, "fat": 22, "ingredients": "fish,spices,rice"},
    {"name": "Tofu Stir-fry & Rice", "meal_type": "Dinner", "diet": "Vegan", "cal": 520, "carb": 55, "protein": 24, "fat": 16, "ingredients": "tofu,vegetables,rice"},
    {"name": "Khichdi & Salad", "meal_type": "Dinner", "diet": "Veg", "cal": 480, "carb": 72, "protein": 16, "fat": 8, "ingredients": "rice,moong dal,spices"},
    # Snacks
    {"name": "Peanut Chaat", "meal_type": "Snack", "diet": "Vegan", "cal": 220, "carb": 18, "protein": 10, "fat": 12, "ingredients": "peanuts,onion,tomato,spices"},
    {"name": "Fruit & Yogurt", "meal_type": "Snack", "diet": "Veg", "cal": 200, "carb": 30, "protein": 8, "fat": 4, "ingredients": "curd,fruits"},
    {"name": "Boiled Eggs", "meal_type": "Snack", "diet": "Non-Veg", "cal": 160, "carb": 2, "protein": 13, "fat": 10, "ingredients": "eggs"},
    {"name": "Roasted Chana", "meal_type": "Snack", "diet": "Vegan", "cal": 180, "carb": 28, "protein": 9, "fat": 2, "ingredients": "chickpeas"},
]

# -----------------------------
# Utils
# -----------------------------
def ensure_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT UNIQUE,
        password TEXT,
        gender TEXT,
        age INTEGER,
        weight REAL,
        height REAL,
        activity TEXT,
        goal TEXT,
        diet_type TEXT,
        allergies TEXT
    )
    """)
    conn.commit()
    conn.close()

def bmr_mifflin(gender: str, weight: float, height: float, age: int) -> float:
    # weight (kg), height (cm), age (years)
    if gender.lower().startswith("m"):
        return 10*weight + 6.25*height - 5*age + 5
    else:
        return 10*weight + 6.25*height - 5*age - 161

def bmi_calc(weight: float, height_cm: float) -> float:
    h_m = height_cm / 100.0
    if h_m <= 0:
        return 0.0
    return weight / (h_m**2)

def activity_factor(level: str) -> float:
    return ACTIVITY_LEVELS.get(level, 1.2)

def goal_offset(goal: str) -> int:
    return GOALS.get(goal, 0)

def clean_allergy_list(allergy_text: str):
    if not allergy_text: return []
    return [a.strip().lower() for a in allergy_text.split(",") if a.strip()]

def contains_allergen(meal, allergy_list):
    if not allergy_list:
        return False
    ing = meal.get("ingredients","").lower()
    return any(a in ing for a in allergy_list)

# -----------------------------
# Simple ML Calorie Model
# -----------------------------
class CalorieModel:
    def __init__(self):
        self.model = None
        self.scalers = None
        self.using_formula = not SKLEARN_AVAILABLE
        if SKLEARN_AVAILABLE:
            self._train_synthetic_model()
        else:
            # Fallback to formula-based prediction
            pass

    def _train_synthetic_model(self):
        # Create synthetic training data based on BMR formula + noise
        rng = np.random.default_rng(42)
        n = 2500
        # features: age, weight, height, gender(0=f,1=m), activity_idx(0..4), goal(-1,0,1), bmi
        ages = rng.integers(18, 65, size=n)
        weights = rng.uniform(45, 110, size=n)
        heights = rng.uniform(150, 195, size=n)
        genders = rng.integers(0, 2, size=n) # 0 F,1 M
        activity_keys = list(ACTIVITY_LEVELS.keys())
        acts_idx = rng.integers(0, len(activity_keys), size=n)
        goals_idx = rng.integers(-1, 2, size=n)  # -1 loss, 0 maintain, 1 gain
        bmis = weights / ((heights/100)**2)

        # Compute "true" calories from formula
        bmr = np.where(genders==1,
                       10*weights + 6.25*heights - 5*ages + 5,
                       10*weights + 6.25*heights - 5*ages - 161)

        act_factors = np.array([list(ACTIVITY_LEVELS.values())[i] for i in acts_idx])
        base_cals = bmr * act_factors
        goal_offsets = np.where(goals_idx==-1, -500, np.where(goals_idx==0, 0, 300))
        y = base_cals + goal_offsets + rng.normal(0, 60, size=n)

        X = np.column_stack([ages, weights, heights, genders, acts_idx, goals_idx, bmis])

        self.model = RandomForestRegressor(n_estimators=160, random_state=42)
        self.model.fit(X, y)
        self.using_formula = False

    def predict(self, gender: str, age: int, weight: float, height: float, activity: str, goal: str) -> float:
        # If sklearn missing, use formula directly
        if self.using_formula:
            base = bmr_mifflin(gender, weight, height, age) * activity_factor(activity)
            return max(1200.0, base + goal_offset(goal))

        # Map to feature vector for model
        g = 1 if gender.lower().startswith("m") else 0
        act_idx = list(ACTIVITY_LEVELS.keys()).index(activity) if activity in ACTIVITY_LEVELS else 0
        goal_idx = -1 if goal == "Weight Loss" else (0 if goal == "Maintain" else 1)
        bmi = bmi_calc(weight, height)
        X = np.array([[age, weight, height, g, act_idx, goal_idx, bmi]])
        pred = float(self.model.predict(X)[0])
        # clamp to reasonable range
        return float(max(1200.0, min(4200.0, pred)))

# -----------------------------
# Recommendation Engine
# -----------------------------
def recommend_day_plan(target_kcal: float, diet_type: str, allergies_text: str):
    """
    Very simple greedy packer across {Breakfast, Lunch, Dinner, Snack}
    1) Filter by diet type
    2) Exclude meals with allergens
    3) For each meal_type, pick the item that best fits 1/4 of target
    """
    allergy_list = clean_allergy_list(allergies_text)
    pool = [m for m in MEALS if (diet_type == m["diet"] or (diet_type == "Veg" and m["diet"]=="Vegan"))]
    pool = [m for m in pool if not contains_allergen(m, allergy_list)]

    types = ["Breakfast", "Lunch", "Dinner", "Snack"]
    per_block = target_kcal / 4.0

    plan = []
    chosen_names = set()
    for t in types:
        candidates = [m for m in pool if m["meal_type"] == t and m["name"] not in chosen_names]
        if not candidates:
            # fallback from any meal type (rare)
            candidates = [m for m in pool if m["name"] not in chosen_names]
        if not candidates:
            continue
        # pick closest calories to per_block
        best = min(candidates, key=lambda m: abs(m["cal"] - per_block))
        plan.append(best)
        chosen_names.add(best["name"])

    total = {"cal": 0, "carb": 0, "protein": 0, "fat": 0}
    for m in plan:
        total["cal"] += m["cal"]
        total["carb"] += m["carb"]
        total["protein"] += m["protein"]
        total["fat"] += m["fat"]

    return plan, total

# -----------------------------
# Tkinter UI
# -----------------------------
class DietPlannerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Diet Planner (Tkinter + ML)")
        self.root.geometry("980x680")
        self.model = CalorieModel()
        ensure_db()

        self.user_id = None  # after login
        self.current_plan = None  # (plan_list, totals)

        self._build_ui()

    def _build_ui(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True, padx=8, pady=8)

        self.frame_auth = ttk.Frame(nb)
        self.frame_profile = ttk.Frame(nb)
        self.frame_plan = ttk.Frame(nb)
        self.frame_about = ttk.Frame(nb)

        nb.add(self.frame_auth, text="Login / Register")
        nb.add(self.frame_profile, text="Profile & Preferences")
        nb.add(self.frame_plan, text="Plan & Dashboard")
        nb.add(self.frame_about, text="About")

        self._build_auth_tab()
        self._build_profile_tab()
        self._build_plan_tab()
        self._build_about_tab()

    # ----------------- Auth Tab -----------------
    def _build_auth_tab(self):
        frm = self.frame_auth
        frm.columnconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)

        # Register
        reg = ttk.LabelFrame(frm, text="Register")
        reg.grid(row=0, column=0, padx=12, pady=12, sticky="nsew")

        self.reg_name = tk.StringVar()
        self.reg_email = tk.StringVar()
        self.reg_pass = tk.StringVar()

        ttk.Label(reg, text="Name").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(reg, textvariable=self.reg_name, width=28).grid(row=0, column=1, padx=6, pady=6)

        ttk.Label(reg, text="Email").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(reg, textvariable=self.reg_email, width=28).grid(row=1, column=1, padx=6, pady=6)

        ttk.Label(reg, text="Password").grid(row=2, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(reg, textvariable=self.reg_pass, show="*", width=28).grid(row=2, column=1, padx=6, pady=6)

        ttk.Button(reg, text="Create Account", command=self.register_user).grid(row=3, column=0, columnspan=2, pady=10)

        # Login
        log = ttk.LabelFrame(frm, text="Login")
        log.grid(row=0, column=1, padx=12, pady=12, sticky="nsew")

        self.log_email = tk.StringVar()
        self.log_pass = tk.StringVar()

        ttk.Label(log, text="Email").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(log, textvariable=self.log_email, width=28).grid(row=0, column=1, padx=6, pady=6)

        ttk.Label(log, text="Password").grid(row=1, column=0, sticky="w", padx=6, pady=6)
        ttk.Entry(log, textvariable=self.log_pass, show="*", width=28).grid(row=1, column=1, padx=6, pady=6)

        ttk.Button(log, text="Login", command=self.login_user).grid(row=2, column=0, columnspan=2, pady=10)

    def register_user(self):
        name = self.reg_name.get().strip()
        email = self.reg_email.get().strip().lower()
        password = self.reg_pass.get().strip()
        if not (name and email and password):
            messagebox.showwarning("Missing Info", "Please fill all fields.")
            return

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        try:
            c.execute("INSERT INTO users(name,email,password) VALUES(?,?,?)", (name, email, password))
            conn.commit()
            messagebox.showinfo("Success", "Account created! Now log in.")
        except sqlite3.IntegrityError:
            messagebox.showerror("Error", "Email already registered.")
        finally:
            conn.close()

    def login_user(self):
        email = self.log_email.get().strip().lower()
        password = self.log_pass.get().strip()
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id,name FROM users WHERE email=? AND password=?", (email, password))
        row = c.fetchone()
        conn.close()
        if row:
            self.user_id = row[0]
            messagebox.showinfo("Welcome", f"Hello, {row[1]}! You are logged in.")
            # Optionally load profile if saved before
            self.load_profile_for_user()
        else:
            messagebox.showerror("Login Failed", "Invalid email/password.")

    # ----------------- Profile Tab -----------------
    def _build_profile_tab(self):
        frm = self.frame_profile
        frm.columnconfigure(0, weight=1)
        frm.columnconfigure(1, weight=1)

        left = ttk.LabelFrame(frm, text="Your Details")
        left.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        self.var_name = tk.StringVar()
        self.var_email = tk.StringVar()
        self.var_gender = tk.StringVar(value="Male")
        self.var_age = tk.StringVar(value="22")
        self.var_weight = tk.StringVar(value="70")
        self.var_height = tk.StringVar(value="173")
        self.var_activity = tk.StringVar(value=list(ACTIVITY_LEVELS.keys())[1])
        self.var_goal = tk.StringVar(value="Maintain")
        self.var_diet = tk.StringVar(value="Veg")
        self.var_allergies = tk.StringVar(value="")  # comma-separated

        r = 0
        ttk.Label(left, text="Name").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Entry(left, textvariable=self.var_name, width=30).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Email").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Entry(left, textvariable=self.var_email, width=30).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Gender").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Combobox(left, values=["Male","Female","Other"], textvariable=self.var_gender, state="readonly", width=27).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Age (years)").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Entry(left, textvariable=self.var_age, width=30).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Weight (kg)").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Entry(left, textvariable=self.var_weight, width=30).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Height (cm)").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Entry(left, textvariable=self.var_height, width=30).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Activity Level").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Combobox(left, values=list(ACTIVITY_LEVELS.keys()), textvariable=self.var_activity, state="readonly", width=27).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Goal").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Combobox(left, values=list(GOALS.keys()), textvariable=self.var_goal, state="readonly", width=27).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Diet Type").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Combobox(left, values=DIET_TYPES, textvariable=self.var_diet, state="readonly", width=27).grid(row=r-1, column=1, padx=6, pady=6)

        ttk.Label(left, text="Allergies (comma-separated)").grid(row=r, column=0, sticky="w", padx=6, pady=6); r+=1
        ttk.Entry(left, textvariable=self.var_allergies, width=30).grid(row=r-1, column=1, padx=6, pady=6)

        # Buttons
        btns = ttk.Frame(left)
        btns.grid(row=r, column=0, columnspan=2, pady=10)
        ttk.Button(btns, text="Save Profile", command=self.save_profile).grid(row=0, column=0, padx=6)
        ttk.Button(btns, text="Predict Calories (AI)", command=self.predict_calories).grid(row=0, column=1, padx=6)
        ttk.Button(btns, text="Generate Diet Plan", command=self.generate_plan).grid(row=0, column=2, padx=6)

        # Right panel: results
        right = ttk.LabelFrame(frm, text="AI Prediction & Health Metrics")
        right.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        right.columnconfigure(1, weight=1)

        self.lbl_bmi = ttk.Label(right, text="BMI: -", font=("Segoe UI", 11))
        self.lbl_bmi.grid(row=0, column=0, sticky="w", padx=6, pady=6, columnspan=2)

        self.lbl_calories = ttk.Label(right, text="Predicted Daily Calories: -", font=("Segoe UI", 11, "bold"))
        self.lbl_calories.grid(row=1, column=0, sticky="w", padx=6, pady=6, columnspan=2)

        self.lbl_note = ttk.Label(right, text="Model: RandomForest (if available) else formula", foreground="#555")
        self.lbl_note.grid(row=2, column=0, sticky="w", padx=6, pady=6, columnspan=2)

    def save_profile(self):
        if not self.user_id:
            messagebox.showwarning("Login Required", "Please log in first.")
            return

        try:
            age = int(self.var_age.get())
            weight = float(self.var_weight.get())
            height = float(self.var_height.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Age must be integer; weight/height must be numbers.")
            return

        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("""
            UPDATE users SET
              name=?, email=?, gender=?, age=?, weight=?, height=?, activity=?, goal=?, diet_type=?, allergies=?
            WHERE id=?
        """, (
            self.var_name.get().strip(),
            self.var_email.get().strip().lower(),
            self.var_gender.get(),
            age, weight, height,
            self.var_activity.get(),
            self.var_goal.get(),
            self.var_diet.get(),
            self.var_allergies.get().strip(),
            self.user_id
        ))
        conn.commit()
        conn.close()
        messagebox.showinfo("Saved", "Profile saved successfully.")

    def load_profile_for_user(self):
        if not self.user_id: return
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT name,email,gender,age,weight,height,activity,goal,diet_type,allergies FROM users WHERE id=?", (self.user_id,))
        row = c.fetchone()
        conn.close()
        if row:
            self.var_name.set(row[0] or "")
            self.var_email.set(row[1] or "")
            self.var_gender.set(row[2] or "Male")
            self.var_age.set(str(row[3] or "22"))
            self.var_weight.set(str(row[4] or "70"))
            self.var_height.set(str(row[5] or "173"))
            self.var_activity.set(row[6] or list(ACTIVITY_LEVELS.keys())[1])
            self.var_goal.set(row[7] or "Maintain")
            self.var_diet.set(row[8] or "Veg")
            self.var_allergies.set(row[9] or "")

    def predict_calories(self):
        try:
            age = int(self.var_age.get())
            weight = float(self.var_weight.get())
            height = float(self.var_height.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Age must be integer; weight/height must be numbers.")
            return

        gender = self.var_gender.get()
        activity = self.var_activity.get()
        goal = self.var_goal.get()

        # Compute BMI
        bmi = bmi_calc(weight, height)
        self.lbl_bmi.configure(text=f"BMI: {bmi:.1f}")

        # Predict calories
        cals = self.model.predict(gender, age, weight, height, activity, goal)
        self.lbl_calories.configure(text=f"Predicted Daily Calories: {cals:.0f} kcal")

        return cals

    # ----------------- Plan Tab -----------------
    def _build_plan_tab(self):
        frm = self.frame_plan
        frm.columnconfigure(0, weight=2)
        frm.columnconfigure(1, weight=3)

        left = ttk.LabelFrame(frm, text="Your Daily Plan")
        left.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        self.plan_tree = ttk.Treeview(left, columns=("meal","diet","cal","carb","protein","fat"), show="headings", height=12)
        for col, w in zip(("meal","diet","cal","carb","protein","fat"), (200,80,70,70,70,70)):
            self.plan_tree.heading(col, text=col.title())
            self.plan_tree.column(col, width=w, anchor="center")
        self.plan_tree.grid(row=0, column=0, columnspan=3, padx=6, pady=6, sticky="nsew")

        ttk.Button(left, text="Generate Diet Plan", command=self.generate_plan).grid(row=1, column=0, padx=6, pady=8, sticky="w")
        ttk.Button(left, text="Clear Plan", command=self.clear_plan).grid(row=1, column=1, padx=6, pady=8, sticky="w")

        self.lbl_totals = ttk.Label(left, text="Totals: -", font=("Segoe UI", 10, "bold"))
        self.lbl_totals.grid(row=2, column=0, columnspan=3, padx=6, pady=6, sticky="w")

        # Right: Charts
        right = ttk.LabelFrame(frm, text="Nutrition Dashboard")
        right.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

        # Placeholders for matplotlib canvases
        self.canvas_pie = None
        self.canvas_bar = None

        # Buttons
        btns = ttk.Frame(right)
        btns.pack(anchor="w", padx=6, pady=6)
        ttk.Button(btns, text="Show Macro Pie", command=self.draw_pie).grid(row=0, column=0, padx=6)
        ttk.Button(btns, text="Show Calories by Meal", command=self.draw_bar).grid(row=0, column=1, padx=6)

        # chart holders
        self.chart_holder = ttk.Frame(right)
        self.chart_holder.pack(fill="both", expand=True, padx=6, pady=6)

    def clear_plan(self):
        for i in self.plan_tree.get_children():
            self.plan_tree.delete(i)
        self.lbl_totals.configure(text="Totals: -")
        self.current_plan = None
        self._clear_charts()

    def _clear_charts(self):
        if self.canvas_pie:
            self.canvas_pie.get_tk_widget().destroy()
            self.canvas_pie = None
        if self.canvas_bar:
            self.canvas_bar.get_tk_widget().destroy()
            self.canvas_bar = None

    def generate_plan(self):
        # Ensure we have predicted calories
        cal_text = self.lbl_calories.cget("text")
        if "Predicted Daily Calories" not in cal_text:
            cals = self.predict_calories()
        else:
            try:
                cals = float(cal_text.split(":")[1].replace("kcal","").strip())
            except Exception:
                cals = self.predict_calories()

        diet_type = self.var_diet.get()
        allergies = self.var_allergies.get()

        plan, totals = recommend_day_plan(cals, diet_type, allergies)
        if not plan:
            messagebox.showwarning("No Plan", "No meals matched your filters. Try changing diet type or allergies.")
            return

        self.clear_plan()
        total_cal = 0
        for m in plan:
            self.plan_tree.insert("", "end", values=(f"{m['meal_type']}: {m['name']}", m['diet'], m['cal'], m['carb'], m['protein'], m['fat']))
            total_cal += m["cal"]

        self.lbl_totals.configure(text=f"Totals: {totals['cal']} kcal | Carbs {totals['carb']}g | Protein {totals['protein']}g | Fat {totals['fat']}g")
        self.current_plan = (plan, totals)

    def draw_pie(self):
        if not self.current_plan:
            messagebox.showinfo("No Data", "Generate a plan first.")
            return
        _, totals = self.current_plan
        labels = ["Carbs (g)", "Protein (g)", "Fat (g)"]
        sizes = [totals["carb"], totals["protein"], totals["fat"]]
        self._clear_charts()

        fig = Figure(figsize=(4.8, 3.8), dpi=100)
        ax = fig.add_subplot(111)
        ax.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
        ax.axis('equal')
        ax.set_title("Macro Distribution")

        self.canvas_pie = FigureCanvasTkAgg(fig, master=self.chart_holder)
        self.canvas_pie.draw()
        self.canvas_pie.get_tk_widget().pack(fill="both", expand=True)

    def draw_bar(self):
        if not self.current_plan:
            messagebox.showinfo("No Data", "Generate a plan first.")
            return
        plan, _ = self.current_plan
        labels = [m["meal_type"] for m in plan]
        values = [m["cal"] for m in plan]
        self._clear_charts()

        fig = Figure(figsize=(5.4, 3.8), dpi=100)
        ax = fig.add_subplot(111)
        ax.bar(labels, values)
        ax.set_title("Calories per Meal")
        ax.set_xlabel("Meal")
        ax.set_ylabel("Calories (kcal)")

        self.canvas_bar = FigureCanvasTkAgg(fig, master=self.chart_holder)
        self.canvas_bar.draw()
        self.canvas_bar.get_tk_widget().pack(fill="both", expand=True)

    # ----------------- About Tab -----------------
    def _build_about_tab(self):
        frm = self.frame_about
        txt = tk.Text(frm, wrap="word", height=20)
        txt.pack(fill="both", expand=True, padx=10, pady=10)
        txt.insert("end",
        "AI Diet Planner\n"
        "----------------\n"
        "• Tkinter desktop app with an AI calorie predictor.\n"
        "• Uses RandomForestRegressor (if scikit-learn is available) trained on synthetic data derived from the Mifflin–St Jeor formula and standard activity factors.\n"
        "• Recommends meals filtered by diet type (Veg/Non-Veg/Vegan) and allergies.\n"
        "• Shows nutrition charts (macro pie and calories by meal).\n\n"
        "Tip: Save your profile, then click ‘Predict Calories (AI)’ and ‘Generate Diet Plan’."
        )
        txt.config(state="disabled")

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    # Ensure DB exists
    ensure_db()

    root = tk.Tk()
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    app = DietPlannerApp(root)
    root.mainloop()
