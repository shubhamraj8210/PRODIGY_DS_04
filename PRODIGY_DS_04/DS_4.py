# ==========================================================
# TASK 04: TRAFFIC ACCIDENT DATA ANALYSIS
# SkillCraft Technology Internship
# Dataset: US_Accidents_March23.csv
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ==========================================================
# STEP 1: LOAD DATASET
# ==========================================================
print("⏳ Loading dataset... (Please wait, file is large)")

# Loading only 200,000 rows to save memory (you can change this)
df = pd.read_csv('US_Accidents_March23.csv', nrows=200000)

print("✅ Dataset Loaded Successfully!")
print(f"Total Rows: {df.shape[0]}")
print(f"Total Columns: {df.shape[1]}")

# ==========================================================
# STEP 2: EXPLORE DATA
# ==========================================================
print("\n--- 📋 First 5 Rows ---")
print(df.head())

print("\n--- 📋 Columns ---")
print(df.columns.tolist())

print("\n--- 📋 Missing Values (Top 10) ---")
print(df.isnull().sum().sort_values(ascending=False).head(10))

# ==========================================================
# STEP 3: DATA CLEANING
# ==========================================================
df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
df['Hour'] = df['Start_Time'].dt.hour
df['Day'] = df['Start_Time'].dt.day_name()
df['Month'] = df['Start_Time'].dt.month_name()
df['Year'] = df['Start_Time'].dt.year

df.dropna(subset=['Severity', 'Weather_Condition', 'Start_Lat', 'Start_Lng', 'Hour'], inplace=True)
print(f"\n✅ Data Cleaned! Remaining Rows: {df.shape[0]}")

# ==========================================================
# CHART 1: SEVERITY DISTRIBUTION
# ==========================================================
plt.figure(figsize=(8, 5))
sns.countplot(x='Severity', data=df, palette='Reds')
plt.title('Accident Severity Distribution', fontsize=16, fontweight='bold')
plt.xlabel('Severity Level (1=Low, 4=High)')
plt.ylabel('Number of Accidents')
plt.tight_layout()
plt.savefig('1_severity.png', dpi=100)
plt.show()

# ==========================================================
# CHART 2: ACCIDENTS BY HOUR
# ==========================================================
plt.figure(figsize=(12, 5))
sns.countplot(x='Hour', data=df, palette='coolwarm', order=range(24))
plt.title('Accidents by Hour of Day', fontsize=16, fontweight='bold')
plt.xlabel('Hour (0 = Midnight, 12 = Noon)')
plt.ylabel('Number of Accidents')
plt.tight_layout()
plt.savefig('2_hour.png', dpi=100)
plt.show()

# ==========================================================
# CHART 3: ACCIDENTS BY DAY OF WEEK
# ==========================================================
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
plt.figure(figsize=(10, 5))
sns.countplot(x='Day', data=df, palette='Set2', order=day_order)
plt.title('Accidents by Day of Week', fontsize=16, fontweight='bold')
plt.xlabel('Day')
plt.ylabel('Number of Accidents')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('3_day.png', dpi=100)
plt.show()

# ==========================================================
# CHART 4: ACCIDENTS BY MONTH
# ==========================================================
month_order = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']
plt.figure(figsize=(12, 5))
sns.countplot(x='Month', data=df, palette='viridis', order=month_order)
plt.title('Accidents by Month', fontsize=16, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Number of Accidents')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('4_month.png', dpi=100)
plt.show()

# ==========================================================
# CHART 5: WEATHER CONDITIONS
# ==========================================================
top_weather = df['Weather_Condition'].value_counts().head(10)
plt.figure(figsize=(12, 6))
sns.barplot(x=top_weather.values, y=top_weather.index, palette='OrRd_r')
plt.title('Top 10 Weather Conditions During Accidents', fontsize=16, fontweight='bold')
plt.xlabel('Number of Accidents')
plt.ylabel('Weather Condition')
plt.tight_layout()
plt.savefig('5_weather.png', dpi=100)
plt.show()

# ==========================================================
# CHART 6: ROAD FEATURES
# ==========================================================
road_features = ['Bump', 'Crossing', 'Junction', 'Stop', 'Traffic_Signal', 'Turning_Loop']
available_features = [f for f in road_features if f in df.columns]

if available_features:
    road_data = df[available_features].sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=road_data.values, y=road_data.index, palette='Blues_r')
    plt.title('Road Features Present During Accidents', fontsize=16, fontweight='bold')
    plt.xlabel('Number of Accidents')
    plt.ylabel('Road Feature')
    plt.tight_layout()
    plt.savefig('6_road_features.png', dpi=100)
    plt.show()

# ==========================================================
# CHART 7: DAY vs NIGHT ACCIDENTS
# ==========================================================
if 'Sunrise_Sunset' in df.columns:
    plt.figure(figsize=(6, 5))
    sns.countplot(x='Sunrise_Sunset', data=df, palette='Set1')
    plt.title('Day vs Night Accidents', fontsize=16, fontweight='bold')
    plt.xlabel('Time of Day')
    plt.ylabel('Number of Accidents')
    plt.tight_layout()
    plt.savefig('7_day_night.png', dpi=100)
    plt.show()

# ==========================================================
# CHART 8: TOP 10 STATES
# ==========================================================
top_states = df['State'].value_counts().head(10)
plt.figure(figsize=(10, 5))
sns.barplot(x=top_states.values, y=top_states.index, palette='Spectral')
plt.title('Top 10 States with Most Accidents', fontsize=16, fontweight='bold')
plt.xlabel('Number of Accidents')
plt.ylabel('State')
plt.tight_layout()
plt.savefig('8_states.png', dpi=100)
plt.show()

# ==========================================================
# CHART 9: TOP 10 CITIES
# ==========================================================
top_cities = df['City'].value_counts().head(10)
plt.figure(figsize=(10, 5))
sns.barplot(x=top_cities.values, y=top_cities.index, palette='magma')
plt.title('Top 10 Cities with Most Accidents', fontsize=16, fontweight='bold')
plt.xlabel('Number of Accidents')
plt.ylabel('City')
plt.tight_layout()
plt.savefig('9_cities.png', dpi=100)
plt.show()

# ==========================================================
# CHART 10: ACCIDENT HOTSPOT MAP (USA)
# ==========================================================
plt.figure(figsize=(14, 8))
plt.scatter(df['Start_Lng'], df['Start_Lat'],
            c=df['Severity'], cmap='YlOrRd',
            alpha=0.4, s=2)
plt.colorbar(label='Severity Level')
plt.title('🗺️ Accident Hotspot Map - USA', fontsize=18, fontweight='bold')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.tight_layout()
plt.savefig('10_hotspot_map.png', dpi=100)
plt.show()

# ==========================================================
# CHART 11: HEATMAP - DAY vs HOUR
# ==========================================================
heatmap_data = pd.crosstab(df['Day'], df['Hour'])
heatmap_data = heatmap_data.reindex(day_order)
plt.figure(figsize=(16, 6))
sns.heatmap(heatmap_data, cmap='YlOrRd', annot=False, cbar_kws={'label': 'Number of Accidents'})
plt.title('Accident Heatmap: Day vs Hour', fontsize=16, fontweight='bold')
plt.xlabel('Hour of Day')
plt.ylabel('Day of Week')
plt.tight_layout()
plt.savefig('11_heatmap.png', dpi=100)
plt.show()

# ==========================================================
# FINAL: KEY FINDINGS SUMMARY
# ==========================================================
print("\n" + "="*60)
print("📊 KEY FINDINGS SUMMARY")
print("="*60)
print(f"📌 Total Accidents Analyzed   : {df.shape[0]}")
print(f"📌 Most Common Severity Level : {df['Severity'].mode()[0]}")
print(f"📌 Peak Accident Hour         : {int(df['Hour'].mode()[0])}:00")
print(f"📌 Most Dangerous Day         : {df['Day'].mode()[0]}")
print(f"📌 Most Dangerous Month       : {df['Month'].mode()[0]}")
print(f"📌 Top State                  : {df['State'].mode()[0]}")
print(f"📌 Top City                   : {df['City'].mode()[0]}")
print(f"📌 Most Common Weather        : {df['Weather_Condition'].mode()[0]}")
if 'Sunrise_Sunset' in df.columns:
    print(f"📌 Day vs Night Winner        : {df['Sunrise_Sunset'].mode()[0]}")
print("="*60)
print("✅ TASK 04 COMPLETED SUCCESSFULLY! 🎉")
print("✅ All 11 charts saved as PNG files in your folder!")
print("="*60)